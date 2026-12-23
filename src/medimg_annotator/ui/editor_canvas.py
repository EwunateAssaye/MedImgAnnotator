"""
Interactive primary canvas handling slice zooming, panning, painting, and mouse wheel events.
"""

from medimg_annotator.imports import ImageTk, tk

from medimg_annotator.ui.canvas_overlays import CanvasOverlayMixin

class EditorCanvas(CanvasOverlayMixin, tk.Canvas):
    """Primary interactive 2D annotation canvas supporting zoom, pan, and segmentation tools."""

    def __init__(self, parent, editor=None, **kwargs):
        super().__init__(
            parent,
            bg="#16181a",
            highlightthickness=1,
            highlightbackground="#3c3f41",
            **kwargs,
        )
        self.editor = editor
        self.cursor_pos = None
        self.raw_points = []
        self.control_points = []
        self.drawing_new = False
        self.dragging_idx = None

        self.pan_x = 0
        self.pan_y = 0
        self.last_pan_pos = None
        self.current_image = None
        self.photo_image = None
        self._image_id = None

        # Dual-interpolation layer state
        self._img_slice_8 = None
        self._mask_slice = None
        self._color_lut = None
        self._mask_alpha = 75
        self._is_multilabel = False
        self._lut_blend_red = None
        self._lut_blend_dim = None
        self._render_token = 0
        self._last_render_token = -1
        self._cached_img_key = None
        self._cached_img_r = None
        self._cached_img_rgb = None
        self._cached_img_pil = None

        self._cursor_circle = None
        self._cursor_cross_h = None
        self._cursor_cross_v = None
        self._motion_pending = False
        self._pan_repaint_pending = False
        self._rg_drag_pending = False
        self._last_is_clipped = False
        self._last_crop = None
        self._last_brush_3d = None

        # Interactive Region Growing (RG) drag + cutline state
        self._rg_dragging = False
        self._rg_seed_3d = None
        self._rg_seed_screen = None
        self._rg_cur_screen = None
        self._rg_drag_moved = False
        self._rg_live_tol = None
        self._rg_preview = None
        self._rg_drawing_cutline = False
        self._rg_cutline_screen = []
        self._rg_cancelled = False

        self.bind("<Enter>", self.on_enter)
        self.bind("<Motion>", self.on_mouse_move)
        self.bind("<Leave>", self.on_leave)
        self.bind("<ButtonPress-1>", self.on_mouse_press_left)
        self.bind("<B1-Motion>", self.on_mouse_drag_left)
        self.bind("<ButtonRelease-1>", self.on_mouse_release_left)

        self.bind("<ButtonPress-3>", self.on_mouse_press_right)
        self.bind("<B3-Motion>", self.on_mouse_drag_right)
        self.bind("<ButtonRelease-3>", self.on_mouse_release_right)

        self.bind("<MouseWheel>", self.on_mouse_wheel)
        self.bind("<Button-4>", self.on_mouse_wheel)
        self.bind("<Button-5>", self.on_mouse_wheel)

        self.bind("<Configure>", self.on_resize)

    def reset_pan(self):
        """Reset canvas translation offset back to center."""
        self.pan_x = 0
        self.pan_y = 0
        self.last_pan_pos = None
        self.repaint()

    def set_image(
        self,
        pil_image,
        img_slice_8=None,
        mask_slice=None,
        color_lut=None,
        alpha=75,
        is_multilabel=False,
        lut_blend_red=None,
        lut_blend_dim=None,
    ):
        """Update slice image/mask layers and composite rendering parameters."""
        self.current_image = pil_image
        self._img_slice_8 = img_slice_8
        self._mask_slice = mask_slice
        self._color_lut = color_lut
        self._mask_alpha = int(alpha)
        self._is_multilabel = bool(is_multilabel)
        self._lut_blend_red = lut_blend_red
        self._lut_blend_dim = lut_blend_dim
        self._render_token += 1
        self.repaint()

    def get_draw_rect(self):
        """Compute image draw rectangle (x, y, w, h) incorporating zoom and pan offsets."""
        if self.current_image is None or self.editor is None:
            return 0, 0, 0, 0
        pix_w, pix_h = self.current_image.size
        c_w = self.winfo_width()
        c_h = self.winfo_height()
        if c_w <= 1 or c_h <= 1:
            return 0, 0, 0, 0

        if getattr(self.editor, "obdet_active", False):
            zoom_factor = 1.0
        else:
            zoom_factor = self.editor.sb_zoom.get() / 100.0
        ratio = min(c_w / pix_w, c_h / pix_h)
        new_w = int(pix_w * ratio * zoom_factor)
        new_h = int(pix_h * ratio * zoom_factor)
        if getattr(self.editor, "obdet_active", False):
            x_offset = (c_w - new_w) // 2
            y_offset = (c_h - new_h) // 2
        else:
            x_offset = (c_w - new_w) // 2 + self.pan_x
            y_offset = (c_h - new_h) // 2 + self.pan_y
        return x_offset, y_offset, new_w, new_h

    def repaint(self):
        """Repaint visible viewport texture (clipping off-screen zoomed pixels) and refresh overlays."""
        if self.current_image is None or self.editor is None:
            self.delete("all")
            self._image_id = None
            self._cursor_circle = None
            self._cursor_cross_h = None
            self._cursor_cross_v = None
            return
        x, y, w, h = self.get_draw_rect()
        if w <= 0 or h <= 0:
            return

        c_w = self.winfo_width()
        c_h = self.winfo_height()
        if c_w > 1 and c_h > 1 and (x < 0 or y < 0 or x + w > c_w or y + h > c_h):
            vx0 = max(0, x)
            vy0 = max(0, y)
            vx1 = min(c_w, x + w)
            vy1 = min(c_h, y + h)
            self._last_is_clipped = True
            if vx1 <= vx0 or vy1 <= vy0:
                if self._image_id is not None:
                    self.coords(self._image_id, -10000, -10000)
                self._ensure_cursor_items()
                self.tag_raise("tool_overlay")
                self.tag_raise("cursor_overlay")
                self.update_overlays_only()
                return
            crop = (vx0 - x, vy0 - y, vx1 - vx0, vy1 - vy0)
            draw_x, draw_y = vx0, vy0
        else:
            crop = None
            draw_x, draw_y = x, y
            self._last_is_clipped = False

        if (
            not hasattr(self, "_last_size")
            or self._last_size != (w, h)
            or getattr(self, "_last_crop", None) != crop
            or getattr(self, "_last_image", None) is not self.current_image
            or getattr(self, "_last_render_token", -1) != self._render_token
        ):
            resized = self._render_scaled_composite(w, h, crop=crop)
            self.photo_image = ImageTk.PhotoImage(resized)
            self._last_size = (w, h)
            self._last_crop = crop
            self._last_image = self.current_image
            self._last_render_token = self._render_token

        if self._image_id is None:
            self.delete("all")
            self._cursor_circle = None
            self._cursor_cross_h = None
            self._cursor_cross_v = None
            self._image_id = self.create_image(draw_x, draw_y, anchor=tk.NW, image=self.photo_image)
        else:
            self.coords(self._image_id, draw_x, draw_y)
            self.itemconfig(self._image_id, image=self.photo_image)

        self._ensure_cursor_items()
        self.tag_raise("tool_overlay")
        self.tag_raise("cursor_overlay")
        self.update_overlays_only()

    def clear_rg_preview(self, redraw=True):
        """Clear any in-progress Region Growing live preview or active cutline stroke."""
        self._rg_dragging = False
        self._rg_seed_3d = None
        self._rg_seed_screen = None
        self._rg_cur_screen = None
        self._rg_drag_moved = False
        self._rg_live_tol = None
        self._rg_preview = None
        self._rg_drawing_cutline = False
        self._rg_cutline_screen = []
        if redraw:
            self.update_overlays_only()

    def cancel_rg_operation(self):
        """Cancel an in-progress RG drag or cutline without modifying the mask."""
        self._rg_cancelled = True
        self.clear_rg_preview(redraw=True)

    def _clamped_3d_coords_from_screen(self, screen_x, screen_y):
        """Map screen (x, y) to 3D volume coords, clamping smoothly to image borders during drags."""
        rx, ry, rw, rh = self.get_draw_rect()
        if rw <= 0 or rh <= 0 or self.current_image is None or self.editor is None:
            return None
        cx = max(rx, min(screen_x, rx + rw))
        cy = max(ry, min(screen_y, ry + rh))
        coords = self.editor.get_3d_coords_from_screen((cx, cy), self)
        if coords is None or coords[0] is None:
            return None
        return coords

    def handle_interaction(self, screen_x, screen_y, is_drag=False):
        """Dispatch brush, fill, or RG actions at mapped 3D voxel coordinates."""
        if self.editor is None or self.editor.img_data is None:
            return
        if hasattr(self.editor, "record_user_activity"):
            self.editor.record_user_activity()
        cx, cy, cz = self.editor.get_3d_coords_from_screen((screen_x, screen_y), self)
        if cx is None:
            return

        mode = self.editor.tool_mode
        if mode == "brush":
            if is_drag and getattr(self, "_last_brush_3d", None) is not None:
                last_cx, last_cy, last_cz = self._last_brush_3d
                if (last_cx, last_cy, last_cz) != (None, None, None):
                    self.editor.apply_brush_line(last_cx, last_cy, last_cz, cx, cy, cz)
            else:
                self.editor.apply_brush(cx, cy, cz)
            self._last_brush_3d = (cx, cy, cz)
        elif mode in ("fill", "bucket"):
            self.editor.apply_fill(cx, cy, cz)
        elif mode in ("rg", "wand"):
            self.editor.apply_rg(cx, cy, cz)

    def on_resize(self, event):
        self.repaint()

    def on_enter(self, event):
        # Only take keyboard focus when the main workstation window is already active,
        # so moving the mouse across the background canvas never steals focus from popups.
        try:
            focused = self.focus_get()
            if focused is not None and focused.winfo_toplevel() == self.winfo_toplevel():
                self.focus_set()
        except Exception:
            pass

    def on_leave(self, event):
        self.cursor_pos = None
        self._hide_cursor()

    def on_mouse_move(self, event):
        self.cursor_pos = (event.x, event.y)
        if not self._motion_pending:
            self._motion_pending = True
            self.after_idle(self._flush_mouse_move)

    def _flush_mouse_move(self):
        self._motion_pending = False
        if self.cursor_pos and self.editor and hasattr(self.editor, "record_user_activity"):
            x, y, rw, rh = self.get_draw_rect()
            if rw > 0 and rh > 0 and (x <= self.cursor_pos[0] <= x + rw and y <= self.cursor_pos[1] <= y + rh):
                self.editor.record_user_activity()

        if self.editor and getattr(self.editor, "obdet_active", False) and self.cursor_pos:
            cursor = self.editor.get_obdet_cursor_at(self.cursor_pos[0], self.cursor_pos[1], self)
            self.config(cursor=cursor)
        elif not getattr(self, "last_pan_pos", None):
            self.config(cursor="")
        self.update_cursor_only()

    def on_mouse_press_left(self, event):
        try:
            self.focus_set()
        except Exception:
            pass
        if self.editor and hasattr(self.editor, "record_user_activity"):
            self.editor.record_user_activity()
        if self.editor and getattr(self.editor, "obdet_active", False):
            self.editor.on_obdet_canvas_click(event.x, event.y, self)
            return

        mode = self.editor.tool_mode if self.editor else "brush"
        if mode in ("draw", "freehand"):
            coords_3d = self.editor.get_3d_coords_from_screen((event.x, event.y), self) if self.editor else (None, None, None)
            if coords_3d is None or coords_3d[0] is None:
                return
            self.raw_points = [(event.x, event.y)]
            self.drawing_new = True
            self.control_points = []
            self.update_overlays_only()
        elif mode in ("rg", "wand"):
            coords_3d = self.editor.get_3d_coords_from_screen((event.x, event.y), self) if self.editor else (None, None, None)
            if coords_3d is None or coords_3d[0] is None:
                return
            ctrl_held = (getattr(event, "state", 0) & 0x0004) != 0
            self._rg_cancelled = False
            if ctrl_held:
                self._rg_drawing_cutline = True
                self._rg_dragging = False
                self._rg_cutline_screen = [(event.x, event.y)]
                self.update_overlays_only()
            else:
                self._rg_dragging = True
                self._rg_drawing_cutline = False
                self._rg_seed_3d = coords_3d
                self._rg_seed_screen = (event.x, event.y)
                self._rg_cur_screen = (event.x, event.y)
                self._rg_drag_moved = False
                self._rg_live_tol = float(self.editor.wand_tolerance)
                res = self.editor.compute_rg_2d(*coords_3d, tolerance=self._rg_live_tol)
                self._rg_preview = (*res, self._rg_live_tol) if res is not None else None
                self.update_overlays_only()
        else:
            coords_3d = self.editor.get_3d_coords_from_screen((event.x, event.y), self) if self.editor else (None, None, None)
            if coords_3d is None or coords_3d[0] is None:
                self._last_brush_3d = None
                return
            if self.editor:
                self.editor.push_undo()
            self._last_brush_3d = coords_3d
            self.handle_interaction(event.x, event.y, is_drag=False)
            self.update_cursor_only()

    def on_mouse_drag_left(self, event):
        if self.editor and hasattr(self.editor, "record_user_activity"):
            self.editor.record_user_activity()
        self.cursor_pos = (event.x, event.y)
        if self.editor and getattr(self.editor, "obdet_active", False):
            self.editor.on_obdet_drag(event.x, event.y, self)
            return

        mode = self.editor.tool_mode if self.editor else "brush"
        if mode in ("draw", "freehand"):
            if self.drawing_new:
                if not self.raw_points or (
                    (event.x - self.raw_points[-1][0]) ** 2 + (event.y - self.raw_points[-1][1]) ** 2 >= 2.25
                ):
                    self.raw_points.append((event.x, event.y))
                self.update_overlays_only()
        elif mode in ("rg", "wand"):
            if self._rg_cancelled:
                return
            if self._rg_drawing_cutline:
                if not self._rg_cutline_screen or (
                    (event.x - self._rg_cutline_screen[-1][0]) ** 2 + (event.y - self._rg_cutline_screen[-1][1]) ** 2 >= 2.25
                ):
                    self._rg_cutline_screen.append((event.x, event.y))
                self.update_overlays_only()
            elif self._rg_dragging and self._rg_seed_3d is not None:
                self._rg_cur_screen = (event.x, event.y)
                dx = event.x - self._rg_seed_screen[0]
                dy = event.y - self._rg_seed_screen[1]
                if (dx * dx + dy * dy) >= 16.0:
                    self._rg_drag_moved = True
                if self._rg_drag_moved and not self._rg_drag_pending:
                    self._rg_drag_pending = True
                    self.after_idle(self._flush_rg_drag)
        elif mode == "brush":
            self.handle_interaction(event.x, event.y, is_drag=True)
            self.update_cursor_only()

    def _flush_rg_drag(self):
        self._rg_drag_pending = False
        if not self._rg_dragging or self._rg_cancelled or self._rg_seed_3d is None or self._rg_cur_screen is None:
            return
        cur_3d = self._clamped_3d_coords_from_screen(self._rg_cur_screen[0], self._rg_cur_screen[1])
        if cur_3d is not None:
            live_tol = self.editor.compute_rg_drag_tolerance(self._rg_seed_3d, cur_3d)
            self._rg_live_tol = live_tol
            self.editor.wand_tolerance = live_tol
            if hasattr(self.editor, "spin_wand_tol_var"):
                self.editor.spin_wand_tol_var.set(str(live_tol))
            res = self.editor.compute_rg_2d(*self._rg_seed_3d, tolerance=live_tol)
            self._rg_preview = (*res, live_tol) if res is not None else None
            self.update_overlays_only()

    def on_mouse_release_left(self, event):
        if self.editor and getattr(self.editor, "obdet_active", False):
            if hasattr(self.editor, "on_obdet_release"):
                self.editor.on_obdet_release()
            return

        mode = self.editor.tool_mode if self.editor else "brush"
        if mode in ("draw", "freehand"):
            if self.drawing_new:
                self.drawing_new = False
                pts = list(self.raw_points)
                self.raw_points = []
                self.control_points = []
                if len(pts) >= 3 and self.editor:
                    self.editor.apply_draw_polygon(pts, canvas_widget=self)
                self.update_overlays_only()
            return

        if mode in ("rg", "wand"):
            if self._rg_cancelled:
                self._rg_cancelled = False
                self.clear_rg_preview(redraw=True)
                return
            if self._rg_drawing_cutline:
                self._rg_drawing_cutline = False
                pts = list(self._rg_cutline_screen)
                self._rg_cutline_screen = []
                if len(pts) >= 2 and self.editor:
                    self.editor.apply_rg_cutline(pts, canvas_widget=self)
                self.update_overlays_only()
                return
            if self._rg_dragging:
                if self._rg_drag_pending:
                    self._flush_rg_drag()
                seed = self._rg_seed_3d
                tol = self._rg_live_tol if self._rg_drag_moved else self.editor.wand_tolerance
                self.clear_rg_preview(redraw=False)
                if seed is not None and self.editor:
                    self.editor.apply_rg(*seed, tolerance=tol, push_history=True)
                self.update_overlays_only()
                return

        self._last_brush_3d = None
        if self.editor and hasattr(self.editor, "update_volume_stats"):
            self.editor.update_volume_stats()

    def on_mouse_press_right(self, event):
        # MITK-style cancel: right-click while dragging RG or drawing a contour cancels cleanly
        if self._rg_dragging or self._rg_drawing_cutline:
            self.cancel_rg_operation()
            return
        if self.drawing_new:
            self.drawing_new = False
            self.raw_points = []
            self.control_points = []
            self.update_overlays_only()
            return
        self.last_pan_pos = (event.x, event.y)
        self.config(cursor="fleur")

    def on_mouse_drag_right(self, event):
        if self.last_pan_pos is not None:
            dx = event.x - self.last_pan_pos[0]
            dy = event.y - self.last_pan_pos[1]
            self.pan_x += dx
            self.pan_y += dy
            self.last_pan_pos = (event.x, event.y)
            if self.control_points:
                self.control_points = [(p[0] + dx, p[1] + dy) for p in self.control_points]
            if self.raw_points:
                self.raw_points = [(p[0] + dx, p[1] + dy) for p in self.raw_points]
            if self._image_id is not None and self.current_image is not None and not getattr(self.editor, "obdet_active", False):
                x, y, w, h = self.get_draw_rect()
                c_w, c_h = self.winfo_width(), self.winfo_height()
                will_clip = c_w > 1 and c_h > 1 and (x < 0 or y < 0 or x + w > c_w or y + h > c_h)
                if not getattr(self, "_last_is_clipped", False) and not will_clip:
                    self.coords(self._image_id, x, y)
                    self.move("tool_overlay", dx, dy)
                elif not self._pan_repaint_pending:
                    self._pan_repaint_pending = True
                    self.after_idle(self._flush_pan_repaint)
            else:
                self.repaint()

    def _flush_pan_repaint(self):
        self._pan_repaint_pending = False
        self.repaint()

    def on_mouse_release_right(self, event):
        self.last_pan_pos = None
        self.config(cursor="")

    def on_mouse_wheel(self, event):
        if self.editor is None:
            return "break"
        if hasattr(self.editor, "record_user_activity"):
            self.editor.record_user_activity()

        if event.num == 4:
            direction = 1
        elif event.num == 5:
            direction = -1
        else:
            direction = 1 if event.delta > 0 else -1

        if self._rg_dragging and self._rg_seed_3d is not None:
            # Fine-tune Region Growing intensity cutoff live with mouse wheel while dragging
            cur_tol = float(self._rg_live_tol if self._rg_live_tol is not None else self.editor.wand_tolerance)
            step = max(1.0, cur_tol * 0.08)
            new_tol = round(max(0.5, cur_tol + direction * step), 1)
            self._rg_drag_moved = True
            self._rg_live_tol = new_tol
            self.editor.wand_tolerance = new_tol
            if hasattr(self.editor, "spin_wand_tol_var"):
                self.editor.spin_wand_tol_var.set(str(new_tol))
            res = self.editor.compute_rg_2d(*self._rg_seed_3d, tolerance=new_tol)
            self._rg_preview = (*res, new_tol) if res is not None else None
            self.update_overlays_only()
            return "break"

        if self.editor and getattr(self.editor, "obdet_active", False):
            if getattr(self.editor, "obdet_boxes", None) and getattr(self.editor, "active_obdet_box_idx", None) is not None:
                self.editor.on_obdet_wheel(direction, self)
                return "break"

        shift_held = (event.state & 0x0001) != 0
        ctrl_held = (event.state & 0x0004) != 0

        if shift_held:
            sb = getattr(self.editor, "sb_brightness", None)
            if sb is not None:
                step = abs(sb.cget("to") - sb.cget("from_")) * 0.05 or 1
                min_val = min(sb.cget("from_"), sb.cget("to"))
                max_val = max(sb.cget("from_"), sb.cget("to"))
                new_val = max(min_val, min(max_val, sb.get() + direction * step))
                sb.set(new_val)
                if sb._command:
                    sb._command(new_val)
            return "break"

        if ctrl_held:
            if hasattr(self.editor, "brush_size") and hasattr(self.editor, "spin_brush_var"):
                new_r = max(1, min(100, self.editor.brush_size + direction * 1))
                self.editor.brush_size = new_r
                self.editor.spin_brush_var.set(str(new_r))
                self.update_cursor_only()
            return "break"

        slider = getattr(self.editor, "slider", None)
        if slider is not None and str(slider.cget("state")) != "disabled":
            try:
                f_val = float(slider.cget("from_"))
            except Exception:
                try:
                    f_val = float(slider.cget("from"))
                except Exception:
                    f_val = 0.0
            try:
                t_val = float(slider.cget("to"))
            except Exception:
                try:
                    t_val = float(slider.cget("to_"))
                except Exception:
                    t_val = 100.0
            min_val, max_val = min(f_val, t_val), max(f_val, t_val)
            cur_val = float(slider.get())
            new_val = max(min_val, min(max_val, cur_val + direction))
            if cur_val != new_val:
                slider.set(new_val)
                cmd = getattr(slider, "_command", None) or getattr(slider, "command", None)
                if callable(cmd):
                    cmd(new_val)

        return "break"
