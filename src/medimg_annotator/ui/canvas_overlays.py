"""
Canvas cursor, dual-interpolation compositing, and vector/ObDet overlay helpers.
"""

from medimg_annotator import imports as _imp
from medimg_annotator.imports import Image, np

from medimg_annotator.core.geometry import chaikins_smooth

class CanvasOverlayMixin:
    """Provides composite image scaling, persistent cursor overlays, and ObDet overlays."""

    def _ensure_cursor_items(self):
        """Ensure persistent cursor items exist on the canvas above image layer."""
        if self._cursor_circle is None or not self.find_withtag("cursor_circle"):
            self._cursor_circle = self.create_oval(
                0, 0, 0, 0, outline="#ffff00", width=2, state="hidden", tags=("cursor_overlay", "cursor_circle")
            )
            self._cursor_cross_h = self.create_line(
                0, 0, 0, 0, fill="#00ffff", width=2, state="hidden", tags=("cursor_overlay", "cursor_cross")
            )
            self._cursor_cross_v = self.create_line(
                0, 0, 0, 0, fill="#00ffff", width=2, state="hidden", tags=("cursor_overlay", "cursor_cross")
            )

    def _hide_cursor(self):
        """Hide cursor items without canvas item recreation or background damage."""
        if self._cursor_circle is not None and self.find_withtag("cursor_circle"):
            self.itemconfigure(self._cursor_circle, state="hidden")
            self.itemconfigure(self._cursor_cross_h, state="hidden")
            self.itemconfigure(self._cursor_cross_v, state="hidden")

    def update_cursor_only(self):
        """Ultra-fast cursor positioning using canvas coords."""
        if not self.cursor_pos or self.editor is None or self.editor.img_data is None:
            self._hide_cursor()
            return

        x, y, rw, rh = self.get_draw_rect()
        if rw <= 0 or rh <= 0 or self.current_image is None:
            self._hide_cursor()
            return

        cx, cy = self.cursor_pos
        if not (x <= cx <= x + rw and y <= cy <= y + rh):
            self._hide_cursor()
            return

        self._ensure_cursor_items()
        pix_w, _ = self.current_image.size
        scale = rw / pix_w if pix_w else 1.0
        radius = float(self.editor.brush_size) * scale

        x1 = int(round(cx - radius))
        y1 = int(round(cy - radius))
        x2 = int(round(cx + radius))
        y2 = int(round(cy + radius))

        if self.editor.tool_mode == "brush":
            self.coords(self._cursor_circle, x1, y1, x2, y2)
            self.itemconfigure(self._cursor_circle, outline="#ffff00", width=2, state="normal")
            self.itemconfigure(self._cursor_cross_h, state="hidden")
            self.itemconfigure(self._cursor_cross_v, state="hidden")
        else:
            self.coords(self._cursor_circle, x1, y1, x2, y2)
            self.itemconfigure(self._cursor_circle, outline="#00ffff", width=2, state="normal")

            cx_i, cy_i = int(round(cx)), int(round(cy))
            self.coords(self._cursor_cross_h, cx_i - 5, cy_i, cx_i + 5, cy_i)
            self.coords(self._cursor_cross_v, cx_i, cy_i - 5, cx_i, cy_i + 5)
            self.itemconfigure(self._cursor_cross_h, fill="#00ffff", width=2, state="normal")
            self.itemconfigure(self._cursor_cross_v, fill="#00ffff", width=2, state="normal")

        self.tag_raise("cursor_overlay")

    def update_overlays_only(self):
        """Update active tool overlays (polygons, handles) and position cursor."""
        self.delete("tool_overlay")
        x, y, w, h = self.get_draw_rect()
        if w > 0 and h > 0:
            self.draw_tool_overlays(x, y, w, h)
        self.update_cursor_only()

    def _render_scaled_composite(self, w, h, crop=None):
        """
        Render the viewport at target dimensions `(w, h)` — or only the visible viewport
        sub-rectangle `crop=(cx0, cy0, cw, ch)` when zoomed beyond the canvas — using:
          - Image display: INTER_AREA when downsampling, INTER_LINEAR when upsampling.
          - Mask labels: INTER_NEAREST to preserve crisp discrete boundaries.
        """
        if self._img_slice_8 is not None:
            cv2 = _imp.cv2
            src_h, src_w = self._img_slice_8.shape[:2]
            if crop is not None:
                cx0, cy0, cw, ch = crop
                if cw <= 0 or ch <= 0:
                    return Image.fromarray(np.zeros((1, 1), dtype=np.uint8))
            else:
                cx0, cy0, cw, ch = 0, 0, w, h

            img_key = (id(self._img_slice_8), w, h, crop)
            if self._cached_img_key == img_key and self._cached_img_r is not None:
                img_r = self._cached_img_r
            else:
                if (w, h) == (src_w, src_h):
                    img_r = self._img_slice_8[cy0 : cy0 + ch, cx0 : cx0 + cw] if crop is not None else self._img_slice_8
                elif crop is None:
                    if w < src_w and h < src_h:
                        img_r = cv2.resize(self._img_slice_8, (w, h), interpolation=cv2.INTER_AREA)
                    else:
                        img_r = cv2.resize(self._img_slice_8, (w, h), interpolation=cv2.INTER_LINEAR)
                elif w < src_w and h < src_h:
                    full_r = cv2.resize(self._img_slice_8, (w, h), interpolation=cv2.INTER_AREA)
                    img_r = np.ascontiguousarray(full_r[cy0 : cy0 + ch, cx0 : cx0 + cw])
                else:
                    sx_f = float(w) / float(src_w)
                    sy_f = float(h) / float(src_h)
                    M = np.array(
                        [[sx_f, 0.0, 0.5 * sx_f - 0.5 - cx0], [0.0, sy_f, 0.5 * sy_f - 0.5 - cy0]],
                        dtype=np.float64,
                    )
                    img_r = cv2.warpAffine(
                        self._img_slice_8, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                    )
                self._cached_img_key = img_key
                self._cached_img_r = img_r
                self._cached_img_rgb = None
                self._cached_img_pil = None

            if self._mask_slice is None or self._mask_alpha <= 0:
                if self._cached_img_pil is None:
                    self._cached_img_pil = Image.fromarray(img_r)
                return self._cached_img_pil

            mask_u8 = (
                self._mask_slice
                if self._mask_slice.dtype == np.uint8
                else (self._mask_slice > 0).astype(np.uint8)
            )
            bx, by, bw, bh = cv2.boundingRect(mask_u8)
            if bw <= 0 or bh <= 0:
                if self._cached_img_pil is None:
                    self._cached_img_pil = Image.fromarray(img_r)
                return self._cached_img_pil

            sx, sy = w / float(src_w), h / float(src_h)
            vx0 = max(cx0, int(bx * sx) - 2)
            vy0 = max(cy0, int(by * sy) - 2)
            vx1 = min(cx0 + cw, int(np.ceil((bx + bw) * sx)) + 2)
            vy1 = min(cy0 + ch, int(np.ceil((by + bh) * sy)) + 2)
            if vx1 <= vx0 or vy1 <= vy0:
                if self._cached_img_pil is None:
                    self._cached_img_pil = Image.fromarray(img_r)
                return self._cached_img_pil

            if self._cached_img_rgb is None:
                self._cached_img_rgb = cv2.cvtColor(img_r, cv2.COLOR_GRAY2RGB)
            buf = getattr(self, "_rgb_blend_buf", None)
            if buf is None or buf.shape != self._cached_img_rgb.shape:
                buf = np.empty_like(self._cached_img_rgb)
                self._rgb_blend_buf = buf
            np.copyto(buf, self._cached_img_rgb)
            rgb = buf

            lx0, ly0 = vx0 - cx0, vy0 - cy0
            lx1, ly1 = vx1 - cx0, vy1 - cy0

            if (w, h) == (src_w, src_h):
                sub_mask = self._mask_slice[vy0:vy1, vx0:vx1]
            elif crop is not None or (vx1 - vx0) * (vy1 - vy0) < (w * h) // 2:
                src_x = np.minimum((np.arange(vx0, vx1, dtype=np.int64) * src_w) // w, src_w - 1)
                src_y = np.minimum((np.arange(vy0, vy1, dtype=np.int64) * src_h) // h, src_h - 1)
                sx0, sx1 = int(src_x[0]), int(src_x[-1]) + 1
                sy0, sy1 = int(src_y[0]), int(src_y[-1]) + 1
                roi_src = self._mask_slice[sy0:sy1, sx0:sx1]
                sub_mask = roi_src[src_y - sy0][:, src_x - sx0]
            else:
                mask_r = cv2.resize(self._mask_slice, (w, h), interpolation=cv2.INTER_NEAREST)
                sub_mask = mask_r[vy0:vy1, vx0:vx1]

            m_act = sub_mask > 0
            if np.any(m_act):
                sub_img = img_r[ly0:ly1, lx0:lx1]
                sub_rgb = rgb[ly0:ly1, lx0:lx1]
                if self._is_multilabel and self._color_lut is not None and len(self._color_lut) > 0:
                    if sub_mask.dtype == np.uint8 and len(self._color_lut) >= 256:
                        # Bit-exact OpenCV SIMD compositing: (ap*inv + ac*alpha)//255 using saturating remainder carry
                        alpha = int(self._mask_alpha)
                        inv_alpha = 255 - alpha
                        simd_tables = getattr(self, "_simd_lut_cache", None)
                        if simd_tables is None or simd_tables[0] is not self._color_lut or simd_tables[1] != alpha:
                            vals_16 = np.arange(256, dtype=np.uint16)
                            dq = ((vals_16 * inv_alpha) // 255).astype(np.uint8)
                            dr = ((vals_16 * inv_alpha) % 255).astype(np.uint8)
                            lut256 = self._color_lut[:256]
                            cq = ((lut256 * alpha) // 255).astype(np.uint8)
                            cr = ((lut256 * alpha) % 255).astype(np.uint8)
                            simd_tables = (
                                self._color_lut,
                                alpha,
                                dq,
                                dr,
                                np.ascontiguousarray(cq[:, 0]),
                                np.ascontiguousarray(cq[:, 1]),
                                np.ascontiguousarray(cq[:, 2]),
                                np.ascontiguousarray(cr[:, 0]),
                                np.ascontiguousarray(cr[:, 1]),
                                np.ascontiguousarray(cr[:, 2]),
                            )
                            self._simd_lut_cache = simd_tables
                        _, _, dq, dr, cq0, cq1, cq2, cr0, cr1, cr2 = simd_tables
                        sm_c = sub_mask if sub_mask.flags["C_CONTIGUOUS"] else np.ascontiguousarray(sub_mask)
                        si_c = sub_img if sub_img.flags["C_CONTIGUOUS"] else np.ascontiguousarray(sub_img)
                        gq = cv2.LUT(si_c, dq)
                        gr = cv2.LUT(si_c, dr)
                        c0 = cv2.LUT(sm_c, cq0)
                        c1 = cv2.LUT(sm_c, cq1)
                        c2 = cv2.LUT(sm_c, cq2)
                        r0 = cv2.LUT(sm_c, cr0)
                        r1 = cv2.LUT(sm_c, cr1)
                        r2 = cv2.LUT(sm_c, cr2)
                        cv2.add(c0, gq, dst=c0)
                        cv2.add(c1, gq, dst=c1)
                        cv2.add(c2, gq, dst=c2)
                        cv2.add(r0, gr, dst=r0)
                        cv2.add(r1, gr, dst=r1)
                        cv2.add(r2, gr, dst=r2)
                        cv2.add(c0, cv2.threshold(r0, 254, 1, cv2.THRESH_BINARY)[1], dst=c0)
                        cv2.add(c1, cv2.threshold(r1, 254, 1, cv2.THRESH_BINARY)[1], dst=c1)
                        cv2.add(c2, cv2.threshold(r2, 254, 1, cv2.THRESH_BINARY)[1], dst=c2)
                        blended = cv2.merge((c0, c1, c2))
                        cv2.copyTo(blended, sm_c, sub_rgb)
                    else:
                        ap = sub_img[m_act].astype(np.uint16)
                        lut_idx = np.minimum(sub_mask[m_act], len(self._color_lut) - 1)
                        ac = self._color_lut[lut_idx]
                        alpha = self._mask_alpha
                        inv_alpha = 255 - alpha
                        sub_rgb[m_act, 0] = ((ap * inv_alpha + ac[:, 0] * alpha) // 255).astype(np.uint8)
                        sub_rgb[m_act, 1] = ((ap * inv_alpha + ac[:, 1] * alpha) // 255).astype(np.uint8)
                        sub_rgb[m_act, 2] = ((ap * inv_alpha + ac[:, 2] * alpha) // 255).astype(np.uint8)
                elif self._lut_blend_red is not None and self._lut_blend_dim is not None:
                    if sub_mask.dtype == np.uint8:
                        sm_c = sub_mask if sub_mask.flags["C_CONTIGUOUS"] else np.ascontiguousarray(sub_mask)
                        si_c = sub_img if sub_img.flags["C_CONTIGUOUS"] else np.ascontiguousarray(sub_img)
                        r_ch = cv2.LUT(si_c, self._lut_blend_red)
                        d_ch = cv2.LUT(si_c, self._lut_blend_dim)
                        blended = cv2.merge((r_ch, d_ch, d_ch))
                        cv2.copyTo(blended, sm_c, sub_rgb)
                    else:
                        ap = sub_img[m_act]
                        sub_rgb[m_act, 0] = self._lut_blend_red[ap]
                        sub_rgb[m_act, 1] = self._lut_blend_dim[ap]
                        sub_rgb[m_act, 2] = self._lut_blend_dim[ap]
            return Image.fromarray(rgb)

        pix_w, pix_h = self.current_image.size
        resample_mode = Image.BOX if (w < pix_w and h < pix_h) else Image.BILINEAR
        full_pil = self.current_image.resize((w, h), resample_mode)
        if crop is not None:
            cx0, cy0, cw, ch = crop
            return full_pil.crop((cx0, cy0, cx0 + cw, cy0 + ch))
        return full_pil

    def _draw_polygon_overlay(self):
        """Draw live auto-closing MITK Draw contour (Paint/Erase) or legacy smoothed polygon."""
        if self.editor.tool_mode not in ("draw", "freehand", "fill", "bucket", "rg", "wand"):
            return

        if self.drawing_new and len(self.raw_points) >= 1:
            draw_var = getattr(self.editor, "draw_action_var", None)
            draw_action = draw_var.get() if draw_var is not None and hasattr(draw_var, "get") else "Paint"
            is_erase = (str(draw_action).lower() == "erase") or bool(getattr(self.editor, "is_eraser", False))
            stroke_color = "#ff5555" if is_erase else "#00ffff"
            close_color = "#ff9999" if is_erase else "#66ffcc"

            if len(self.raw_points) > 1:
                flat_pts = []
                for p in self.raw_points:
                    flat_pts.extend([int(p[0]), int(p[1])])
                self.create_line(flat_pts, fill=stroke_color, width=2, tags=("overlay", "tool_overlay"))

                # Always show live auto-closing edge back to the starting point (MITK Add/Subtract style)
                p_start = self.raw_points[0]
                p_end = self.raw_points[-1]
                self.create_line(
                    int(p_end[0]),
                    int(p_end[1]),
                    int(p_start[0]),
                    int(p_start[1]),
                    fill=close_color,
                    width=2,
                    dash=(4, 3),
                    tags=("overlay", "tool_overlay"),
                )

            sx, sy = int(self.raw_points[0][0]), int(self.raw_points[0][1])
            self.create_oval(
                sx - 3, sy - 3, sx + 3, sy + 3,
                fill=stroke_color, outline="#ffffff", width=1, tags=("overlay", "tool_overlay")
            )
        elif not self.drawing_new and len(self.control_points) > 2:
            smooth_pts = chaikins_smooth(self.control_points, 4)
            flat_pts = []
            for p in smooth_pts:
                flat_pts.extend([int(p[0]), int(p[1])])
            flat_pts.extend([int(smooth_pts[0][0]), int(smooth_pts[0][1])])
            self.create_line(flat_pts, fill="#00ffff", width=2, tags=("overlay", "tool_overlay"))
            if self.editor.tool_mode in ("draw", "freehand"):
                for pt in self.control_points:
                    px, py = int(round(pt[0])), int(round(pt[1]))
                    self.create_oval(
                        px - 3, py - 3, px + 3, py + 3,
                        fill="#ffa500", outline="#ffa500", tags=("overlay", "tool_overlay")
                    )

    def _draw_rg_overlays(self, rx, ry, rw, rh):
        """Render live MITK-style Region Growing preview, cutoff readout, and Ctrl cutlines."""
        if self.editor is None or self.editor.tool_mode not in ("rg", "wand"):
            return
        if self.current_image is None or rw <= 0 or rh <= 0:
            return

        pix_w, pix_h = self.current_image.size
        if pix_w <= 0 or pix_h <= 0:
            return
        scale_x = rw / float(pix_w)
        scale_y = rh / float(pix_h)

        # 1. Draw live RG region preview while dragging
        preview = getattr(self, "_rg_preview", None)
        if preview is not None and getattr(self, "_rg_dragging", False):
            u_min, u_max, v_min, v_max, mask_bool, tol_val = preview
            if mask_bool is not None and np.any(mask_bool):
                cv2 = _imp.cv2
                mask_u8 = mask_bool.astype(np.uint8) * 255
                contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                is_erase = bool(getattr(self.editor, "is_eraser", False))
                fill_col = "#ff9933" if is_erase else "#ff3b5c"
                line_col = "#ff6600" if is_erase else "#ff1e42"
                hier = hierarchy[0] if hierarchy is not None else None
                for idx, cnt in enumerate(contours):
                    if len(cnt) < 3:
                        continue
                    pts = cnt.reshape(-1, 2)
                    # OpenCV contour point is (col=v_local, row=u_local) -> screen (u, v)
                    flat = []
                    for col_v, row_u in pts:
                        sx = rx + (u_min + float(row_u) + 0.5) * scale_x
                        sy = ry + (v_min + float(col_v) + 0.5) * scale_y
                        flat.extend([sx, sy])
                    if len(flat) >= 6:
                        is_hole = hier is not None and hier[idx][3] != -1
                        if is_hole:
                            flat.extend([flat[0], flat[1]])
                            self.create_line(
                                flat, fill=line_col, width=2, tags=("overlay", "tool_overlay", "rg_overlay")
                            )
                        else:
                            self.create_polygon(
                                flat,
                                fill=fill_col,
                                stipple="gray25",
                                outline=line_col,
                                width=2,
                                tags=("overlay", "tool_overlay", "rg_overlay"),
                            )

            # Seed crosshair, drag vector, and live cutoff HUD badge
            seed_sc = getattr(self, "_rg_seed_screen", None)
            cur_sc = getattr(self, "_rg_cur_screen", None)
            if seed_sc is not None:
                sx, sy = int(seed_sc[0]), int(seed_sc[1])
                self.create_oval(
                    sx - 4, sy - 4, sx + 4, sy + 4,
                    fill="#00ffff", outline="#ffffff", width=1, tags=("overlay", "tool_overlay", "rg_overlay")
                )
                if cur_sc is not None:
                    cx, cy = int(cur_sc[0]), int(cur_sc[1])
                    self.create_line(
                        sx, sy, cx, cy,
                        fill="#00ffff", width=1, dash=(3, 3), tags=("overlay", "tool_overlay", "rg_overlay")
                    )
                    hud_txt = f"RG Cutoff: {tol_val}"
                    bx = cx + 12
                    by = cy - 18
                    self.create_rectangle(
                        bx - 4, by - 9, bx + len(hud_txt) * 7 + 6, by + 9,
                        fill="#181c20", outline="#00ffff", width=1, tags=("overlay", "tool_overlay", "rg_overlay")
                    )
                    self.create_text(
                        bx, by, text=hud_txt, fill="#ffffff", font=("Arial", 9, "bold"), anchor="w",
                        tags=("overlay", "tool_overlay", "rg_overlay")
                    )

        # 2. Draw persisted Ctrl cutline barriers on current slice
        if hasattr(self.editor, "get_active_rg_cutlines"):
            for line_2d in self.editor.get_active_rg_cutlines():
                if len(line_2d) < 2:
                    continue
                flat = []
                for u_pt, v_pt in line_2d:
                    flat.extend([rx + (u_pt + 0.5) * scale_x, ry + (v_pt + 0.5) * scale_y])
                self.create_line(
                    flat, fill="#ffdd00", width=2, dash=(6, 3), tags=("overlay", "tool_overlay", "rg_overlay")
                )

        # 3. Draw in-progress Ctrl cutline stroke
        active_cut = getattr(self, "_rg_cutline_screen", None)
        if getattr(self, "_rg_drawing_cutline", False) and active_cut and len(active_cut) >= 2:
            flat = []
            for px, py in active_cut:
                flat.extend([int(px), int(py)])
            self.create_line(
                flat, fill="#ff44cc", width=2, tags=("overlay", "tool_overlay", "rg_overlay")
            )

    def _draw_obdet_overlays(self, rx, ry, rw, rh):
        """Draw ObDet bounding boxes, corner grab handles, and compact class badges."""
        if not getattr(self.editor, "obdet_active", False):
            return

        boxes = getattr(self.editor, "obdet_boxes", [])
        active_idx = getattr(self.editor, "active_obdet_box_idx", None)
        pix_w, pix_h = self.current_image.size if self.current_image else (0, 0)
        if pix_w <= 0 or pix_h <= 0 or rw <= 0 or rh <= 0:
            return

        scale_x = rw / float(pix_w)
        scale_y = rh / float(pix_h)
        for idx, box in enumerate(boxes):
            if box.get("slice", 0) != self.editor.current_slice or box.get("axis", 2) != self.editor.axis_index:
                continue
            x1, y1, x2, y2 = box["bbox"]
            is_active = idx == active_idx
            box_color = "#00ff66" if is_active else "#00e5ff"
            border_w = 2 if is_active else 1

            sx1 = rx + x1 * scale_x
            sy1 = ry + y1 * scale_y
            sx2 = rx + x2 * scale_x
            sy2 = ry + y2 * scale_y

            self.create_rectangle(
                sx1, sy1, sx2, sy2, outline=box_color, width=border_w,
                tags=("overlay", "tool_overlay", "obdet_overlay")
            )

            if is_active:
                hs = 3.0
                for hx, hy in ((sx1, sy1), (sx2, sy1), (sx1, sy2), (sx2, sy2)):
                    self.create_rectangle(
                        hx - hs, hy - hs, hx + hs, hy + hs,
                        fill="#ffffff", outline="#00cc55", width=1,
                        tags=("overlay", "tool_overlay", "obdet_overlay")
                    )

            lbl_tag = str(box.get("label", "ObDet"))
            badge_text = f"{lbl_tag} #{idx + 1}" if len(boxes) > 1 else lbl_tag
            tag_w = max(24, len(badge_text) * 7 + 8)
            tag_h = 14

            if sy1 - tag_h - 1 >= ry:
                bg_y1, bg_y2, txt_y = sy1 - tag_h - 1, sy1, sy1 - (tag_h // 2) - 1
            elif sy2 + tag_h + 1 <= ry + rh:
                bg_y1, bg_y2, txt_y = sy2, sy2 + tag_h + 1, sy2 + (tag_h // 2) + 1
            else:
                bg_y1, bg_y2, txt_y = sy1, sy1 + tag_h + 1, sy1 + (tag_h // 2) + 1

            self.create_rectangle(
                sx1, bg_y1, sx1 + tag_w, bg_y2,
                fill="#1b1f23", outline=box_color, width=1,
                tags=("overlay", "tool_overlay", "obdet_overlay")
            )
            self.create_text(
                sx1 + 4, txt_y, text=badge_text, fill=box_color,
                font=("Arial", 8, "bold"), anchor="w",
                tags=("overlay", "tool_overlay", "obdet_overlay")
            )

    def draw_tool_overlays(self, rx, ry, rw, rh):
        """Render Draw contours, RG previews/cutlines, and ObDet boxes above the composite image."""
        if self.editor is None or self.editor.img_data is None:
            return
        self._draw_polygon_overlay()
        self._draw_rg_overlays(rx, ry, rw, rh)
        self._draw_obdet_overlays(rx, ry, rw, rh)
        self.tag_raise("overlay")
        self.tag_raise("cursor_overlay")
