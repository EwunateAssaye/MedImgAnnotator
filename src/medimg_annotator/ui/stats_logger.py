"""
Multi-label selection, real-time physical volume statistics, active annotation timer, and CSV logging.
"""

from medimg_annotator import imports as _imp
from medimg_annotator.imports import csv, ctk, datetime, messagebox, np, os, subprocess, sys, time, tk

from medimg_annotator.core.config import LABEL_COLOR_MAP, Settings, default_color_name_for_label
from medimg_annotator.core.geometry import get_voxel_spacing_mm

class StatsLoggerMixin:
    """Manages multi-label controls, volume statistics panel, active timer, and CSV export."""

    def _resolve_label_color(self, label_id, is_multi):
        """Return `(color_name, rgb_tuple)` for a label ID in single- or multi-label mode."""
        if not is_multi:
            return "Single", (255, 0, 0)
        default_cname = default_color_name_for_label(label_id)
        color_name = self.value_to_color.get(label_id, default_cname)
        rgb = self.color_map.get(color_name, LABEL_COLOR_MAP[default_cname])
        return color_name, rgb

    def _update_color_swatch(self):
        """Sync the toolbar color preview swatch with active mode and selected label."""
        swatch = getattr(self, "lbl_color_swatch", None)
        if swatch is None or not swatch.winfo_exists():
            return
        is_multi = bool(self.multilabel_var.get())
        try:
            val = max(1, int(self.combo_value.get()))
        except Exception:
            val = 1
        _, rgb = self._resolve_label_color(val, is_multi)
        swatch.configure(fg_color=f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")

    def toggle_multilabel(self):
        state = "normal" if self.multilabel_var.get() else "disabled"
        self.combo_value.configure(state=state)
        self.combo_color.configure(state=state)
        self.line_name.configure(state=state)
        self._update_color_swatch()
        self._last_vol_stats_state = None
        self.update_views()
        self.update_volume_stats()

    def on_value_selection(self, text):
        self.record_user_activity()
        try:
            val = max(1, int(text))
        except ValueError:
            val = 1
        self.combo_color.set(self.value_to_color.get(val, default_color_name_for_label(val)))
        self._update_color_swatch()
        current_name = self.label_names.get(val, "")
        self.line_name.delete(0, tk.END)
        if current_name:
            self.line_name.insert(0, current_name)

    def on_label_name_changed(self, event=None):
        self.record_user_activity()
        if not self.multilabel_var.get():
            return
        try:
            val = max(1, int(self.combo_value.get()))
        except ValueError:
            val = 1
        self.label_names[val] = self.line_name.get().strip()
        self._last_vol_stats_state = None
        self.update_volume_stats()

    def on_color_selection(self, text):
        self.record_user_activity()
        try:
            val = max(1, int(self.combo_value.get()))
        except ValueError:
            val = 1
        self.value_to_color[val] = text
        self._update_color_swatch()
        self._color_lut_dirty = True
        self._last_vol_stats_state = None
        self.update_views()
        self.update_volume_stats()

    @staticmethod
    def _bincount_positive_labels(mask_data):
        """
        Count voxels for every positive foreground label with O(1) extra memory.

        Uses chunked `cv2.calcHist` for `uint8` / `uint16` volumes (avoids NumPy's 8x
        `int64` full-volume copy inside `np.bincount`, saving >330 MB per call on 3D CT/MRI),
        and chunked axis-0 `np.bincount` fallback for arbitrary dtypes.
        """
        if mask_data is None or mask_data.size == 0:
            return np.zeros(0, dtype=np.int64), []

        try:
            # Fast zero-copy-friendly OpenCV histogram path for uint8 and uint16 masks
            if mask_data.dtype in (np.uint8, np.uint16):
                cv2 = _imp.cv2
                n_bins = 256 if mask_data.dtype == np.uint8 else 65536
                if mask_data.flags["C_CONTIGUOUS"]:
                    cols = max(1, min(int(mask_data.shape[-1]), 16384))
                    total_elems = int(mask_data.size)
                    if total_elems % cols == 0:
                        arr2d = mask_data.reshape(-1, cols)
                        counts = np.zeros(n_bins, dtype=np.int64)
                        n_rows = arr2d.shape[0]
                        step = 16384
                        for r0 in range(0, n_rows, step):
                            h = cv2.calcHist([arr2d[r0 : r0 + step]], [0], None, [n_bins], [0, n_bins])
                            counts += h.ravel().astype(np.int64)
                        labels_present = (np.flatnonzero(counts[1:]) + 1).tolist()
                        return counts, labels_present

                # Non-contiguous uint8/uint16 slice/volume: iterate outer axis in small chunks
                counts = np.zeros(n_bins, dtype=np.int64)
                n_outer = mask_data.shape[0]
                step = max(1, min(32, n_outer))
                for i0 in range(0, n_outer, step):
                    chunk = np.ascontiguousarray(mask_data[i0 : i0 + step])
                    c2d = chunk.reshape(-1, chunk.shape[-1]) if chunk.ndim >= 2 else chunk.reshape(-1, 1)
                    h = cv2.calcHist([c2d], [0], None, [n_bins], [0, n_bins])
                    counts += h.ravel().astype(np.int64)
                labels_present = (np.flatnonzero(counts[1:]) + 1).tolist()
                return counts, labels_present

            # Chunked bincount for int32/int64/float arrays (keeps scratch memory bounded)
            total_counts = None
            n_outer = mask_data.shape[0]
            step = max(1, min(32, n_outer))
            for i0 in range(0, n_outer, step):
                chunk = mask_data[i0 : i0 + step].ravel()
                if not np.issubdtype(chunk.dtype, np.integer):
                    chunk = np.nan_to_num(chunk).round().astype(np.int32)
                if chunk.dtype.kind in ("i", "f") and np.any(chunk < 0):
                    chunk = np.maximum(chunk, 0)
                bc = np.bincount(chunk)
                if total_counts is None:
                    total_counts = bc.astype(np.int64, copy=True)
                else:
                    if len(bc) > len(total_counts):
                        grown = np.zeros(len(bc), dtype=np.int64)
                        grown[: len(total_counts)] = total_counts
                        total_counts = grown
                    total_counts[: len(bc)] += bc
            if total_counts is None:
                return np.zeros(0, dtype=np.int64), []
            labels_present = (np.flatnonzero(total_counts[1:]) + 1).tolist() if len(total_counts) > 1 else []
            return total_counts, labels_present
        except Exception:
            unique_vals, u_counts = np.unique(mask_data, return_counts=True)
            counts_map = dict(zip(unique_vals.tolist(), u_counts.tolist()))
            labels_present = [int(v) for v in unique_vals if v > 0]
            counts = np.zeros(max(labels_present, default=0) + 1, dtype=np.int64)
            for l_val in labels_present:
                counts[l_val] = counts_map.get(l_val, 0)
            return counts, labels_present

    def update_volume_stats(self):
        """Calculate and render physical label volumes (mm³ / cm³) and active time per label."""
        if not hasattr(self, "vol_scroll_frame"):
            return

        if self.mask_data is None:
            self.lbl_vol_voxinfo.configure(text="Voxel: N/A")
            self._vol_base_total_str = "Total: No Data Loaded"
            self.lbl_vol_total.configure(text=self._vol_base_total_str)
            self._clear_vol_scroll_frame()
            self._last_vol_stats_state = None
            self._update_vol_selection_header()
            return

        dx, dy, dz = get_voxel_spacing_mm(self.header, self.affine)
        voxel_vol_mm3 = dx * dy * dz
        self.lbl_vol_voxinfo.configure(text=f"Voxel: {dx:.2f}×{dy:.2f}×{dz:.2f} mm")

        counts, labels_present = self._bincount_positive_labels(self.mask_data)
        is_multi = bool(self.multilabel_var.get())

        # Sync restored labels (e.g. after Undo) back into the Multi-label dropdown and restore backed-up names
        if labels_present:
            self._ensure_labels_in_multilabel_list(labels_present)

        state_sig = (
            id(self.mask_data),
            tuple(
                (
                    int(l),
                    int(counts[l]),
                    self.label_names.get(int(l), ""),
                    self._resolve_label_color(int(l), is_multi)[0],
                )
                for l in labels_present
            ),
            voxel_vol_mm3,
        )
        if getattr(self, "_last_vol_stats_state", None) == state_sig:
            return
        self._last_vol_stats_state = state_sig

        if not labels_present:
            self._selected_vol_labels = set()
            self._vol_select_anchor = None
            self._vol_base_total_str = "Total: 0 voxels (0.00 mm³)"
            self.lbl_vol_total.configure(text=self._vol_base_total_str)
            self._clear_vol_scroll_frame()
            self._update_vol_selection_header()
            if not getattr(self, "_vol_empty_label", None) or not self._vol_empty_label.winfo_exists():
                self._vol_empty_label = ctk.CTkLabel(
                    self.vol_scroll_frame,
                    text="No foreground labels segmented yet.\nDraw with Paint, Fill, Draw, or RG.",
                    font=("Arial", 11),
                    text_color="#6e7681",
                    justify="center",
                )
                self._vol_empty_label.pack(expand=True, fill=tk.BOTH, pady=25)
            return

        if getattr(self, "_vol_empty_label", None) and self._vol_empty_label.winfo_exists():
            try:
                self._vol_empty_label.destroy()
            except Exception:
                pass
            self._vol_empty_label = None

        total_vox = sum(int(counts[l]) for l in labels_present)
        total_mm3 = total_vox * voxel_vol_mm3
        total_cm3 = total_mm3 / 1000.0
        total_str = (
            f"Total: {total_vox:,} voxels ({total_cm3:.2f} cm³)"
            if total_cm3 >= 1.0
            else f"Total: {total_vox:,} voxels ({total_mm3:.1f} mm³)"
        )
        self._vol_base_total_str = total_str

        if not hasattr(self, "_vol_row_widgets"):
            self._vol_row_widgets = {}
        if not hasattr(self, "_selected_vol_labels") or self._selected_vol_labels is None:
            self._selected_vol_labels = set()

        current_lids = set(labels_present)
        self._vol_labels_order = list(labels_present)
        self._selected_vol_labels.intersection_update(current_lids)
        if getattr(self, "_vol_select_anchor", None) not in current_lids:
            self._vol_select_anchor = None

        for old_lid in list(self._vol_row_widgets.keys()):
            if old_lid not in current_lids:
                try:
                    self._vol_row_widgets[old_lid]["frame"].destroy()
                except Exception:
                    pass
                del self._vol_row_widgets[old_lid]

        cur_img = (
            self.file_list[self.current_index]
            if (self.file_list and 0 <= self.current_index < len(self.file_list))
            else ""
        )
        cur_img_name = os.path.basename(cur_img) if cur_img else ""

        for l_id in labels_present:
            color_name, rgb = self._resolve_label_color(l_id, is_multi)
            hex_color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            luminance = rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114
            badge_text_color = "#000000" if luminance > 140 else "#ffffff"

            custom_name = self.label_names.get(l_id, "")
            disp_name = custom_name if custom_name else (f"Label {l_id}" if is_multi else "Mask")

            n_vox = int(counts[l_id])
            vol_mm3 = n_vox * voxel_vol_mm3
            vol_cm3 = vol_mm3 / 1000.0
            v_str = f"{vol_cm3:.2f} cm³" if vol_cm3 >= 1.0 else f"{vol_mm3:.1f} mm³"
            stats_str = f"{n_vox:,} vox  ({v_str})"

            active_time_sec = self.active_annotation_times.get(cur_img_name, {}).get(l_id, 0.0) if cur_img_name else 0.0
            time_str = self.format_active_time(active_time_sec)
            is_selected = l_id in self._selected_vol_labels

            if l_id in self._vol_row_widgets and self._vol_row_widgets[l_id]["frame"].winfo_exists():
                w_dict = self._vol_row_widgets[l_id]
                w_dict["name"].configure(text=disp_name)
                w_dict["stats"].configure(text=stats_str)
                w_dict["disp_name"] = disp_name
                if "time" in w_dict and w_dict["time"].winfo_exists():
                    w_dict["time"].configure(text=f"⏱ {time_str}")
                if w_dict.get("color_name") != color_name:
                    w_dict["badge"].configure(fg_color=hex_color, text_color=badge_text_color)
                    w_dict["color_name"] = color_name
                if "sel_var" in w_dict and bool(w_dict["sel_var"].get()) != is_selected:
                    w_dict["sel_var"].set(is_selected)
                if w_dict.get("is_selected") != is_selected:
                    self._style_vol_row(w_dict, is_selected)
            else:
                row = ctk.CTkFrame(
                    self.vol_scroll_frame,
                    fg_color="#1d3852" if is_selected else "#212427",
                    corner_radius=5,
                    border_width=1 if is_selected else 0,
                    border_color="#4daafc",
                )
                row.pack(fill=tk.X, padx=2, pady=2)

                sel_var = tk.BooleanVar(value=is_selected)
                chk_sel = ctk.CTkCheckBox(
                    row,
                    text="",
                    variable=sel_var,
                    width=18,
                    height=18,
                    checkbox_width=14,
                    checkbox_height=14,
                    corner_radius=3,
                    border_width=1,
                    command=lambda lid=l_id, v=sel_var: self._on_vol_row_checkbox_toggle(lid, v),
                )
                chk_sel.pack(side=tk.LEFT, padx=(6, 2), pady=4)

                badge = ctk.CTkLabel(
                    row,
                    text=f" {l_id} ",
                    fg_color=hex_color,
                    text_color=badge_text_color,
                    font=("Arial", 10, "bold"),
                    corner_radius=4,
                    width=24,
                    height=20,
                )
                badge.pack(side=tk.LEFT, padx=(2, 8), pady=4)

                name_label = ctk.CTkLabel(
                    row, text=disp_name, font=("Arial", 11, "bold"), anchor="w", text_color="#e6edf3"
                )
                name_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

                time_label = ctk.CTkLabel(
                    row, text=f"⏱ {time_str}", font=("Arial", 10), text_color="#e5c07b", anchor="e"
                )
                time_label.pack(side=tk.RIGHT, padx=(2, 6))

                stats_label = ctk.CTkLabel(
                    row, text=stats_str, font=("Arial", 10), text_color="#7ee787", anchor="e"
                )
                stats_label.pack(side=tk.RIGHT, padx=(2, 4))

                w_dict = {
                    "frame": row,
                    "checkbox": chk_sel,
                    "sel_var": sel_var,
                    "badge": badge,
                    "name": name_label,
                    "stats": stats_label,
                    "time": time_label,
                    "color_name": color_name,
                    "disp_name": disp_name,
                    "is_selected": is_selected,
                }
                self._vol_row_widgets[l_id] = w_dict
                self._bind_vol_row_events(l_id, w_dict)

        self._update_vol_selection_header()

    @staticmethod
    def _style_vol_row(w_dict, is_selected):
        """Apply visual selected/unselected highlight styling to a Label Volumes row."""
        w_dict["is_selected"] = bool(is_selected)
        frame = w_dict.get("frame")
        if frame is None or not frame.winfo_exists():
            return
        frame.configure(
            fg_color="#1d3852" if is_selected else "#212427",
            border_width=1 if is_selected else 0,
            border_color="#4daafc",
        )

    def _bind_vol_row_events(self, label_id, w_dict):
        """Bind multi-select left-click (plain/Ctrl/Shift) and right-click context menu on a label row."""
        row_click_widgets = (w_dict["frame"], w_dict["badge"], w_dict["name"], w_dict["stats"], w_dict["time"])
        menu_widgets = row_click_widgets + (w_dict["checkbox"],)

        def _on_left(event, lid=label_id):
            self._on_vol_row_left_click(lid, event)

        def _on_right(event, lid=label_id):
            self._show_vol_label_context_menu(lid, event)
            return "break"

        # CTkFrame/CTkLabel/CTkCheckBox.bind already delegates to their internal _canvas/_label/_text_label
        for target in row_click_widgets:
            if target is not None:
                target.bind("<Button-1>", _on_left, add="+")
        for target in menu_widgets:
            if target is not None:
                target.bind("<Button-3>", _on_right, add="+")
                if sys.platform == "darwin":
                    target.bind("<Button-2>", _on_right, add="+")

    def _update_vol_selection_header(self):
        """Sync selected label count and Select All / Clear All button states in Label Volumes header."""
        total_labels = len(getattr(self, "_vol_labels_order", []))
        n_sel = len(getattr(self, "_selected_vol_labels", set()))

        base = getattr(self, "_vol_base_total_str", "")
        if base and hasattr(self, "lbl_vol_total") and self.lbl_vol_total.winfo_exists():
            if n_sel > 0:
                self.lbl_vol_total.configure(text=f"{base}  •  {n_sel} selected")
            else:
                self.lbl_vol_total.configure(text=base)

        btn_sel = getattr(self, "btn_vol_select_all", None)
        if btn_sel is not None and btn_sel.winfo_exists():
            btn_sel.configure(state="normal" if (total_labels > 0 and n_sel < total_labels) else "disabled")
        btn_clr = getattr(self, "btn_vol_clear_all", None)
        if btn_clr is not None and btn_clr.winfo_exists():
            btn_clr.configure(state="normal" if n_sel > 0 else "disabled")

    def _sync_vol_row_selection_visuals(self):
        """Incrementally sync only rows whose selection state changed (fast even with 80–117 labels)."""
        selected = getattr(self, "_selected_vol_labels", set())
        for lid, w_dict in getattr(self, "_vol_row_widgets", {}).items():
            is_sel = lid in selected
            if "sel_var" in w_dict and bool(w_dict["sel_var"].get()) != is_sel:
                w_dict["sel_var"].set(is_sel)
            if w_dict.get("is_selected") != is_sel:
                self._style_vol_row(w_dict, is_sel)
        self._update_vol_selection_header()

    def _on_vol_row_checkbox_toggle(self, label_id, sel_var):
        """Toggle a single label in the multi-selection set via its row checkbox."""
        self.record_user_activity()
        if not hasattr(self, "_selected_vol_labels") or self._selected_vol_labels is None:
            self._selected_vol_labels = set()
        if bool(sel_var.get()):
            self._selected_vol_labels.add(label_id)
            self._vol_select_anchor = label_id
        else:
            self._selected_vol_labels.discard(label_id)
        self._sync_vol_row_selection_visuals()

    def _on_vol_row_left_click(self, label_id, event=None):
        """Support plain click, Ctrl+Click toggle, and Shift+Click range selection on label rows."""
        self.record_user_activity()
        if not hasattr(self, "_selected_vol_labels") or self._selected_vol_labels is None:
            self._selected_vol_labels = set()
        state = getattr(event, "state", 0) if event is not None else 0
        ctrl_held = bool(state & 0x0004)
        shift_held = bool(state & 0x0001)
        order = list(getattr(self, "_vol_labels_order", []))

        if shift_held and getattr(self, "_vol_select_anchor", None) in order and label_id in order:
            i0 = order.index(self._vol_select_anchor)
            i1 = order.index(label_id)
            lo, hi = (i0, i1) if i0 <= i1 else (i1, i0)
            if not ctrl_held:
                self._selected_vol_labels.clear()
            self._selected_vol_labels.update(order[lo : hi + 1])
        elif ctrl_held:
            if label_id in self._selected_vol_labels:
                self._selected_vol_labels.discard(label_id)
            else:
                self._selected_vol_labels.add(label_id)
                self._vol_select_anchor = label_id
        else:
            if self._selected_vol_labels == {label_id}:
                self._selected_vol_labels.clear()
                self._vol_select_anchor = None
            else:
                self._selected_vol_labels = {label_id}
                self._vol_select_anchor = label_id

        self._sync_vol_row_selection_visuals()

    def select_all_vol_labels(self):
        """Select every label currently listed in the Label Volumes panel."""
        self._selected_vol_labels = set(getattr(self, "_vol_labels_order", []))
        self._sync_vol_row_selection_visuals()

    def clear_vol_label_selection(self):
        """Clear all selected rows in the Label Volumes panel."""
        self._selected_vol_labels = set()
        self._vol_select_anchor = None
        self._sync_vol_row_selection_visuals()

    def _show_vol_label_context_menu(self, clicked_label_id, event=None):
        """Show right-click context menu to delete one, multiple selected, or all other labels."""
        if self.mask_data is None:
            return
        self.record_user_activity()

        all_lids = list(getattr(self, "_vol_labels_order", []))
        if clicked_label_id not in all_lids:
            return

        selected = set(getattr(self, "_selected_vol_labels", set())) & set(all_lids)
        w_dict = getattr(self, "_vol_row_widgets", {}).get(clicked_label_id, {})
        clicked_name = w_dict.get("disp_name") or self.label_names.get(clicked_label_id) or f"Label {clicked_label_id}"

        menu = tk.Menu(
            self,
            tearoff=0,
            bg="#2b2d30",
            fg="#ffffff",
            activebackground="#1f6aa5",
            activeforeground="#ffffff",
            bd=1,
        )

        if len(selected) >= 2 and clicked_label_id in selected:
            sel_sorted = sorted(selected)
            others = [lid for lid in all_lids if lid not in selected]
            menu.add_command(
                label=f"Delete Selected Labels ({len(sel_sorted)} labels)",
                command=lambda ids=sel_sorted: self.delete_labels(ids),
            )
            if others:
                menu.add_command(
                    label=f"Keep Only Selected ({len(sel_sorted)}) — Delete Other {len(others)}",
                    command=lambda ids=others: self.delete_labels(ids),
                )
            menu.add_separator()
            menu.add_command(
                label=f'Delete Only "{clicked_name}" (ID {clicked_label_id})',
                command=lambda lid=clicked_label_id: self.delete_labels([lid]),
            )
        else:
            others = [lid for lid in all_lids if lid != clicked_label_id]
            menu.add_command(
                label=f'Delete Label "{clicked_name}" (ID {clicked_label_id})',
                command=lambda lid=clicked_label_id: self.delete_labels([lid]),
            )
            if len(selected) >= 2:
                sel_sorted = sorted(selected)
                menu.add_command(
                    label=f"Delete Selected Labels ({len(sel_sorted)} labels)",
                    command=lambda ids=sel_sorted: self.delete_labels(ids),
                )
            if others:
                menu.add_command(
                    label=f'Keep Only "{clicked_name}" (Delete Other {len(others)})',
                    command=lambda ids=others: self.delete_labels(ids),
                )

        if len(all_lids) > 1 or selected:
            menu.add_separator()
            if len(all_lids) > 1 and len(selected) < len(all_lids):
                menu.add_command(label=f"Select All Labels ({len(all_lids)})", command=self.select_all_vol_labels)
            if selected:
                menu.add_command(label="Clear Selection", command=self.clear_vol_label_selection)

        if event is not None and hasattr(event, "x_root") and hasattr(event, "y_root"):
            x, y = event.x_root, event.y_root
        else:
            x, y = self.winfo_pointerxy()
        try:
            menu.tk_popup(x, y)
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass

    def _ensure_labels_in_multilabel_list(self, label_ids):
        """Ensure any present/restored label IDs exist in `combo_value` and restore backed-up names."""
        if not label_ids:
            return
        backup = getattr(self, "_deleted_label_names_backup", None)
        if backup:
            for lid in label_ids:
                if lid in backup and not self.label_names.get(lid):
                    self.label_names[lid] = backup.pop(lid)

        combo = getattr(self, "combo_value", None)
        if combo is None or not combo.winfo_exists():
            return
        try:
            cur_vals = list(combo.cget("values") or [])
        except Exception:
            return
        cur_set = set(cur_vals)
        missing = [str(int(lid)) for lid in label_ids if str(int(lid)) not in cur_set]
        if missing:
            merged = sorted(
                cur_set | set(missing),
                key=lambda s: (0, int(s)) if s.isdigit() else (1, s),
            )
            try:
                combo.configure(values=merged)
            except Exception:
                pass

    def _reset_label_selection_state(self):
        """Reset Label Volumes selection state and restore full Multi-label ID list for a new volume."""
        backup = getattr(self, "_deleted_label_names_backup", None)
        if backup:
            for lid, old_name in backup.items():
                if not self.label_names.get(lid):
                    self.label_names[lid] = old_name
        self._selected_vol_labels = set()
        self._vol_select_anchor = None
        self._deleted_label_names_backup = {}
        combo = getattr(self, "combo_value", None)
        if combo is not None and combo.winfo_exists():
            try:
                max_lid = 100
                if self.mask_data is not None and self.mask_data.size > 0:
                    max_lid = max(100, int(np.max(self.mask_data)))
                full_vals = [str(i) for i in range(1, max_lid + 1)]
                if list(combo.cget("values") or []) != full_vals:
                    combo.configure(values=full_vals)
            except Exception:
                pass

    def delete_labels(self, label_ids):
        """
        Delete one or more segmentation labels from the 3D mask volume, overlay display,
        Mask-Only preview, Label Volumes panel, and Multi-label dropdown list (with Undo support).
        """
        if self.mask_data is None:
            return False
        del_ids = sorted({int(v) for v in label_ids if int(v) > 0})
        if not del_ids:
            return False

        self.record_user_activity()

        # Record full 3D Undo snapshot so Ctrl+Z restores deleted labels cleanly
        if hasattr(self, "push_undo"):
            self.push_undo(force_3d=True)

        # Low-memory in-place voxel zeroing (avoids full-volume temporary masks on 512x512x160+ scans)
        step = max(1, min(16, self.mask_data.shape[0]))
        if self.mask_data.dtype == np.uint8:
            lut = np.arange(256, dtype=np.uint8)
            for lid in del_ids:
                if 0 < lid < 256:
                    lut[lid] = 0
            for i in range(0, self.mask_data.shape[0], step):
                sl = self.mask_data[i : i + step]
                sl[...] = lut[sl]
        else:
            del_arr = np.array(del_ids, dtype=self.mask_data.dtype)
            for i in range(0, self.mask_data.shape[0], step):
                sl = self.mask_data[i : i + step]
                sl[np.isin(sl, del_arr)] = 0

        # Remove deleted labels from custom names (backed up for Ctrl+Z Undo) and active time map for current scan
        if not hasattr(self, "_deleted_label_names_backup") or self._deleted_label_names_backup is None:
            self._deleted_label_names_backup = {}
        for lid in del_ids:
            old_name = self.label_names.pop(lid, None)
            if old_name:
                self._deleted_label_names_backup[lid] = old_name

        cur_img = (
            self.file_list[self.current_index]
            if (getattr(self, "file_list", None) and 0 <= getattr(self, "current_index", -1) < len(self.file_list))
            else ""
        )
        if cur_img:
            cur_times = self.active_annotation_times.get(os.path.basename(cur_img))
            if isinstance(cur_times, dict):
                for lid in del_ids:
                    cur_times.pop(lid, None)

        if hasattr(self, "_selected_vol_labels") and self._selected_vol_labels is not None:
            self._selected_vol_labels.difference_update(del_ids)
        if getattr(self, "_vol_select_anchor", None) in del_ids:
            self._vol_select_anchor = None

        # Remove deleted label IDs from Multi-label Val dropdown and sync active selection if needed
        del_str_set = {str(lid) for lid in del_ids}
        combo = getattr(self, "combo_value", None)
        if combo is not None and combo.winfo_exists():
            try:
                cur_vals = list(combo.cget("values") or [])
                new_vals = [v for v in cur_vals if v not in del_str_set]
                if not new_vals:
                    new_vals = ["1"]
                combo.configure(values=new_vals)

                active_str = str(combo.get()).strip()
                if active_str in del_str_set or active_str not in new_vals:
                    _, remaining_present = self._bincount_positive_labels(self.mask_data)
                    next_val = None
                    for rem in remaining_present:
                        if str(rem) in new_vals:
                            next_val = str(rem)
                            break
                    if next_val is None:
                        next_val = new_vals[0]
                    combo.set(next_val)
                    self.on_value_selection(next_val)
            except Exception:
                pass

        self._color_lut_dirty = True
        self._last_vol_stats_state = None
        if hasattr(self, "set_unsaved_status"):
            self.set_unsaved_status()
        if hasattr(self, "update_views"):
            self.update_views()
        self.update_volume_stats()
        return True

    def _clear_vol_scroll_frame(self):
        for w in getattr(self, "_vol_row_widgets", {}).values():
            try:
                w["frame"].destroy()
            except Exception:
                pass
        self._vol_row_widgets = {}
        self._vol_labels_order = []
        if getattr(self, "_selected_vol_labels", None):
            self._selected_vol_labels.clear()
        self._vol_select_anchor = None
        if getattr(self, "_vol_empty_label", None):
            try:
                self._vol_empty_label.destroy()
            except Exception:
                pass
            self._vol_empty_label = None
        for child in self.vol_scroll_frame.winfo_children():
            try:
                child.destroy()
            except Exception:
                pass

    def record_user_activity(self, event=None):
        """Record active interaction timestamp to reset idle timeout."""
        self._last_interaction_time = time.time()

    def get_active_label_id(self):
        """Resolve the currently active foreground label ID (1, 2, ...) being annotated."""
        if bool(self.multilabel_var.get()):
            try:
                return max(1, int(self.combo_value.get()))
            except Exception:
                return 1
        return 1

    def _schedule_active_timer(self):
        if getattr(self, "_active_timer_job", None) is not None:
            try:
                self.after_cancel(self._active_timer_job)
            except Exception:
                pass
            self._active_timer_job = None
        try:
            if self.winfo_exists():
                self._active_timer_job = self.after(self._timer_interval_ms, self._on_active_timer_tick)
        except Exception:
            self._active_timer_job = None

    def _on_active_timer_tick(self):
        """Accrue active annotation seconds per label while interaction is within idle timeout."""
        try:
            if not self.winfo_exists():
                self._active_timer_job = None
                return
        except Exception:
            self._active_timer_job = None
            return

        now = time.time()
        if self.file_list and 0 <= self.current_index < len(self.file_list) and self.img_data is not None:
            img_name = os.path.basename(self.file_list[self.current_index])
            elapsed = now - getattr(self, "_last_interaction_time", now)
            if elapsed <= self._idle_timeout_seconds:
                active_lbl = self.get_active_label_id()
                img_dict = self.active_annotation_times.setdefault(img_name, {})
                img_dict[active_lbl] = img_dict.get(active_lbl, 0.0) + (self._timer_interval_ms / 1000.0)
                time_fmt = self.format_active_time(img_dict[active_lbl])

                if hasattr(self, "lbl_active_timer") and self.lbl_active_timer.winfo_exists():
                    lbl_name = (
                        self.label_names.get(active_lbl, f"Label {active_lbl}")
                        if bool(self.multilabel_var.get())
                        else "Mask"
                    )
                    self.lbl_active_timer.configure(text=f"Active: ⏱ {time_fmt} ({lbl_name})")

                if hasattr(self, "_vol_row_widgets") and active_lbl in self._vol_row_widgets:
                    w = self._vol_row_widgets[active_lbl]
                    if "time" in w and w["time"].winfo_exists():
                        w["time"].configure(text=f"⏱ {time_fmt}")
            elif hasattr(self, "lbl_active_timer") and self.lbl_active_timer.winfo_exists():
                self.lbl_active_timer.configure(text="Active: ⏸ Paused (Idle)")

        self._schedule_active_timer()

    @staticmethod
    def format_active_time(seconds):
        """Format floating-point seconds as MM:SS or HH:MM:SS."""
        total_sec = max(0, int(round(seconds)))
        h, rem = divmod(total_sec, 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def get_csv_log_path(self):
        """Resolve destination path for annotation_time_log.csv."""
        base_dir = self.output_dir if (getattr(self, "output_dir", None) and os.path.isdir(self.output_dir)) else None
        if not base_dir:
            base_dir = self.mask_dir if (getattr(self, "mask_dir", None) and os.path.isdir(self.mask_dir)) else None
        if not base_dir and self.file_list and 0 <= self.current_index < len(self.file_list):
            img_p = os.path.join(self.image_dir, self.file_list[self.current_index])
            if os.path.exists(img_p):
                base_dir = os.path.dirname(os.path.abspath(img_p))
        if not base_dir:
            settings = Settings()
            base_dir = settings.value("last_image_dir", "")
        if not base_dir or not os.path.isdir(base_dir):
            base_dir = os.path.expanduser("~")
        return os.path.normpath(os.path.join(base_dir, "annotation_time_log.csv"))

    def update_csv_path_display(self):
        if hasattr(self, "entry_csv_path") and self.entry_csv_path.winfo_exists():
            p = self.get_csv_log_path()
            if self.entry_csv_path.get() != p:
                self.entry_csv_path.delete(0, tk.END)
                self.entry_csv_path.insert(0, p)

    def load_existing_active_times_from_csv(self):
        """Preload previously logged active annotation times for current user from CSV."""
        csv_path = self.get_csv_log_path()
        if not os.path.exists(csv_path):
            return
        try:
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                if not next(reader, None):
                    return
                for r in reader:
                    if len(r) >= 6 and r[0].strip() == self.current_user:
                        try:
                            lid = int(r[3].strip())
                            sec = float(r[5].strip())
                            self.active_annotation_times.setdefault(r[2].strip(), {})[lid] = sec
                        except Exception:
                            pass
        except Exception:
            pass

    def export_time_log_csv(self, show_msg=True):
        """Upsert active annotation times and label volume metrics into annotation_time_log.csv."""
        csv_path = self.get_csv_log_path()
        today_str = datetime.date.today().isoformat()
        user_name = self.current_user

        header = [
            "User Name",
            "Date of Annotation",
            "Image Name",
            "Label ID",
            "Label Name",
            "Active Annotation Time (s)",
            "Active Annotation Time (formatted)",
            "Voxel Count",
            "Volume (cm³)",
        ]

        rows_dict = {}
        if os.path.exists(csv_path):
            try:
                with open(csv_path, "r", newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for r in reader:
                        if len(r) >= 5:
                            k = (r[0].strip(), r[2].strip(), str(r[3]).strip())
                            while len(r) < len(header):
                                r.append("")
                            rows_dict[k] = r
            except Exception:
                pass

        dx, dy, dz = get_voxel_spacing_mm(self.header, self.affine)
        voxel_vol_cm3 = (dx * dy * dz) / 1000.0

        cur_img = (
            self.file_list[self.current_index]
            if (self.file_list and 0 <= self.current_index < len(self.file_list))
            else ""
        )
        cur_counts = {}
        if self.mask_data is not None:
            bc, positive_ids = self._bincount_positive_labels(self.mask_data)
            for lid in positive_ids:
                cur_counts[lid] = int(bc[lid])

        if cur_img:
            cur_img_name = os.path.basename(cur_img)
            active_img_times = self.active_annotation_times.setdefault(cur_img_name, {})
            for lid in sorted(set(cur_counts.keys()) | set(active_img_times.keys())):
                sec = float(active_img_times.get(lid, 0.0))
                vox = cur_counts.get(lid, 0)
                lname = self.label_names.get(lid, "") or (
                    f"Label {lid}" if bool(self.multilabel_var.get()) else "Mask"
                )
                rows_dict[(user_name, cur_img_name, str(lid))] = [
                    user_name,
                    today_str,
                    cur_img_name,
                    str(lid),
                    lname,
                    f"{sec:.1f}",
                    self.format_active_time(sec),
                    str(vox),
                    f"{vox * voxel_vol_cm3:.4f}",
                ]

        for img_name, lids in self.active_annotation_times.items():
            if cur_img and img_name == os.path.basename(cur_img):
                continue
            for lid, sec in lids.items():
                k = (user_name, img_name, str(lid))
                if k in rows_dict:
                    rows_dict[k][5] = f"{sec:.1f}"
                    rows_dict[k][6] = self.format_active_time(sec)
                else:
                    lname = self.label_names.get(lid, f"Label {lid}")
                    rows_dict[k] = [
                        user_name,
                        today_str,
                        img_name,
                        str(lid),
                        lname,
                        f"{sec:.1f}",
                        self.format_active_time(sec),
                        "0",
                        "0.0000",
                    ]

        try:
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            tmp_path = csv_path + ".tmp"
            with open(tmp_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)

                def sort_key(item):
                    try:
                        lid_int = int(item[2])
                    except Exception:
                        lid_int = 0
                    return (item[1].lower(), lid_int)

                for k in sorted(rows_dict.keys(), key=sort_key):
                    writer.writerow(rows_dict[k])
            os.replace(tmp_path, csv_path)
            self.update_csv_path_display()
            if show_msg:
                messagebox.showinfo(
                    "CSV Exported",
                    f"Active annotation time log successfully exported to:\n\n{csv_path}\n\nTotal records logged: {len(rows_dict)}",
                )
        except Exception as e:
            if show_msg:
                messagebox.showerror("Export Failed", f"Could not write CSV file:\n{str(e)}\n\nTarget path:\n{csv_path}")

    def open_time_log_csv(self):
        csv_path = self.get_csv_log_path()
        if not os.path.exists(csv_path):
            self.export_time_log_csv(show_msg=False)
        if os.path.exists(csv_path):
            try:
                if hasattr(os, "startfile"):
                    os.startfile(csv_path)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", csv_path])
                else:
                    subprocess.Popen(["xdg-open", csv_path])
            except Exception as e:
                messagebox.showinfo(
                    "Open CSV", f"Could not launch default spreadsheet application: {e}\n\nFile is located at:\n{csv_path}"
                )
        else:
            messagebox.showwarning(
                "Log Not Found", f"No CSV log file found at:\n{csv_path}\n\nAnnotate a label and click 'Export CSV'."
            )
