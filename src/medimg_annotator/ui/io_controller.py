"""
Input/output workflows: universal file/folder loading, 3-tier pairing, saving, and ImPrep bridge.
"""

from medimg_annotator import imports as _imp
from medimg_annotator.imports import (
    difflib,
    filedialog,
    Image,
    messagebox,
    np,
    os,
    re,
    threading,
    tk,
)

from medimg_annotator.core import image_io as uio
from medimg_annotator.core import obdet_io
from medimg_annotator.core.config import Settings
from medimg_annotator.ui.universal_input_dialog import pick_native_file_or_folder

class IOControllerMixin:
    """Manages input loading, fuzzy mask pairing, saving masks/JPEG overlays, and ImPrep bridge."""

    def show_save_menu(self, event=None):
        """Show context menu for saving segmentation masks, slice JPEG overlays, or ObDet boxes."""
        if self.img_data is None:
            return
        self.record_user_activity()
        menu = tk.Menu(
            self, tearoff=0, bg="#2b2d30", fg="#ffffff", activebackground="#1f6aa5", activeforeground="#ffffff", bd=1
        )
        menu.add_command(label="Save Mask (Default)  [S]", command=self.quick_save_mask)
        menu.add_command(label="Save Current Slice with Overlay (JPEG)...", command=self.save_current_slice_overlay_jpeg)
        if getattr(self, "obdet_active", False) and getattr(self, "obdet_bbox", None) is not None:
            menu.add_command(label="Save ObDet Bounding Box Image", command=self.save_obdet_image)

        if event is not None and hasattr(event, "x_root") and hasattr(event, "y_root"):
            x, y = event.x_root, event.y_root
        else:
            x = self.btn_quick_save.winfo_rootx()
            y = self.btn_quick_save.winfo_rooty() + self.btn_quick_save.winfo_height() + 2
        menu.tk_popup(x, y)

    def save_current_slice_overlay_jpeg(self):
        """Export the current anatomical slice with overlaid colored masks as a JPEG image."""
        if self.img_data is None:
            messagebox.showwarning("No Image", "No image is currently loaded.")
            return

        self.record_user_activity()
        canvas = self.lbl_overlay
        if canvas._img_slice_8 is not None:
            src_h, src_w = canvas._img_slice_8.shape[:2]
            composite_pil = canvas._render_scaled_composite(src_w, src_h)
        elif canvas.current_image is not None:
            composite_pil = canvas.current_image
        else:
            messagebox.showwarning("Render Error", "Could not render current slice image.")
            return

        if getattr(self, "obdet_active", False) and getattr(self, "obdet_boxes", None):
            cur_boxes = [
                b
                for b in self.obdet_boxes
                if b.get("slice", 0) == self.current_slice and b.get("axis", 2) == self.axis_index
            ]
            if cur_boxes:
                comp_rgb = np.array(composite_pil.convert("RGB"))
                comp_rgb, _ = obdet_io.burn_bounding_box_on_image(comp_rgb, slice_idx=0, axis=2, boxes=cur_boxes)
                composite_pil = Image.fromarray(comp_rgb)

        cur_fname = (
            self.file_list[self.current_index]
            if (self.file_list and 0 <= self.current_index < len(self.file_list))
            else "image"
        )
        stem = cur_fname
        for ext in (".nii.gz", ".nii", ".dcm", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".nrrd", ".mha"):
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break

        ax_str = {0: "sag", 1: "cor", 2: "ax"}.get(self.axis_index, "slice")
        default_name = f"{stem}_{ax_str}{self.current_slice + 1}_overlay.jpg"
        init_dir = (
            self.output_dir
            if (self.output_dir and os.path.exists(self.output_dir))
            else (self.image_dir if (self.image_dir and os.path.exists(self.image_dir)) else os.path.expanduser("~"))
        )

        save_path = filedialog.asksaveasfilename(
            title="Save Current Slice with Overlaid Mask as JPEG",
            initialdir=init_dir,
            initialfile=default_name,
            defaultextension=".jpg",
            filetypes=[("JPEG Image (*.jpg;*.jpeg)", "*.jpg;*.jpeg"), ("All Files (*.*)", "*.*")],
        )
        if not save_path:
            return

        try:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            composite_pil.convert("RGB").save(save_path, "JPEG", quality=95)
            messagebox.showinfo("Saved", f"Current slice with overlaid colored masks saved successfully to:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save JPEG:\n{str(e)}")

    def _build_header_snapshot(self, mask_dtype):
        """Clone NIfTI header safely for saving mask arrays."""
        if self.header is not None and hasattr(self.header, "copy"):
            header_snap = self.header.copy()
        else:
            header_snap = _imp.nib.Nifti1Header() if _imp.nib is not None else uio.SyntheticHeader()
        if hasattr(header_snap, "set_data_dtype"):
            header_snap.set_data_dtype(mask_dtype)
        try:
            header_snap.set_slope_inter(None, None)
        except Exception:
            pass
        return header_snap

    def quick_save_mask(self):
        """Save current segmentation mask (or ObDet boxes when ObDet mode is active)."""
        if getattr(self, "obdet_active", False) and (
            bool(getattr(self, "obdet_boxes", [])) or getattr(self, "obdet_bbox", None) is not None
        ):
            self.save_obdet_image()
            return

        if self.mask_data is None:
            return
        filename = (
            self.file_list[self.current_index]
            if (self.file_list and 0 <= self.current_index < len(self.file_list))
            else "mask.nii.gz"
        )
        if self.output_dir and os.path.exists(self.output_dir) and self.file_list:
            path = os.path.join(self.output_dir, filename)
            self.btn_quick_save.configure(text="Saving...", fg_color="#c97116", text_color="white")
            mask_snap = np.copy(self.mask_data)
            affine_snap = np.copy(self.affine) if self.affine is not None else np.eye(4)
            header_snap = self._build_header_snapshot(mask_snap.dtype)
            format_info_snap = (
                dict(self.current_file_format_info)
                if isinstance(self.current_file_format_info, dict)
                else self.current_file_format_info
            )

            if not hasattr(self, "_save_lock"):
                self._save_lock = threading.Lock()
            if not hasattr(self, "_save_poll_jobs") or self._save_poll_jobs is None:
                self._save_poll_jobs = set()
            if not hasattr(self, "_active_save_threads") or self._active_save_threads is None:
                self._active_save_threads = []
            save_seq = getattr(self, "_save_seq", 0) + 1
            self._save_seq = save_seq
            self._last_save_path = path
            edit_gen = getattr(self, "_edit_generation", 0)

            save_state = {"done": False, "skipped": False, "error": None}
            payload = {"mask": mask_snap, "affine": affine_snap, "header": header_snap, "fmt": format_info_snap}

            def _save_worker():
                try:
                    with self._save_lock:
                        if getattr(self, "_save_seq", save_seq) != save_seq and getattr(self, "_last_save_path", None) == path:
                            save_state["skipped"] = True
                            return
                        try:
                            uio.write_universal_image(
                                payload["mask"],
                                path,
                                affine=payload["affine"],
                                header=payload["header"],
                                format_info=payload["fmt"],
                            )
                        except Exception as e:
                            save_state["error"] = e
                finally:
                    # Release 40+ MB mask snapshot immediately once disk write completes
                    payload.clear()
                    save_state["done"] = True

            poll_holder = {"job": None}

            def _poll_save():
                job = poll_holder["job"]
                poll_holder["job"] = None
                if job is not None and hasattr(self, "_save_poll_jobs"):
                    self._save_poll_jobs.discard(job)
                try:
                    if hasattr(self, "winfo_exists") and not self.winfo_exists():
                        return
                except Exception:
                    return
                if not save_state["done"]:
                    try:
                        nxt = self.after(25, _poll_save)
                        poll_holder["job"] = nxt
                        self._save_poll_jobs.add(nxt)
                    except Exception:
                        pass
                    return
                if save_state["skipped"]:
                    return
                if save_state["error"] is not None:
                    self.btn_quick_save.configure(text="Save Failed", fg_color="#bf3434", text_color="white")
                    messagebox.showerror("Save Error", f"Failed to save:\n{str(save_state['error'])}")
                    return
                if getattr(self, "_edit_generation", 0) == edit_gen:
                    self.set_saved_status()
                try:
                    self.export_time_log_csv(show_msg=False)
                except Exception:
                    pass

            # Prune finished threads before spawning a new one
            self._active_save_threads = [t for t in self._active_save_threads if t.is_alive()]
            worker_thread = threading.Thread(target=_save_worker, daemon=True)
            self._active_save_threads.append(worker_thread)
            worker_thread.start()
            try:
                first_job = self.after(25, _poll_save)
                poll_holder["job"] = first_job
                self._save_poll_jobs.add(first_job)
            except Exception:
                pass
        else:
            base_path = (
                self.mask_dir
                if (self.mask_dir and os.path.exists(self.mask_dir))
                else (self.image_dir if (self.image_dir and os.path.exists(self.image_dir)) else os.path.expanduser("~"))
            )
            path = filedialog.asksaveasfilename(title="Save Mask As", initialdir=base_path, initialfile=filename)
            if path:
                try:
                    m_snap = np.copy(self.mask_data)
                    aff_snap = np.copy(self.affine) if self.affine is not None else np.eye(4)
                    h_snap = self._build_header_snapshot(m_snap.dtype)
                    uio.write_universal_image(
                        m_snap,
                        path,
                        affine=aff_snap,
                        header=h_snap,
                        format_info=self.current_file_format_info,
                    )
                    self.set_saved_status()
                    try:
                        self.export_time_log_csv(show_msg=False)
                    except Exception:
                        pass
                except Exception as e:
                    messagebox.showerror("Error", str(e))

    def _dialog_parent(self):
        """Return self when hosted in a Tk window so native OS dialogs attach cleanly."""
        return self if isinstance(self, tk.Misc) else None

    @staticmethod
    def _get_supported_filetypes():
        """Build native file-picker filter entries for all supported image/mask formats."""
        exts = list(uio.get_supported_extensions())
        if ".nii.gz" in exts and ".gz" not in exts:
            exts.append(".gz")
        ext_patterns = " ".join(f"*{ext}" for ext in exts)
        return [
            ("All Supported Images & Volumes", ext_patterns),
            ("NIfTI Volumes (*.nii;*.nii.gz)", "*.nii *.nii.gz *.gz"),
            ("DICOM Images (*.dcm;*.ima;*.dicom)", "*.dcm *.ima *.dicom"),
            ("2D Images (*.png;*.jpg;*.tif;*.bmp;*.webp)", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
            ("All Files (*.*)", "*.*"),
        ]

    def select_folders(self):
        """Open native dialogs in sequence: input image folder/file, input mask folder/file, then mandatory output folder."""
        self.record_user_activity()
        settings = Settings()
        init_dir = self.image_dir or settings.value("last_image_dir", "")
        if not init_dir or not os.path.exists(init_dir):
            init_dir = os.path.expanduser("~")

        result = pick_native_file_or_folder(
            parent=self._dialog_parent(),
            initial_dir=init_dir,
            title="Select Input Image Folder or File",
            filetypes=self._get_supported_filetypes(),
        )
        if not result or not result.get("path"):
            return

        chosen_path = result["path"]
        is_folder = bool(result.get("is_folder", False)) and not os.path.isfile(chosen_path)
        if is_folder:
            self._prompt_and_load_masks(chosen_path, start_file=None, single_image=False)
        else:
            img_dir = os.path.dirname(chosen_path)
            start_file = os.path.basename(chosen_path)
            self._prompt_and_load_masks(img_dir, start_file=start_file, single_image=True)

    def select_batch_folder_direct(self):
        """Prompt natively for a batch image directory, then masks and mandatory output folder."""
        self.record_user_activity()
        settings = Settings()
        init_dir = self.image_dir or settings.value("last_image_dir", "")
        img_dir = filedialog.askdirectory(
            parent=self._dialog_parent(),
            title="Select Input Image Folder",
            initialdir=init_dir if (init_dir and os.path.exists(init_dir)) else None,
        )
        if not img_dir:
            return
        self._prompt_and_load_masks(img_dir, start_file=None, single_image=False)

    def select_single_image_direct(self):
        """Prompt natively for a single input image file, then masks and mandatory output folder."""
        self.record_user_activity()
        settings = Settings()
        init_dir = self.image_dir or settings.value("last_image_dir", "")
        chosen_path = filedialog.askopenfilename(
            parent=self._dialog_parent(),
            title="Select Input Image",
            initialdir=init_dir if (init_dir and os.path.exists(init_dir)) else None,
            filetypes=self._get_supported_filetypes(),
        )
        if not chosen_path:
            return
        img_dir = os.path.dirname(chosen_path)
        start_file = os.path.basename(chosen_path)
        self._prompt_and_load_masks(img_dir, start_file=start_file, single_image=True)

    def _prompt_mandatory_output_folder(self, parent=None, fallback_dir=None):
        """Prompt mandatorily for an output directory; returns selected path or None if aborted."""
        init_out = (
            self.output_dir
            if (self.output_dir and os.path.exists(self.output_dir))
            else (fallback_dir if (fallback_dir and os.path.exists(fallback_dir)) else os.path.expanduser("~"))
        )
        while True:
            out_dir = filedialog.askdirectory(
                parent=parent,
                title="Select Output Folder (Required)",
                initialdir=init_out if (init_out and os.path.exists(init_out)) else None,
            )
            if out_dir:
                return out_dir
            retry = messagebox.askretrycancel(
                "Output Folder Required",
                "An output folder is required before loading images.\n\n"
                "Click Retry to select an output folder, or Cancel to abort.",
                parent=parent,
            )
            if not retry:
                return None

    def _prompt_and_load_masks(self, img_dir, start_file=None, single_image=False):
        """Prompt for existing masks (folder/file), then mandatory output folder, and trigger volume scan."""
        settings = Settings()
        parent = self._dialog_parent()

        chosen_mask_dir = None
        chosen_specific_mask = None
        if messagebox.askyesno("Existing Masks?", "Do you have existing masks?", parent=parent):
            init_mask = self.mask_dir or settings.value("last_mask_dir", "") or img_dir
            if not init_mask or not os.path.exists(init_mask):
                init_mask = os.path.expanduser("~")

            result = pick_native_file_or_folder(
                parent=parent,
                initial_dir=init_mask,
                title="Select Existing Mask Folder or File",
                filetypes=self._get_supported_filetypes(),
            )
            if result and result.get("path"):
                chosen_mask_path = result["path"]
                is_mask_folder = bool(result.get("is_folder", False)) and not os.path.isfile(chosen_mask_path)
                if is_mask_folder:
                    chosen_mask_dir = chosen_mask_path
                    chosen_specific_mask = None
                else:
                    chosen_mask_dir = os.path.dirname(chosen_mask_path)
                    chosen_specific_mask = chosen_mask_path

        out_dir = self._prompt_mandatory_output_folder(parent=parent, fallback_dir=img_dir)
        if not out_dir:
            return

        self.image_dir = img_dir
        self.mask_dir = chosen_mask_dir
        self.specific_mask_file = chosen_specific_mask
        self.output_dir = out_dir
        self.single_image_mode = bool(single_image)
        self.initial_start_file = start_file

        settings.setValue("last_image_dir", img_dir)
        if chosen_mask_dir:
            settings.setValue("last_mask_dir", chosen_mask_dir)

        self.scan_pairs(start_file=start_file, single_image=single_image)
        self.update_csv_path_display()

    def select_output_folder(self):
        """Choose output destination folder for masks, ObDet exports, and time logs."""
        self.record_user_activity()
        init_out = self.output_dir or self.image_dir
        parent = self._dialog_parent()
        out_dir = filedialog.askdirectory(
            parent=parent,
            title="Select Output Folder",
            initialdir=init_out if (init_out and os.path.exists(init_out)) else None,
        )
        if out_dir:
            self.output_dir = out_dir
            self.update_csv_path_display()
            messagebox.showinfo(
                "Output Set",
                f"Output folder set to:\n{out_dir}\n\nYou can now quick-save using 'S'.",
                parent=parent,
            )

    def get_best_mask_match(self, img_name, mask_files):
        """Match an image filename to a mask via exact, numeric-ID, or fuzzy sequence similarity."""
        if img_name in mask_files:
            return img_name
        img_nums = re.findall(r"\d+", img_name)
        for m_name in mask_files:
            if img_nums and img_nums == re.findall(r"\d+", m_name):
                return m_name
        best_match = None
        best_ratio = 0.0
        for m_name in mask_files:
            ratio = difflib.SequenceMatcher(None, img_name, m_name).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = m_name
        return best_match if best_ratio > 0.6 else None

    def scan_pairs(self, start_file=None, single_image=False):
        """Enumerate supported volumes in image_dir and load the initial case."""
        if self.image_dir and os.path.isfile(self.image_dir):
            start_file = start_file or os.path.basename(self.image_dir)
            self.image_dir = os.path.dirname(self.image_dir)
            single_image = True
        try:
            img_files = os.listdir(self.image_dir)
            valid_exts = uio.get_supported_extensions()
            img_set = {
                f
                for f in img_files
                if os.path.isfile(os.path.join(self.image_dir, f)) and any(f.lower().endswith(ext) for ext in valid_exts)
            }
            common_files = sorted(list(img_set))
        except Exception as e:
            messagebox.showerror("Error", f"Read failed: {e}")
            return

        if not common_files:
            messagebox.showwarning("No Data", "No matching files found.")
            self.file_list = []
            self.update_nav_buttons()
            return

        if single_image and start_file:
            self.file_list = [start_file]
            start_idx = 0
        else:
            self.file_list = common_files
            settings = Settings()
            last_file = settings.value("last_file", "")

            start_idx = 0
            if start_file and start_file in self.file_list:
                start_idx = self.file_list.index(start_file)
            elif self.output_dir and os.path.exists(self.output_dir):
                for i, fname in enumerate(self.file_list):
                    if not os.path.exists(os.path.join(self.output_dir, fname)):
                        start_idx = i
                        break
            elif last_file in self.file_list:
                start_idx = self.file_list.index(last_file)

        self.current_index = start_idx
        self.load_current_pair()

    def perform_search(self):
        """Jump to an image volume by 1-based index or case-insensitive substring match."""
        if not self.file_list:
            return
        query = self.search_input.get().strip()
        if not query:
            return
        found_index = -1
        if query.isdigit():
            idx = int(query) - 1
            if 0 <= idx < len(self.file_list):
                found_index = idx
        if found_index == -1:
            for i, fname in enumerate(self.file_list):
                if query.lower() in fname.lower():
                    found_index = i
                    break
        if found_index != -1:
            self.current_index = found_index
            self.load_current_pair()
            self.search_input.delete(0, tk.END)
        else:
            messagebox.showwarning("Not Found", f"Could not find match for:\n'{query}'")

    @staticmethod
    def _normalize_volume_to_uint8(raw_vol):
        """
        Normalize a 2D/3D volume into `uint8` [0, 255] in small cache-friendly chunks,
        avoiding multi-hundred-MB temporary float32/float64 full-volume allocations.
        """
        out = np.empty(raw_vol.shape, dtype=np.uint8)
        if raw_vol.size == 0:
            return out
        _min, _max = float(np.min(raw_vol)), float(np.max(raw_vol))
        span = _max - _min
        if not np.isfinite(span) or span <= 1e-12:
            out.fill(0)
            return out
        n0 = raw_vol.shape[0]
        step = max(1, min(16, n0))
        if span > 1e30 or abs(_min) > 1e30 or abs(_max) > 1e30:
            # Float64 fallback prevents float32 subtraction overflow on extreme finite dynamic ranges
            scale64 = 255.0 / span
            buf64 = np.empty((step,) + raw_vol.shape[1:], dtype=np.float64)
            for i in range(0, n0, step):
                sl = raw_vol[i : i + step]
                n = sl.shape[0]
                b = buf64[:n]
                np.copyto(b, sl)
                np.subtract(b, _min, out=b)
                np.multiply(b, scale64, out=b)
                np.clip(b, 0.0, 255.0, out=b)
                out[i : i + n] = b
            return out
        scale = np.float32(255.0 / span)
        mn_f = np.float32(_min)
        buf = np.empty((step,) + raw_vol.shape[1:], dtype=np.float32)
        for i in range(0, n0, step):
            sl = raw_vol[i : i + step]
            n = sl.shape[0]
            b = buf[:n]
            np.subtract(sl, mn_f, out=b)
            np.multiply(b, scale, out=b)
            np.clip(b, 0.0, 255.0, out=b)
            out[i : i + n] = b
        return out

    @staticmethod
    def _coerce_mask_dtype(data_mask):
        """Normalize loaded mask values to uint8 or uint16 with minimal peak memory."""
        if data_mask.size == 0:
            return np.zeros(data_mask.shape, dtype=np.uint8)
        if np.issubdtype(data_mask.dtype, np.unsignedinteger):
            max_label = int(np.max(data_mask))
            dtype = np.uint16 if max_label > 255 else np.uint8
            if data_mask.dtype == dtype and data_mask.flags["C_CONTIGUOUS"] and data_mask.flags["WRITEABLE"]:
                return data_mask
            return np.ascontiguousarray(data_mask, dtype=dtype)
        if np.issubdtype(data_mask.dtype, np.signedinteger):
            min_label = int(np.min(data_mask))
            max_label = int(np.max(data_mask))
            dtype = np.uint16 if max_label > 255 else np.uint8
            if min_label < 0:
                hi = 65535 if dtype == np.uint16 else 255
                return np.clip(data_mask, 0, hi).astype(dtype)
            return np.ascontiguousarray(data_mask, dtype=dtype)

        cleaned = np.nan_to_num(
            data_mask, copy=not bool(getattr(data_mask.flags, "writeable", False)), nan=0.0, posinf=0.0, neginf=0.0
        )
        max_label = float(np.max(cleaned))
        min_label = float(np.min(cleaned))
        dtype = np.uint16 if max_label > 255.5 else np.uint8
        hi = 65535.0 if dtype == np.uint16 else 255.0
        out = np.empty(cleaned.shape, dtype=dtype)
        n0 = cleaned.shape[0]
        step = max(1, min(16, n0))
        buf = np.empty((step,) + cleaned.shape[1:], dtype=np.float32)
        for i in range(0, n0, step):
            sl = cleaned[i : i + step]
            n = sl.shape[0]
            b = buf[:n]
            np.rint(sl, out=b)
            if min_label < 0.0 or max_label > hi:
                np.clip(b, 0.0, hi, out=b)
            out[i : i + n] = b
        return out

    def load_current_pair(self):
        """Load the current image volume, resolve its companion mask, and refresh UI state."""
        if not self.file_list or self.current_index < 0:
            return
        self.undo_stack.clear()
        if hasattr(self, "redo_stack"):
            self.redo_stack.clear()
        if hasattr(self, "clear_rg_cutlines"):
            self.clear_rg_cutlines()

        self.sb_brightness.set(0)
        self.sb_contrast.set(100)
        self.sb_zoom.set(100)
        self.lbl_overlay.reset_pan()

        filename = self.file_list[self.current_index]
        img_path = os.path.join(self.image_dir, filename)
        Settings().setValue("last_file", filename)

        try:
            data_img, self.affine, self.header, self.current_file_format_info = uio.read_universal_image(img_path)
            self.img_data_raw = np.nan_to_num(data_img, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            self.img_data = self._normalize_volume_to_uint8(self.img_data_raw)
            self._img_version = getattr(self, "_img_version", 0) + 1

            mask_loaded = False
            if getattr(self, "specific_mask_file", None) and os.path.exists(self.specific_mask_file):
                spec_base = os.path.basename(self.specific_mask_file)
                use_specific = (
                    getattr(self, "single_image_mode", False)
                    or spec_base == filename
                    or bool(self.get_best_mask_match(filename, [spec_base]))
                    or filename == getattr(self, "initial_start_file", None)
                )
                if use_specific:
                    try:
                        data_mask, _, _, _ = uio.read_universal_image(self.specific_mask_file, as_mask=True)
                        if data_mask.shape == self.img_data_raw.shape:
                            self.mask_data = self._coerce_mask_dtype(data_mask)
                            mask_loaded = True
                    except Exception as spec_err:
                        print(f"[Specific Mask Load Notice] Could not load specific mask {self.specific_mask_file}: {spec_err}")

            if not mask_loaded and self.mask_dir and os.path.exists(self.mask_dir):
                try:
                    valid_exts = uio.get_supported_extensions()
                    mask_files = [
                        f
                        for f in os.listdir(self.mask_dir)
                        if os.path.isfile(os.path.join(self.mask_dir, f))
                        and any(f.lower().endswith(ext) for ext in valid_exts)
                    ]
                    best_mask = self.get_best_mask_match(filename, mask_files)
                    if best_mask:
                        data_mask, _, _, _ = uio.read_universal_image(os.path.join(self.mask_dir, best_mask), as_mask=True)
                        if data_mask.shape == self.img_data_raw.shape:
                            self.mask_data = self._coerce_mask_dtype(data_mask)
                            mask_loaded = True
                except Exception as mask_err:
                    print(f"[Optional Mask Load Notice] Could not load mask for {filename}: {mask_err}")
                    mask_loaded = False

            if not mask_loaded:
                self.mask_data = np.zeros(self.img_data.shape, dtype=np.uint8)

            self.obdet_active = False
            self.obdet_boxes = []
            self.active_obdet_box_idx = None
            self.obdet_center_2d = None
            if hasattr(self, "btn_obdet") and self.btn_obdet.winfo_exists():
                self.btn_obdet.configure(text="ObDet", fg_color="#1b5e20")

            self.setup_dimensions()
            if hasattr(self, "_reset_label_selection_state"):
                self._reset_label_selection_state()
            self.update_views()
            self.update_volume_stats()
            self.update_nav_buttons()
            self.set_loaded_status()
            self.record_user_activity()
            self.update_csv_path_display()
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed: {e}")

    def update_nav_buttons(self):
        total = len(self.file_list)
        if total == 0:
            self.lbl_file_info.configure(text="No Data")
            self.btn_prev.configure(state="disabled")
            self.btn_next.configure(state="disabled")
            return
        self.lbl_file_info.configure(text=f"File {self.current_index + 1} of {total}:  {self.file_list[self.current_index]}")
        self.btn_prev.configure(state="normal" if self.current_index > 0 else "disabled")
        self.btn_next.configure(state="normal" if self.current_index < total - 1 else "disabled")

    def _confirm_save_before_nav(self):
        if getattr(self, "has_unsaved_changes", False):
            ans = messagebox.askyesnocancel(
                "Unsaved Changes", "You have unsaved mask changes.\n\nSave changes before proceeding?"
            )
            if ans is None:
                return False
            if ans is True:
                self.quick_save_mask()
        try:
            self.export_time_log_csv(show_msg=False)
        except Exception:
            pass
        return True

    def next_image(self):
        if self.current_index < len(self.file_list) - 1 and self._confirm_save_before_nav():
            self.current_index += 1
            self.load_current_pair()

    def prev_image(self):
        if self.current_index > 0 and self._confirm_save_before_nav():
            self.current_index -= 1
            self.load_current_pair()

    def open_imprep(self):
        """Open or focus the integrated ImPrep preprocessing suite."""
        try:
            from medimg_annotator.imprep.imprep_window import ImPrepWindow

            if self.imprep_window is None or not self.imprep_window.winfo_exists():
                self.imprep_window = ImPrepWindow(parent=self)
            else:
                self.imprep_window.deiconify()
                self.imprep_window.lift()
                self.imprep_window.focus()
        except Exception as e:
            messagebox.showerror("ImPrep Error", f"Failed to open ImPrep Suite:\n{str(e)}")

    def get_current_volume(self):
        """Return currently loaded volume data, affine, header, and filename for ImPrep."""
        if self.img_data is None:
            return None, None, None, ""
        fname = ""
        if self.file_list and 0 <= self.current_index < len(self.file_list):
            item = self.file_list[self.current_index]
            fname = os.path.basename(item[0] if isinstance(item, (list, tuple)) else str(item))
        vol_to_return = self.img_data_raw if self.img_data_raw is not None else self.img_data
        return vol_to_return, self.affine, self.header, fname

    def set_external_volume(self, vol_data, affine, header, name, as_mask=False):
        """Receive a processed 3D volume or mask from ImPrep and display it."""
        if vol_data is None:
            return
        if vol_data.ndim > 3 and vol_data.shape[2] == 1 and vol_data.shape[3] > 1:
            vol_data = np.squeeze(vol_data, axis=2)
        while vol_data.ndim > 3:
            vol_data = vol_data[..., 0]
        if vol_data.ndim == 2:
            vol_data = vol_data[:, :, np.newaxis]

        if as_mask:
            if self.img_data is not None and vol_data.shape != self.img_data.shape:
                messagebox.showerror(
                    "Dimension Mismatch", f"Mask shape {vol_data.shape} does not match image shape {self.img_data.shape}."
                )
                return
            if self.mask_data is not None and hasattr(self, "push_undo"):
                self.push_undo(force_3d=True)
            self.mask_data = self._coerce_mask_dtype(vol_data)
            self.set_unsaved_status()
            self.update_views()
            self.update_volume_stats()
            return

        if hasattr(self, "undo_stack"):
            self.undo_stack.clear()
        if hasattr(self, "redo_stack"):
            self.redo_stack.clear()
        if hasattr(self, "clear_rg_cutlines"):
            self.clear_rg_cutlines()

        self.img_data_raw = np.nan_to_num(
            np.asarray(vol_data, dtype=np.float32), copy=False, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.img_data = self._normalize_volume_to_uint8(self.img_data_raw)
        self._img_version = getattr(self, "_img_version", 0) + 1

        self.affine = np.copy(affine) if affine is not None else np.eye(4)
        self.header = header
        if self.mask_data is None or self.mask_data.shape != self.img_data.shape:
            self.mask_data = np.zeros(self.img_data.shape, dtype=np.uint8)

        self.setup_dimensions()
        if hasattr(self, "_reset_label_selection_state"):
            self._reset_label_selection_state()
        self.set_loaded_status()
        self.lbl_file_info.configure(text=f"[ImPrep] {name[:18]}", text_color="#00ffcc")
        self.update_views()
        self.update_volume_stats()
