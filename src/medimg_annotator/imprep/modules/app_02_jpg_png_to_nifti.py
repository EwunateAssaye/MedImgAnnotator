# imprep/modules/app_02_jpg_png_to_nifti.py
from medimg_annotator import imports as _imp
from medimg_annotator.imports import (
    Image,
    ctk,
    filedialog,
    messagebox,
    nib,
    np,
    os,
    threading,
    tk,
)

from medimg_annotator.imprep.base import natural_sort_key, ui_call
from medimg_annotator.imprep.config import COLORS, FONTS
from medimg_annotator.imprep.nifti_metadata import (
    apply_standard_header_fields,
    build_stack_metadata,
    embed_metadata_in_header,
    extract_2d_image_metadata,
    load_reference_metadata,
    write_sidecar_json,
)

SUPPORTED_2D_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _read_single_image_native(filepath):
    """Read a 2D image or multi-page TIFF preserving native bit-depth/dtype."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".tif", ".tiff") and _imp.tifffile is not None:
        return _imp.tifffile.imread(filepath)
    with Image.open(filepath) as pil_img:
        return np.array(pil_img)


def _to_grayscale_preserve_scale(img):
    """Convert RGB/RGBA 2D array to grayscale while preserving original bit-depth scale."""
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        ch = img.shape[2]
        if ch == 1:
            return img[..., 0]
        if ch in (3, 4):
            rgb = img[..., :3].astype(np.float64)
            lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            if np.issubdtype(img.dtype, np.integer):
                info = np.iinfo(img.dtype)
                return np.clip(np.round(lum), info.min, info.max).astype(img.dtype)
            return lum.astype(img.dtype)
        return np.mean(img, axis=2).astype(img.dtype)
    return img


class PngToNiftiFrame(ctk.CTkFrame):
    def __init__(self, parent, title, controller):
        super().__init__(parent, fg_color=COLORS["bg_dark"])
        self.controller = controller

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.output_name_var = tk.StringVar(value="volume_from_stack.nii.gz")
        self.ref_meta_var = tk.StringVar()

        self.spacing_x = tk.StringVar(value="1.0")
        self.spacing_y = tk.StringVar(value="1.0")
        self.spacing_z = tk.StringVar(value="1.0")  # Kept as alias synced with Slice Thickness
        self.slice_thickness_var = self.spacing_z
        self.slice_gap_var = tk.StringVar(value="0.0")
        self.effective_dz_var = tk.StringVar(value="Effective center-to-center dz (NIfTI pixdim[3]): 1.0000 mm")

        self.dtype_mode_var = tk.StringVar(value="preserve")
        self.embed_nifti_ext_var = tk.BooleanVar(value=True)
        self.save_json_sidecar_var = tk.BooleanVar(value=True)

        self.detected_summary_var = tk.StringVar(
            value="Select an input folder or multi-page TIFF to auto-detect embedded headers."
        )
        self.status_var = tk.StringVar(value="Ready")

        self._detected_source_info = None
        self._reference_metadata = None

        container = ctk.CTkScrollableFrame(self, fg_color=COLORS["bg_panel"], corner_radius=8)
        container.pack(fill="both", expand=True, padx=15, pady=15)

        # Header
        ctk.CTkLabel(container, text=title, font=FONTS["title"], text_color=COLORS["text_primary"], anchor="w").pack(
            fill="x", pady=(5, 2)
        )
        ctk.CTkLabel(
            container,
            text=(
                "Convert sequential 2D image slices (PNG, JPG, TIFF, BMP) or multi-page TIFF stacks "
                "into a calibrated 3D NIfTI volume while preserving pixel bit-depth, embedded TIFF/PNG/EXIF "
                "tags, Slice Thickness, Slice Gap, and Pixel Size."
            ),
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            anchor="w",
            wraplength=720,
            justify="left",
        ).pack(fill="x", pady=(0, 12))

        # I/O Card
        io_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        io_card.pack(fill="x", pady=6, padx=2)
        ctk.CTkLabel(
            io_card, text="Source & Output Configuration", font=FONTS["sub_header"], text_color=COLORS["text_secondary"]
        ).pack(anchor="w", padx=12, pady=(10, 6))

        in_row = ctk.CTkFrame(io_card, fg_color="transparent")
        in_row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(in_row, text="Input Folder / TIFF:", width=150, anchor="w", font=FONTS["body"]).pack(side="left")
        ctk.CTkEntry(in_row, textvariable=self.input_var, font=FONTS["small"], height=30).pack(
            side="left", fill="x", expand=True, padx=6
        )
        ctk.CTkButton(
            in_row,
            text="Folder",
            width=65,
            height=30,
            fg_color=COLORS["bg_panel"],
            hover_color=COLORS["accent"],
            command=self.browse_input,
        ).pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            in_row,
            text="3D TIFF",
            width=65,
            height=30,
            fg_color=COLORS["bg_panel"],
            hover_color=COLORS["accent"],
            command=self.browse_input_tiff,
        ).pack(side="right")

        self._make_row(io_card, "Output NIfTI Folder:", self.output_var, self.browse_output)

        name_row = ctk.CTkFrame(io_card, fg_color="transparent")
        name_row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(name_row, text="Output Filename:", width=150, anchor="w", font=FONTS["body"]).pack(side="left")
        ctk.CTkEntry(name_row, textvariable=self.output_name_var, font=FONTS["small"], height=30).pack(
            side="left", fill="x", expand=True, padx=6
        )

        ref_row = ctk.CTkFrame(io_card, fg_color="transparent")
        ref_row.pack(fill="x", padx=12, pady=(4, 8))
        ctk.CTkLabel(ref_row, text="Import Metadata (Opt):", width=150, anchor="w", font=FONTS["body"]).pack(side="left")
        ctk.CTkEntry(
            ref_row,
            textvariable=self.ref_meta_var,
            font=FONTS["small"],
            height=30,
            placeholder_text="Optional .json / .csv / .dcm / .nii.gz to copy spacing & tags",
        ).pack(side="left", fill="x", expand=True, padx=6)
        ctk.CTkButton(
            ref_row,
            text="Import",
            width=70,
            height=30,
            fg_color=COLORS["accent_secondary"],
            hover_color=COLORS["accent"],
            command=self.browse_reference_metadata,
        ).pack(side="right")

        # Detected Source Header Summary Banner
        det_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        det_card.pack(fill="x", pady=6, padx=2)
        det_hdr = ctk.CTkFrame(det_card, fg_color="transparent")
        det_hdr.pack(fill="x", padx=12, pady=(8, 2))
        ctk.CTkLabel(
            det_hdr,
            text="Detected Source Header Information",
            font=FONTS["sub_header"],
            text_color=COLORS["text_secondary"],
        ).pack(side="left")
        self.btn_apply_dpi = ctk.CTkButton(
            det_hdr,
            text="Apply Detected Spacing",
            width=150,
            height=24,
            font=FONTS["small"],
            fg_color=COLORS["bg_panel"],
            hover_color=COLORS["accent"],
            command=self.apply_detected_spacing,
        )
        self.btn_apply_dpi.pack(side="right")

        ctk.CTkLabel(
            det_card,
            textvariable=self.detected_summary_var,
            font=FONTS["small"],
            text_color=COLORS["accent"],
            anchor="w",
            justify="left",
            wraplength=700,
        ).pack(fill="x", padx=12, pady=(2, 10))

        # Physical Geometry Card
        sp_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        sp_card.pack(fill="x", pady=6, padx=2)
        ctk.CTkLabel(
            sp_card,
            text="Physical Geometry & Slice Spacing (mm)",
            font=FONTS["sub_header"],
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w", padx=12, pady=(10, 6))

        sp_row1 = ctk.CTkFrame(sp_card, fg_color="transparent")
        sp_row1.pack(fill="x", padx=12, pady=(0, 6))

        ctk.CTkLabel(sp_row1, text="Pixel Size X (dx):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(sp_row1, textvariable=self.spacing_x, width=75, height=28).pack(side="left", padx=(0, 16))

        ctk.CTkLabel(sp_row1, text="Pixel Size Y (dy):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(sp_row1, textvariable=self.spacing_y, width=75, height=28).pack(side="left", padx=(0, 16))

        sp_row2 = ctk.CTkFrame(sp_card, fg_color="transparent")
        sp_row2.pack(fill="x", padx=12, pady=(0, 6))

        ctk.CTkLabel(sp_row2, text="Slice Thickness (mm):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        e_st = ctk.CTkEntry(sp_row2, textvariable=self.slice_thickness_var, width=75, height=28)
        e_st.pack(side="left", padx=(0, 16))

        ctk.CTkLabel(sp_row2, text="Slice Gap (mm):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        e_sg = ctk.CTkEntry(sp_row2, textvariable=self.slice_gap_var, width=75, height=28)
        e_sg.pack(side="left", padx=(0, 16))

        e_st.bind("<KeyRelease>", lambda _e: self._update_effective_dz())
        e_sg.bind("<KeyRelease>", lambda _e: self._update_effective_dz())

        ctk.CTkLabel(
            sp_card,
            textvariable=self.effective_dz_var,
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))

        # Pixel Data & Header Preservation Card
        pix_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        pix_card.pack(fill="x", pady=6, padx=2)
        ctk.CTkLabel(
            pix_card,
            text="Pixel Information & NIfTI Header Preservation",
            font=FONTS["sub_header"],
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w", padx=12, pady=(10, 6))

        dtype_row = ctk.CTkFrame(pix_card, fg_color="transparent")
        dtype_row.pack(fill="x", padx=12, pady=(0, 6))
        ctk.CTkLabel(dtype_row, text="Output Pixel Dtype:", font=FONTS["small"], width=130, anchor="w").pack(side="left")
        ctk.CTkOptionMenu(
            dtype_row,
            variable=self.dtype_mode_var,
            values=["preserve", "float32", "int16", "uint16", "uint8"],
            width=180,
            height=28,
            fg_color=COLORS["bg_panel"],
            button_color=COLORS["accent"],
        ).pack(side="left", padx=(4, 10))
        ctk.CTkLabel(
            dtype_row,
            text="('preserve' keeps native 8/16-bit range intact)",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        ).pack(side="left")

        ctk.CTkCheckBox(
            pix_card,
            text="Embed full header metadata inside NIfTI file (NIfTI-1 Header Extension, ecode=6)",
            variable=self.embed_nifti_ext_var,
            font=FONTS["body"],
        ).pack(anchor="w", padx=14, pady=3)

        ctk.CTkCheckBox(
            pix_card,
            text="Export companion BIDS-style .json sidecar alongside output .nii.gz",
            variable=self.save_json_sidecar_var,
            font=FONTS["body"],
        ).pack(anchor="w", padx=14, pady=(3, 10))

        # Action Buttons
        btn_frame = ctk.CTkFrame(container, fg_color="transparent")
        btn_frame.pack(fill="x", pady=12, padx=2)

        self.btn_run = ctk.CTkButton(
            btn_frame,
            text="CONVERT STACK TO NIFTI",
            font=FONTS["button"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            height=40,
            command=self.run,
        )
        self.btn_run.pack(fill="x")

        self.lbl_status = ctk.CTkLabel(
            container,
            textvariable=self.status_var,
            font=FONTS["body"],
            text_color=COLORS["accent"],
            anchor="w",
            wraplength=700,
            justify="left",
        )
        self.lbl_status.pack(fill="x", pady=5)

    def _make_row(self, parent, label, var, cmd):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row, text=label, width=150, anchor="w", font=FONTS["body"]).pack(side="left")
        ctk.CTkEntry(row, textvariable=var, font=FONTS["small"], height=30).pack(
            side="left", fill="x", expand=True, padx=6
        )
        ctk.CTkButton(
            row, text="Browse", width=70, height=30, fg_color=COLORS["bg_panel"], hover_color=COLORS["accent"], command=cmd
        ).pack(side="right")

    def _update_effective_dz(self):
        try:
            st = float(self.slice_thickness_var.get())
            sg = float(self.slice_gap_var.get())
            dz = st + sg
            self.effective_dz_var.set(
                f"Effective center-to-center dz (NIfTI pixdim[3]): {dz:.4f} mm  "
                f"(Thickness={st:.4f} mm, Gap={sg:.4f} mm)"
            )
        except Exception:
            self.effective_dz_var.set("Effective center-to-center dz: enter valid numeric Slice Thickness & Gap")

    def browse_input(self):
        f = filedialog.askdirectory(title="Select Folder with 2D Images (PNG, JPG, TIFF, BMP)")
        if f:
            self.input_var.set(f)
            base = os.path.basename(os.path.normpath(f)) or "volume_from_stack"
            self.output_name_var.set(f"{base}.nii.gz")
            self._inspect_source_input(f)

    def browse_input_tiff(self):
        f = filedialog.askopenfilename(
            title="Select Multi-Page / 3D TIFF File",
            filetypes=[("TIFF Images", "*.tif *.tiff"), ("All Files", "*.*")],
        )
        if f:
            self.input_var.set(f)
            stem = os.path.splitext(os.path.basename(f))[0]
            self.output_name_var.set(f"{stem}.nii.gz")
            self._inspect_source_input(f)

    def browse_output(self):
        f = filedialog.askdirectory(title="Select Output Folder")
        if f:
            self.output_var.set(f)

    def browse_reference_metadata(self):
        f = filedialog.askopenfilename(
            title="Import Reference Metadata (JSON / CSV / DICOM / NIfTI)",
            filetypes=[
                ("Supported Metadata Sources", "*.json *.csv *.dcm *.ima *.dicom *.nii *.nii.gz"),
                ("JSON Sidecar", "*.json"),
                ("CSV Table", "*.csv"),
                ("DICOM File", "*.dcm *.ima *.dicom"),
                ("NIfTI Volume", "*.nii *.nii.gz"),
                ("All Files", "*.*"),
            ],
        )
        if not f:
            return
        self.ref_meta_var.set(f)
        try:
            ref_meta = load_reference_metadata(f)
            if not ref_meta:
                messagebox.showwarning("No Metadata Found", "Could not extract geometry metadata from the selected file.")
                return
            self._reference_metadata = ref_meta
            geom = ref_meta.get("Geometry", {})
            ps_xy = geom.get("PixelSizeMM")
            if ps_xy and len(ps_xy) >= 2:
                self.spacing_x.set(f"{float(ps_xy[0]):.6g}")
                self.spacing_y.set(f"{float(ps_xy[1]):.6g}")
            if geom.get("SliceThickness") is not None:
                self.slice_thickness_var.set(f"{float(geom['SliceThickness']):.6g}")
            if geom.get("SliceGap") is not None:
                self.slice_gap_var.set(f"{float(geom['SliceGap']):.6g}")
            self._update_effective_dz()
            self.status_var.set(f"Imported metadata from {os.path.basename(f)}.")
        except Exception as e:
            messagebox.showerror("Import Failed", f"Failed to import reference metadata:\n{e}")

    def _collect_input_files(self, in_path):
        if os.path.isfile(in_path):
            return [in_path]
        if os.path.isdir(in_path):
            names = sorted(
                (f for f in os.listdir(in_path) if f.lower().endswith(SUPPORTED_2D_EXTS)),
                key=natural_sort_key,
            )
            return [os.path.join(in_path, n) for n in names]
        return []

    def _inspect_source_input(self, in_path):
        files = self._collect_input_files(in_path)
        if not files:
            self._detected_source_info = None
            self.detected_summary_var.set("No compatible PNG, JPG, TIFF, or BMP files found.")
            return
        info = extract_2d_image_metadata(files)
        self._detected_source_info = info
        self.detected_summary_var.set(info.get("summary_text", "Metadata inspection complete."))
        if info.get("is_calibrated"):
            self.apply_detected_spacing(silent=True)

    def apply_detected_spacing(self, silent=False):
        info = self._detected_source_info
        if not info:
            if not silent:
                messagebox.showinfo("No Detected Tags", "No spacing tags were detected from the current input.")
            return
        applied = False
        if info.get("detected_dx_mm"):
            self.spacing_x.set(f"{float(info['detected_dx_mm']):.6g}")
            applied = True
        if info.get("detected_dy_mm"):
            self.spacing_y.set(f"{float(info['detected_dy_mm']):.6g}")
            applied = True
        if info.get("detected_slice_thickness_mm"):
            self.slice_thickness_var.set(f"{float(info['detected_slice_thickness_mm']):.6g}")
            applied = True
        elif info.get("detected_dz_mm"):
            self.slice_thickness_var.set(f"{float(info['detected_dz_mm']):.6g}")
            applied = True
        if info.get("detected_slice_gap_mm") is not None:
            self.slice_gap_var.set(f"{float(info['detected_slice_gap_mm']):.6g}")
            applied = True
        self._update_effective_dz()
        if not applied and not silent:
            messagebox.showinfo(
                "No Spacing Tags",
                "The source images do not contain embedded physical pixel/slice spacing tags.",
            )

    def _cast_volume_dtype(self, vol, dtype_mode):
        if dtype_mode == "preserve":
            if vol.dtype in (np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.float32, np.float64):
                return vol
            return vol.astype(np.float32)
        if dtype_mode == "float32":
            return vol.astype(np.float32)
        if dtype_mode == "int16":
            return np.clip(np.round(vol), -32768, 32767).astype(np.int16)
        if dtype_mode == "uint16":
            return np.clip(np.round(vol), 0, 65535).astype(np.uint16)
        if dtype_mode == "uint8":
            mn, mx = float(np.min(vol)), float(np.max(vol))
            if vol.dtype == np.uint8:
                return vol
            if mx <= 255.0 and mn >= 0.0:
                return np.clip(np.round(vol), 0, 255).astype(np.uint8)
            if mx > mn:
                return np.clip(np.round((vol - mn) / (mx - mn) * 255.0), 0, 255).astype(np.uint8)
            return np.zeros(vol.shape, dtype=np.uint8)
        return vol.astype(np.float32)

    def run(self):
        in_dir = self.input_var.get().strip()
        out_dir = self.output_var.get().strip()
        try:
            dx = float(self.spacing_x.get())
            dy = float(self.spacing_y.get())
            st = float(self.slice_thickness_var.get())
            sg = float(self.slice_gap_var.get())
            if dx <= 0 or dy <= 0 or st <= 0 or (st + sg) <= 0:
                raise ValueError("Pixel sizes, Slice Thickness, and (Slice Thickness + Slice Gap) must be positive.")
        except Exception as e:
            messagebox.showerror("Invalid Spacing", f"Please enter valid numeric spacing values:\n{e}")
            return

        out_name = self.output_name_var.get().strip() or "volume_from_stack.nii.gz"
        if not out_name.lower().endswith((".nii", ".nii.gz")):
            out_name += ".nii.gz"

        threading.Thread(
            target=self._proc,
            kwargs={
                "in_dir": in_dir,
                "out_dir": out_dir,
                "spacing": (dx, dy, st),
                "slice_gap": sg,
                "out_name": out_name,
                "dtype_mode": self.dtype_mode_var.get(),
                "embed_ext": bool(self.embed_nifti_ext_var.get()),
                "save_sidecar": bool(self.save_json_sidecar_var.get()),
            },
            daemon=True,
        ).start()

    def _proc(
        self,
        in_dir=None,
        out_dir=None,
        spacing=None,
        slice_gap=None,
        out_name=None,
        dtype_mode=None,
        embed_ext=None,
        save_sidecar=None,
    ):
        if in_dir is None:
            in_dir = self.input_var.get().strip()
        if out_dir is None:
            out_dir = self.output_var.get().strip()
        if spacing is None:
            try:
                spacing = (float(self.spacing_x.get()), float(self.spacing_y.get()), float(self.slice_thickness_var.get()))
            except Exception:
                spacing = (1.0, 1.0, 1.0)
        if slice_gap is None:
            try:
                slice_gap = float(self.slice_gap_var.get())
            except Exception:
                slice_gap = 0.0
        if out_name is None:
            out_name = self.output_name_var.get().strip() or "volume_from_stack.nii.gz"
            if not out_name.lower().endswith((".nii", ".nii.gz")):
                out_name += ".nii.gz"
        if dtype_mode is None:
            dtype_mode = self.dtype_mode_var.get()
        if embed_ext is None:
            embed_ext = bool(self.embed_nifti_ext_var.get())
        if save_sidecar is None:
            save_sidecar = bool(self.save_json_sidecar_var.get())

        if not in_dir or not out_dir:
            ui_call(self, lambda: messagebox.showerror("Missing Paths", "Please specify both input and output paths."))
            return

        try:
            ui_call(self, lambda: self.btn_run.configure(state="disabled", text="CONVERTING..."))
            ui_call(self, lambda: self.status_var.set("Scanning source image(s) and reading embedded header tags..."))

            files = self._collect_input_files(in_dir)
            if not files:
                ui_call(
                    self,
                    lambda: messagebox.showwarning("No Images", "No compatible 2D image or TIFF files found."),
                )
                return

            source_info = (
                self._detected_source_info
                if (self._detected_source_info and self.input_var.get().strip() == in_dir)
                else extract_2d_image_metadata(files)
            )

            if len(files) == 1 and source_info.get("is_multipage_tiff"):
                ui_call(
                    self,
                    lambda n=source_info.get("num_slices"): self.status_var.set(f"Reading multi-page 3D TIFF ({n} slices)..."),
                )
                raw_stack = _read_single_image_native(files[0])
                if raw_stack.ndim == 4 and raw_stack.shape[-1] in (3, 4):
                    raw_stack = np.stack(
                        [_to_grayscale_preserve_scale(raw_stack[k]) for k in range(raw_stack.shape[0])],
                        axis=0,
                    )
                if raw_stack.ndim == 3:
                    # (D, H, W) -> (W, H, D) for standard NIfTI (X, Y, Z)
                    vol = np.transpose(raw_stack, (2, 1, 0))
                elif raw_stack.ndim == 2:
                    vol = np.transpose(raw_stack, (1, 0))[:, :, np.newaxis]
                else:
                    raise ValueError(f"Unsupported TIFF array dimensions: {raw_stack.shape}")
            else:
                ui_call(self, lambda n=len(files): self.status_var.set(f"Stacking {n} naturally sorted slice(s)..."))
                slices = []
                ref_shape = None
                for fpath in files:
                    img = _read_single_image_native(fpath)
                    if img.ndim == 3 and img.shape[2] not in (1, 3, 4) and len(files) == 1:
                        slices = [img[k] for k in range(img.shape[0])]
                        break
                    img_gray = _to_grayscale_preserve_scale(img)
                    if ref_shape is None:
                        ref_shape = img_gray.shape
                    elif img_gray.shape != ref_shape:
                        raise ValueError(
                            f"Slice '{os.path.basename(fpath)}' has shape {img_gray.shape}, expected {ref_shape}."
                        )
                    slices.append(img_gray)

                # Stack (H, W) -> (H, W, D) -> transpose to (W, H, D) so axis 0 = X (dx), axis 1 = Y (dy)
                vol = np.transpose(np.stack(slices, axis=-1), (1, 0, 2))

            vol = self._cast_volume_dtype(vol, dtype_mode)

            dx, dy, st = float(spacing[0]), float(spacing[1]), float(spacing[2])
            sg = float(slice_gap)
            dz = st + sg
            if dz <= 0:
                dz = st if st > 0 else 1.0

            os.makedirs(out_dir, exist_ok=True)
            affine = np.diag([dx, dy, dz, 1.0])
            hdr = nib.Nifti1Header()
            hdr.set_data_shape(vol.shape)
            hdr.set_data_dtype(vol.dtype)
            hdr.set_xyzt_units("mm")
            hdr.set_zooms((dx, dy, dz))
            hdr.set_sform(affine, code=1)
            hdr.set_qform(affine, code=1)

            meta = build_stack_metadata(
                source_info=source_info,
                dx_mm=dx,
                dy_mm=dy,
                slice_thickness_mm=st,
                slice_gap_mm=sg,
                saved_dtype=vol.dtype,
                volume_shape=vol.shape,
                min_val=float(np.nanmin(vol)),
                max_val=float(np.nanmax(vol)),
                reference_metadata=self._reference_metadata,
            )

            apply_standard_header_fields(hdr, meta, set_window=True)
            if embed_ext:
                embed_metadata_in_header(hdr, meta)

            nii = nib.Nifti1Image(vol, affine, hdr)
            out_file = os.path.join(out_dir, out_name)
            nib.save(nii, out_file)

            sidecar_path = None
            if save_sidecar:
                sidecar_path = write_sidecar_json(out_file, meta)

            summary = (
                f"3D NIfTI volume created:\n{out_file}\n\n"
                f"• Shape (X×Y×Z): {vol.shape[0]} × {vol.shape[1]} × {vol.shape[2]}\n"
                f"• Dtype: {vol.dtype}\n"
                f"• Pixel Size: {dx:.4g} × {dy:.4g} mm\n"
                f"• Slice Thickness: {st:.4g} mm | Slice Gap: {sg:.4g} mm | NIfTI dz: {dz:.4g} mm\n"
                f"• Embedded NIfTI Header Extension: {'Yes' if embed_ext else 'No'}"
            )
            if sidecar_path:
                summary += f"\n• Companion JSON Sidecar: {os.path.basename(sidecar_path)}"

            ui_call(self, lambda: self.status_var.set("Conversion completed successfully with header metadata preserved!"))
            ui_call(self, lambda m=summary: messagebox.showinfo("Success", m))
        except Exception as e:
            err_msg = str(e)
            ui_call(self, lambda m=err_msg: self.status_var.set(f"Error: {m}"))
            ui_call(self, lambda m=err_msg: messagebox.showerror("Conversion Failed", m))
        finally:
            ui_call(self, lambda: self.btn_run.configure(state="normal", text="CONVERT STACK TO NIFTI"))
