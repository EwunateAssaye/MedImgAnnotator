# imprep/modules/app_17_header_inspector.py
"""
NIfTI Header & Metadata Inspector / Repair Tool for ImPrep.

Lets users inspect, verify, repair, and export:
  - Standard NIfTI-1 348-byte header fields (pixdim, affine, units, dtype, cal_min/max, descrip)
  - Embedded NIfTI-1 Header Extension metadata (Slice Thickness, Slice Gap, Pixel Spacing, Pixel Info)
  - Companion BIDS-style .json sidecar files
"""

from medimg_annotator.imports import (
    ctk,
    filedialog,
    json,
    messagebox,
    nib,
    np,
    os,
    tempfile,
    tk,
)

from medimg_annotator.imprep.config import COLORS, FONTS
from medimg_annotator.imprep.nifti_metadata import (
    METADATA_SCHEMA_VERSION,
    attach_metadata_to_existing_nifti,
    get_sidecar_path,
    inspect_nifti_file,
    inspect_nifti_header,
    load_reference_metadata,
    write_sidecar_json,
)


class HeaderInspectorFrame(ctk.CTkFrame):
    def __init__(self, parent, title, controller):
        super().__init__(parent, fg_color=COLORS["bg_dark"])
        self.controller = controller

        self.filepath_var = tk.StringVar()
        self.status_var = tk.StringVar(
            value="Load a NIfTI file (or pull from Workbench / Annotator) to inspect headers."
        )

        self.badge_ext_var = tk.StringVar(value="Embedded NIfTI Extension: —")
        self.badge_json_var = tk.StringVar(value="Companion .json Sidecar: —")
        self.geom_summary_var = tk.StringVar(value="No file loaded.")
        self.pixel_summary_var = tk.StringVar(value="No file loaded.")

        self.edit_dx = tk.StringVar()
        self.edit_dy = tk.StringVar()
        self.edit_st = tk.StringVar()
        self.edit_sg = tk.StringVar()
        self.edit_modality = tk.StringVar()
        self.edit_rescale_type = tk.StringVar()
        self.save_sidecar_var = tk.BooleanVar(value=True)

        self._current_report = None
        self._current_filepath = None
        self._loaded_metadata = None

        container = ctk.CTkScrollableFrame(self, fg_color=COLORS["bg_panel"], corner_radius=8)
        container.pack(fill="both", expand=True, padx=15, pady=15)

        # Title
        ctk.CTkLabel(container, text=title, font=FONTS["title"], text_color=COLORS["text_primary"], anchor="w").pack(
            fill="x", pady=(5, 2)
        )
        ctk.CTkLabel(
            container,
            text=(
                "Inspect and repair NIfTI header information, embedded NIfTI-1 Header Extensions, "
                "and companion .json sidecars (Slice Thickness, Slice Gap, Pixel Size, Pixel Info)."
            ),
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            anchor="w",
            wraplength=760,
            justify="left",
        ).pack(fill="x", pady=(0, 12))

        # Source Selector Card
        src_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        src_card.pack(fill="x", pady=6, padx=2)
        ctk.CTkLabel(
            src_card, text="Select NIfTI Source", font=FONTS["sub_header"], text_color=COLORS["text_secondary"]
        ).pack(anchor="w", padx=12, pady=(10, 6))

        file_row = ctk.CTkFrame(src_card, fg_color="transparent")
        file_row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(file_row, text="NIfTI File:", width=90, anchor="w", font=FONTS["body"]).pack(side="left")
        ctk.CTkEntry(file_row, textvariable=self.filepath_var, font=FONTS["small"], height=30).pack(
            side="left", fill="x", expand=True, padx=6
        )
        ctk.CTkButton(
            file_row,
            text="Browse",
            width=75,
            height=30,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            command=self.browse_nifti,
        ).pack(side="right")

        quick_row = ctk.CTkFrame(src_card, fg_color="transparent")
        quick_row.pack(fill="x", padx=12, pady=(2, 10))
        ctk.CTkButton(
            quick_row,
            text="⬇ Inspect Workbench Volume",
            height=28,
            font=FONTS["small"],
            fg_color=COLORS["accent_secondary"],
            hover_color=COLORS["accent_hover"],
            command=self.inspect_workbench,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            quick_row,
            text="📥 Inspect Annotator Volume (Read-Only)",
            height=28,
            font=FONTS["small"],
            fg_color="#3a4b5c",
            hover_color="#2b3846",
            command=self.inspect_annotator,
        ).pack(side="left")

        # Preservation Status Badges
        badge_row = ctk.CTkFrame(container, fg_color="transparent")
        badge_row.pack(fill="x", pady=4, padx=2)
        self.lbl_badge_ext = ctk.CTkLabel(
            badge_row,
            textvariable=self.badge_ext_var,
            font=FONTS["body_bold"],
            text_color=COLORS["text_muted"],
            fg_color=COLORS["bg_card"],
            corner_radius=6,
            padx=12,
            pady=6,
        )
        self.lbl_badge_ext.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.lbl_badge_json = ctk.CTkLabel(
            badge_row,
            textvariable=self.badge_json_var,
            font=FONTS["body_bold"],
            text_color=COLORS["text_muted"],
            fg_color=COLORS["bg_card"],
            corner_radius=6,
            padx=12,
            pady=6,
        )
        self.lbl_badge_json.pack(side="right", fill="x", expand=True, padx=(6, 0))

        # Two-Column Clinical Summary Cards
        cards_row = ctk.CTkFrame(container, fg_color="transparent")
        cards_row.pack(fill="x", pady=6, padx=2)
        cards_row.grid_columnconfigure((0, 1), weight=1)

        geom_card = ctk.CTkFrame(cards_row, fg_color=COLORS["bg_card"], corner_radius=6)
        geom_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ctk.CTkLabel(geom_card, text="Geometry & Slice Spacing", font=FONTS["sub_header"], text_color=COLORS["accent"]).pack(
            anchor="w", padx=12, pady=(10, 4)
        )
        ctk.CTkLabel(
            geom_card,
            textvariable=self.geom_summary_var,
            font=("Consolas", 10),
            text_color=COLORS["text_secondary"],
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))

        pix_card = ctk.CTkFrame(cards_row, fg_color=COLORS["bg_card"], corner_radius=6)
        pix_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        ctk.CTkLabel(pix_card, text="Pixel & Intensity Information", font=FONTS["sub_header"], text_color=COLORS["accent"]).pack(
            anchor="w", padx=12, pady=(10, 4)
        )
        ctk.CTkLabel(
            pix_card,
            textvariable=self.pixel_summary_var,
            font=("Consolas", 10),
            text_color=COLORS["text_secondary"],
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))

        # Repair / Embed Metadata Card
        edit_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        edit_card.pack(fill="x", pady=6, padx=2)
        edit_hdr = ctk.CTkFrame(edit_card, fg_color="transparent")
        edit_hdr.pack(fill="x", padx=12, pady=(10, 6))
        ctk.CTkLabel(
            edit_hdr,
            text="Edit / Repair & Embed Header Metadata into NIfTI",
            font=FONTS["sub_header"],
            text_color=COLORS["text_secondary"],
        ).pack(side="left")
        ctk.CTkButton(
            edit_hdr,
            text="Import from DICOM / JSON / CSV",
            height=26,
            font=FONTS["small"],
            fg_color=COLORS["accent_secondary"],
            hover_color=COLORS["accent"],
            command=self.import_reference,
        ).pack(side="right")

        row_e1 = ctk.CTkFrame(edit_card, fg_color="transparent")
        row_e1.pack(fill="x", padx=12, pady=3)
        ctk.CTkLabel(row_e1, text="Pixel X (dx, mm):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(row_e1, textvariable=self.edit_dx, width=70, height=28).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(row_e1, text="Pixel Y (dy, mm):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(row_e1, textvariable=self.edit_dy, width=70, height=28).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(row_e1, text="Slice Thickness (mm):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(row_e1, textvariable=self.edit_st, width=70, height=28).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(row_e1, text="Slice Gap (mm):", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(row_e1, textvariable=self.edit_sg, width=70, height=28).pack(side="left")

        row_e2 = ctk.CTkFrame(edit_card, fg_color="transparent")
        row_e2.pack(fill="x", padx=12, pady=3)
        ctk.CTkLabel(row_e2, text="Modality:", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(row_e2, textvariable=self.edit_modality, width=80, height=28, placeholder_text="CT / MR").pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkLabel(row_e2, text="Rescale Type:", font=FONTS["small"]).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(row_e2, textvariable=self.edit_rescale_type, width=90, height=28, placeholder_text="HU / US").pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkCheckBox(
            row_e2, text="Also save companion .json sidecar", variable=self.save_sidecar_var, font=FONTS["small"]
        ).pack(side="left")

        btn_row = ctk.CTkFrame(edit_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(6, 10))
        ctk.CTkButton(
            btn_row,
            text="EMBED & SAVE UPDATED NIFTI (SAVE AS...)",
            height=34,
            font=FONTS["button"],
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            command=self.save_repaired_nifti,
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(
            btn_row,
            text="Export .json Sidecar",
            width=160,
            height=34,
            font=FONTS["small"],
            fg_color=COLORS["bg_panel"],
            hover_color=COLORS["accent"],
            command=self.export_sidecar_only,
        ).pack(side="right")

        # Full Raw Metadata Box
        raw_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        raw_card.pack(fill="both", expand=True, pady=6, padx=2)
        ctk.CTkLabel(
            raw_card,
            text="Complete NIfTI Header & Embedded JSON Details",
            font=FONTS["sub_header"],
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self.raw_box = ctk.CTkTextbox(
            raw_card, height=260, font=("Consolas", 10), text_color=COLORS["text_secondary"], fg_color=COLORS["bg_dark"]
        )
        self.raw_box.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        ctk.CTkLabel(container, textvariable=self.status_var, font=FONTS["small"], text_color=COLORS["accent"], anchor="w").pack(
            fill="x", padx=4, pady=(2, 6)
        )

    def browse_nifti(self):
        f = filedialog.askopenfilename(
            title="Select NIfTI File to Inspect",
            filetypes=[("NIfTI Images", "*.nii *.nii.gz"), ("All Files", "*.*")],
        )
        if f:
            self.filepath_var.set(f)
            self._load_file(f)

    def _load_file(self, filepath):
        try:
            report = inspect_nifti_file(filepath)
            self._current_filepath = filepath
            self._current_report = report
            self._loaded_metadata = dict(report.get("active_metadata") or {})
            self._display_report(report)
            self.status_var.set(f"Loaded header metadata from: {os.path.basename(filepath)}")
        except Exception as e:
            messagebox.showerror("Inspection Failed", f"Could not inspect NIfTI file:\n{e}")

    def inspect_workbench(self):
        hdr = getattr(self.controller, "shared_header", None)
        aff = getattr(self.controller, "shared_affine", None)
        fname = getattr(self.controller, "shared_fname", "workbench_vol.nii.gz")
        if hdr is None:
            messagebox.showinfo("Workbench Empty", "No volume is currently in ImPrep Workbench RAM.")
            return
        report = inspect_nifti_header(hdr, affine=aff, filepath=None)
        self._current_filepath = None
        self._current_report = report
        self._loaded_metadata = dict(report.get("active_metadata") or {})
        self.filepath_var.set(f"[Workbench RAM] {fname}")
        self._display_report(report)
        self.status_var.set(f"Inspected Workbench volume '{fname}' (read-only).")

    def inspect_annotator(self):
        editor = getattr(self.controller, "editor", None)
        if editor is None or getattr(editor, "header", None) is None:
            messagebox.showinfo("No Annotator Volume", "No active volume loaded in MedImgAnnotator.")
            return
        img_path = None
        try:
            idx = getattr(editor, "current_index", 0)
            fl = getattr(editor, "file_list", [])
            img_dir = getattr(editor, "image_dir", "")
            if fl and 0 <= idx < len(fl):
                item = fl[idx]
                cand = item[0] if isinstance(item, (list, tuple)) else str(item)
                if not os.path.isabs(cand) and img_dir:
                    cand = os.path.join(img_dir, cand)
                if os.path.isfile(cand):
                    img_path = cand
        except Exception:
            pass
        report = inspect_nifti_header(editor.header, affine=getattr(editor, "affine", None), filepath=img_path)
        self._current_filepath = img_path
        self._current_report = report
        self._loaded_metadata = dict(report.get("active_metadata") or {})
        self.filepath_var.set(img_path or "[MedImgAnnotator Active Volume]")
        self._display_report(report)
        self.status_var.set("Inspected active MedImgAnnotator volume (read-only).")

    def _display_report(self, report):
        nh = report.get("nifti_header", {})
        meta = report.get("active_metadata") or {}
        geom = meta.get("Geometry", {})
        pix = meta.get("PixelInformation", {})
        acq = meta.get("Acquisition", {})

        has_ext = report.get("has_embedded_extension", False)
        has_json = report.get("has_sidecar_json", False)

        self.badge_ext_var.set(f"Embedded NIfTI Extension: {'PRESENT (Self-Contained)' if has_ext else 'Not Embedded'}")
        self.lbl_badge_ext.configure(text_color=COLORS["success"] if has_ext else COLORS["warning"])

        self.badge_json_var.set(f"Companion .json Sidecar: {'PRESENT' if has_json else 'Not Found'}")
        self.lbl_badge_json.configure(text_color=COLORS["success"] if has_json else COLORS["text_muted"])

        zooms = nh.get("zooms", [])
        dx = (geom.get("PixelSizeMM") or [None, None])[0] or (zooms[0] if len(zooms) > 0 else None)
        dy = (geom.get("PixelSizeMM") or [None, None])[1] or (zooms[1] if len(zooms) > 1 else None)
        dz_nifti = zooms[2] if len(zooms) > 2 else geom.get("SpacingBetweenSlices")
        st = geom.get("SliceThickness")
        sg = geom.get("SliceGap")
        sbs = geom.get("SpacingBetweenSlices") or dz_nifti

        geom_lines = [
            f"Matrix Shape        : {nh.get('shape', 'N/A')}",
            f"Orientation         : {nh.get('orientation', 'N/A')}  (Units: {nh.get('spatial_unit', 'unknown')})",
            f"Pixel Size (dx×dy)  : {dx if dx is not None else 'N/A'} × {dy if dy is not None else 'N/A'} mm",
            f"DICOM PixelSpacing  : {geom.get('PixelSpacing', 'N/A')}",
            f"Slice Thickness     : {f'{st} mm' if st is not None else 'Not stored (only NIfTI dz)'}",
            f"Slice Gap           : {f'{sg} mm' if sg is not None else 'Not stored'}",
            f"Center-to-Center dz : {f'{sbs} mm' if sbs is not None else 'N/A'}  (NIfTI pixdim[3]={dz_nifti})",
            f"Gap Source / Uniform: {geom.get('SliceGapMethod', 'N/A')} | Uniform={geom.get('SliceGapUniform', 'N/A')}",
        ]
        self.geom_summary_var.set("\n".join(geom_lines))

        pix_lines = [
            f"Saved NIfTI Dtype   : {nh.get('datatype', 'N/A')} ({nh.get('bitpix', '?')}-bit)",
            f"Original Dtype      : {pix.get('OriginalDtype', 'N/A')}  (Source: {meta.get('SourceFormat', 'NIfTI')})",
            f"Bits Alloc / Stored : {pix.get('BitsAllocated', 'N/A')} / {pix.get('BitsStored', 'N/A')}  (HighBit: {pix.get('HighBit', 'N/A')})",
            f"Pixel Rep / Photo   : {pix.get('PixelRepresentationLabel', 'N/A')} | {pix.get('PhotometricInterpretation', 'N/A')}",
            f"Rescale Slope/Inter : {pix.get('RescaleSlope', nh.get('scl_slope', 'N/A'))} / {pix.get('RescaleIntercept', nh.get('scl_inter', 'N/A'))} ({pix.get('RescaleType', 'N/A')})",
            f"Window Center/Width : {pix.get('WindowCenter', 'N/A')} / {pix.get('WindowWidth', 'N/A')}",
            f"Display cal_min/max : {nh.get('cal_min', 'N/A')} / {nh.get('cal_max', 'N/A')}",
            f"Modality / Descrip  : {acq.get('Modality', 'N/A')} | {nh.get('descrip', '')}",
        ]
        self.pixel_summary_var.set("\n".join(pix_lines))

        self.edit_dx.set(f"{dx:.6g}" if dx is not None else "1.0")
        self.edit_dy.set(f"{dy:.6g}" if dy is not None else "1.0")
        self.edit_st.set(f"{st:.6g}" if st is not None else (f"{dz_nifti:.6g}" if dz_nifti is not None else "1.0"))
        self.edit_sg.set(f"{sg:.6g}" if sg is not None else "0.0")
        self.edit_modality.set(str(acq.get("Modality", "")))
        self.edit_rescale_type.set(str(pix.get("RescaleType", "") or ""))

        full_dump = {
            "NIfTI_Standard_348B_Header": nh,
            "Embedded_NIfTI_Extension_Metadata": report.get("embedded_metadata"),
            "Companion_JSON_Sidecar_Metadata": report.get("sidecar_metadata"),
        }
        self.raw_box.delete("1.0", "end")
        self.raw_box.insert("1.0", json.dumps(full_dump, indent=2, ensure_ascii=False))

    def import_reference(self):
        f = filedialog.askopenfilename(
            title="Import Header Metadata from DICOM / JSON / CSV / NIfTI",
            filetypes=[
                ("Supported Sources", "*.dcm *.ima *.dicom *.json *.csv *.nii *.nii.gz"),
                ("All Files", "*.*"),
            ],
        )
        if not f:
            return
        try:
            ref = load_reference_metadata(f)
            if not ref:
                messagebox.showwarning("No Metadata", "Could not extract metadata from selected file.")
                return
            self._loaded_metadata = ref
            geom = ref.get("Geometry", {})
            acq = ref.get("Acquisition", {})
            pix = ref.get("PixelInformation", {})
            ps = geom.get("PixelSizeMM")
            if ps and len(ps) >= 2:
                self.edit_dx.set(f"{float(ps[0]):.6g}")
                self.edit_dy.set(f"{float(ps[1]):.6g}")
            if geom.get("SliceThickness") is not None:
                self.edit_st.set(f"{float(geom['SliceThickness']):.6g}")
            if geom.get("SliceGap") is not None:
                self.edit_sg.set(f"{float(geom['SliceGap']):.6g}")
            if acq.get("Modality"):
                self.edit_modality.set(str(acq["Modality"]))
            if pix.get("RescaleType"):
                self.edit_rescale_type.set(str(pix["RescaleType"]))
            self.status_var.set(f"Imported metadata from {os.path.basename(f)} — click 'Embed & Save' to apply.")
        except Exception as e:
            messagebox.showerror("Import Error", str(e))

    def _build_edited_metadata(self):
        dx = float(self.edit_dx.get())
        dy = float(self.edit_dy.get())
        st = float(self.edit_st.get())
        sg = float(self.edit_sg.get())
        if dx <= 0 or dy <= 0 or st <= 0 or (st + sg) <= 0:
            raise ValueError("dx, dy, Slice Thickness, and (Slice Thickness + Slice Gap) must be positive.")
        dz = st + sg

        meta = dict(self._loaded_metadata or {})
        meta.setdefault("SchemaVersion", METADATA_SCHEMA_VERSION)
        meta.setdefault("SourceFormat", "NIFTI")
        geom = dict(meta.get("Geometry", {}))
        geom["PixelSizeMM"] = [round(dx, 6), round(dy, 6)]
        geom["PixelSpacing"] = [round(dy, 6), round(dx, 6)]
        geom["VoxelSizeMM"] = [round(dx, 6), round(dy, 6), round(dz, 6)]
        geom["SliceThickness"] = round(st, 6)
        geom["SliceGap"] = round(sg, 6)
        geom["SpacingBetweenSlices"] = round(dz, 6)
        geom["SliceGapMethod"] = "HeaderInspectorEdit"
        geom["SpatialUnits"] = "mm"
        meta["Geometry"] = geom

        pix = dict(meta.get("PixelInformation", {}))
        rt = self.edit_rescale_type.get().strip()
        if rt:
            pix["RescaleType"] = rt
        meta["PixelInformation"] = pix

        acq = dict(meta.get("Acquisition", {}))
        mod = self.edit_modality.get().strip()
        if mod:
            acq["Modality"] = mod
        meta["Acquisition"] = acq
        return meta, dx, dy, dz

    def save_repaired_nifti(self):
        if not self._current_filepath or not os.path.isfile(self._current_filepath):
            messagebox.showwarning(
                "Select File on Disk", "Please load a NIfTI file from disk first to save updated headers."
            )
            return
        try:
            meta, dx, dy, dz = self._build_edited_metadata()
        except Exception as e:
            messagebox.showerror("Invalid Values", str(e))
            return

        default_name = os.path.basename(self._current_filepath)
        out_path = filedialog.asksaveasfilename(
            title="Save NIfTI with Embedded Header Metadata",
            initialdir=os.path.dirname(self._current_filepath),
            initialfile=default_name,
            defaultextension=".nii.gz",
            filetypes=[("Compressed NIfTI", "*.nii.gz"), ("Uncompressed NIfTI", "*.nii")],
        )
        if not out_path:
            return

        try:
            nii = nib.load(self._current_filepath)
            aff = nii.affine.copy() if nii.affine is not None else np.eye(4)
            new_zooms = [dx, dy, dz]
            for col in range(3):
                vec = aff[:3, col]
                norm = np.linalg.norm(vec)
                if norm > 1e-8:
                    aff[:3, col] = (vec / norm) * new_zooms[col]
                else:
                    aff[col, col] = new_zooms[col]

            raw_dtype = nii.get_data_dtype()
            slope = getattr(nii.dataobj, "slope", None)
            inter = getattr(nii.dataobj, "inter", None)
            if slope is None and inter is None:
                slope, inter = nii.header.get_slope_inter()
            has_scaling = (
                (slope is not None and not np.isnan(slope) and abs(float(slope) - 1.0) > 1e-9)
                or (inter is not None and not np.isnan(inter) and abs(float(inter)) > 1e-9)
            )
            data_for_save = (
                nii.get_fdata(dtype=np.float64) if has_scaling else np.asanyarray(nii.dataobj.get_unscaled())
            )

            hdr = nii.header.copy()
            hdr.set_zooms(tuple(new_zooms[: len(hdr.get_zooms())]))
            hdr.set_sform(aff, code=1)
            hdr.set_qform(aff, code=1)
            hdr.set_xyzt_units("mm")
            hdr.set_data_dtype(raw_dtype)
            hdr.set_slope_inter(None, None)

            with tempfile.TemporaryDirectory() as td:
                tmp_nii = os.path.join(td, "updated.nii.gz")
                tmp_img = nib.Nifti1Image(data_for_save, aff, hdr)
                tmp_img.set_data_dtype(raw_dtype)
                nib.save(tmp_img, tmp_nii)

                attach_metadata_to_existing_nifti(
                    tmp_nii,
                    meta,
                    output_path=out_path,
                    embed_extension=True,
                    save_sidecar=bool(self.save_sidecar_var.get()),
                )

            self.filepath_var.set(out_path)
            self._load_file(out_path)
            messagebox.showinfo(
                "Saved",
                f"Updated NIfTI saved with embedded Header Extension:\n{out_path}"
                + (
                    f"\nCompanion JSON: {os.path.basename(get_sidecar_path(out_path))}"
                    if self.save_sidecar_var.get()
                    else ""
                ),
            )
        except Exception as e:
            messagebox.showerror("Save Failed", f"Failed to save updated NIfTI:\n{e}")

    def export_sidecar_only(self):
        if not self._current_filepath or not os.path.isfile(self._current_filepath):
            messagebox.showwarning("No File", "Please load a NIfTI file from disk first.")
            return
        try:
            meta, _, _, _ = self._build_edited_metadata()
            sidecar = write_sidecar_json(self._current_filepath, meta)
            self._load_file(self._current_filepath)
            messagebox.showinfo("Exported", f"Companion JSON sidecar written to:\n{sidecar}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))
