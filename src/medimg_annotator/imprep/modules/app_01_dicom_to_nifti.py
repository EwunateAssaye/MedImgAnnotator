# imprep/modules/app_01_dicom_to_nifti.py
from medimg_annotator import imports as _imp
from medimg_annotator.imports import (
    csv,
    ctk,
    filedialog,
    messagebox,
    nib,
    np,
    os,
    re,
    shutil,
    tempfile,
    threading,
    tk,
)

from medimg_annotator.imprep.base import ui_call
from medimg_annotator.imprep.config import COLORS, FONTS
from medimg_annotator.imprep.nifti_metadata import (
    apply_standard_header_fields,
    attach_metadata_to_existing_nifti,
    embed_metadata_in_header,
    extract_dicom_series_metadata,
    write_sidecar_json,
)


class DicomConverterFrame(ctk.CTkFrame):
    def __init__(self, parent, title, controller):
        super().__init__(parent, fg_color=COLORS["bg_dark"])
        self.controller = controller

        self.input_path_var = tk.StringVar()
        self.output_path_var = tk.StringVar()
        self.csv_path_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.is_running = False
        self.metadata_map = {}

        # Header preservation options
        self.embed_nifti_ext_var = tk.BooleanVar(value=True)
        self.save_json_sidecar_var = tk.BooleanVar(value=True)
        self.reorient_var = tk.BooleanVar(value=True)
        self.include_patient_meta_var = tk.BooleanVar(value=False)

        container = ctk.CTkScrollableFrame(self, fg_color=COLORS["bg_panel"], corner_radius=8)
        container.pack(fill="both", expand=True, padx=15, pady=15)

        # Header
        ctk.CTkLabel(
            container,
            text=title,
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        ).pack(fill="x", pady=(5, 2))

        ctk.CTkLabel(
            container,
            text=(
                "Advanced DICOM to NIfTI Converter: Handles In/Out Phase Echo-Time splitting, "
                "single-slice fallback, metadata CSV renaming, and full header preservation "
                "(Slice Thickness, Slice Gap, Pixel Spacing, Pixel Info)."
            ),
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            anchor="w",
            wraplength=700,
            justify="left"
        ).pack(fill="x", pady=(0, 15))

        # I/O Card
        io_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        io_card.pack(fill="x", pady=8, padx=2)

        ctk.CTkLabel(io_card, text="Directory & Metadata Configuration", font=FONTS["sub_header"], text_color=COLORS["text_secondary"]).pack(anchor="w", padx=12, pady=(10, 6))

        self._make_row(io_card, "DICOM Folder:", self.input_path_var, self.browse_input)
        self._make_row(io_card, "Output Folder:", self.output_path_var, self.browse_output)
        self._make_row(io_card, "Metadata CSV (Opt):", self.csv_path_var, self.browse_csv)

        # Header Preservation Card
        meta_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        meta_card.pack(fill="x", pady=8, padx=2)

        ctk.CTkLabel(
            meta_card,
            text="Header & Metadata Preservation (Slice Thickness, Slice Gap, Pixel Info)",
            font=FONTS["sub_header"],
            text_color=COLORS["text_secondary"]
        ).pack(anchor="w", padx=12, pady=(10, 6))

        ctk.CTkCheckBox(
            meta_card,
            text="Embed full DICOM metadata inside NIfTI file (NIfTI-1 Header Extension, ecode=6)",
            variable=self.embed_nifti_ext_var,
            font=FONTS["body"]
        ).pack(anchor="w", padx=14, pady=3)

        ctk.CTkCheckBox(
            meta_card,
            text="Export companion BIDS-style .json sidecar alongside each .nii.gz",
            variable=self.save_json_sidecar_var,
            font=FONTS["body"]
        ).pack(anchor="w", padx=14, pady=3)

        ctk.CTkCheckBox(
            meta_card,
            text="Reorient output volumes to canonical RAS orientation",
            variable=self.reorient_var,
            font=FONTS["body"]
        ).pack(anchor="w", padx=14, pady=3)

        ctk.CTkCheckBox(
            meta_card,
            text="Include PatientID & StudyDate in preserved metadata (unchecked = de-identified)",
            variable=self.include_patient_meta_var,
            font=FONTS["small"],
            text_color=COLORS["text_muted"]
        ).pack(anchor="w", padx=14, pady=(3, 10))

        # Status Card
        status_card = ctk.CTkFrame(container, fg_color=COLORS["bg_card"], corner_radius=6)
        status_card.pack(fill="x", pady=8, padx=2)

        ctk.CTkLabel(status_card, text="Conversion Progress", font=FONTS["sub_header"], text_color=COLORS["text_secondary"]).pack(anchor="w", padx=12, pady=(10, 4))

        self.pbar = ctk.CTkProgressBar(status_card, variable=self.progress_var, progress_color=COLORS["accent"])
        self.pbar.pack(fill="x", padx=12, pady=6)
        self.pbar.set(0)

        self.lbl_status = ctk.CTkLabel(
            status_card,
            textvariable=self.status_var,
            font=FONTS["body"],
            text_color=COLORS["accent"],
            anchor="w",
            justify="left",
            wraplength=650
        )
        self.lbl_status.pack(fill="x", padx=12, pady=(2, 10))

        # Action Buttons
        btn_frame = ctk.CTkFrame(container, fg_color="transparent")
        btn_frame.pack(fill="x", pady=15, padx=2)

        self.btn_run = ctk.CTkButton(
            btn_frame,
            text="START CONVERSION",
            font=FONTS["button"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            height=40,
            command=self.start_thread
        )
        self.btn_run.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_reset = ctk.CTkButton(
            btn_frame,
            text="Reset",
            font=FONTS["button"],
            fg_color=COLORS["warning"],
            hover_color="#d35400",
            width=100,
            height=40,
            command=self.reset_form
        )
        self.btn_reset.pack(side="right")

    def _make_row(self, parent, label, var, cmd):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row, text=label, width=130, anchor="w", font=FONTS["body"]).pack(side="left")
        ctk.CTkEntry(row, textvariable=var, font=FONTS["small"], height=30).pack(side="left", fill="x", expand=True, padx=6)
        ctk.CTkButton(row, text="Browse", width=70, height=30, fg_color=COLORS["bg_panel"], hover_color=COLORS["accent"], command=cmd).pack(side="right")

    def browse_input(self):
        f = filedialog.askdirectory(title="Select Root DICOM Directory")
        if f:
            self.input_path_var.set(f)

    def browse_output(self):
        f = filedialog.askdirectory(title="Select Output NIfTI Directory")
        if f:
            self.output_path_var.set(f)

    def browse_csv(self):
        f = filedialog.askopenfilename(title="Select Metadata CSV", filetypes=[("CSV Files", "*.csv")])
        if f:
            self.csv_path_var.set(f)

    def reset_form(self):
        if self.is_running:
            return
        self.input_path_var.set("")
        self.output_path_var.set("")
        self.csv_path_var.set("")
        self.embed_nifti_ext_var.set(True)
        self.save_json_sidecar_var.set(True)
        self.reorient_var.set(True)
        self.include_patient_meta_var.set(False)
        self.status_var.set("Ready")
        self.progress_var.set(0)
        self.pbar.set(0)

    def sanitize_filename(self, name):
        cleaned = str(name).strip().replace(" ", "_")
        cleaned = re.sub(r'[<>:"/\\|?*]+', "-", cleaned)
        return cleaned.strip(".-_") or "volume"

    def is_dicom_file(self, filepath):
        if os.path.basename(filepath).upper() == "DICOMDIR":
            return False
        if not os.path.isfile(filepath):
            return False
        try:
            with open(filepath, "rb") as f:
                f.seek(128)
                if f.read(4) == b"DICM":
                    return True
        except Exception:
            pass
        try:
            _imp.pydicom.dcmread(filepath, stop_before_pixels=True, specific_tags=["SeriesInstanceUID"])
            return True
        except Exception:
            return False

    def _read_dicom_index_tags(self, filepath):
        """Read only SeriesInstanceUID and EchoTime in a single fast header pass."""
        if os.path.basename(filepath).upper() == "DICOMDIR":
            return None
        try:
            ds = _imp.pydicom.dcmread(
                filepath,
                stop_before_pixels=True,
                specific_tags=["SeriesInstanceUID", "EchoTime"],
            )
            uid = ds.get("SeriesInstanceUID")
            if not uid:
                return None
            te = ds.get("EchoTime", 0)
            try:
                te_key = round(float(te), 1)
            except Exception:
                te_key = 0
            return str(uid), te_key
        except Exception:
            return None

    def load_csv_data(self, csv_path):
        data_map = {}
        try:
            with open(csv_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                key_col = "SeriesInstanceUID" if "SeriesInstanceUID" in headers else "PatientID"
                if key_col not in headers:
                    return {}
                for row in reader:
                    val = (row.get(key_col) or "").strip()
                    if val:
                        data_map[val] = row
            return data_map
        except Exception:
            return {}

    def _fallback_convert_dicom_series(
        self, file_list, metadata, out_path, reorient=True, embed_ext=True, save_sidecar=True
    ):
        """
        Fallback converter using pydicom directly for single-slice DICOMs or
        non-standard series skipped by dicom2nifti (e.g., TOO_FEW_SLICES).
        """
        slices = []
        pydicom = _imp.pydicom
        for fpath in file_list:
            ds = pydicom.dcmread(fpath, force=True)
            if not hasattr(ds, "PixelData"):
                continue
            slices.append(ds)
        if not slices:
            return False

        geom = metadata.get("Geometry", {})
        pix = metadata.get("PixelInformation", {})

        iop = geom.get("ImageOrientationPatient")
        if len(slices) > 1 and iop and len(iop) >= 6:
            r_cos = np.array(iop[:3], dtype=np.float64)
            c_cos = np.array(iop[3:6], dtype=np.float64)
            n_vec = np.cross(r_cos, c_cos)

            def _sort_key(d):
                ipp = getattr(d, "ImagePositionPatient", None)
                if ipp is not None and len(ipp) >= 3:
                    return float(np.dot(np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])]), n_vec))
                return float(getattr(d, "InstanceNumber", 0))

            slices.sort(key=_sort_key)
        elif len(slices) > 1:
            slices.sort(key=lambda d: float(getattr(d, "InstanceNumber", 0)))

        arrays = []
        for ds in slices:
            arr = ds.pixel_array
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                arr = np.round(0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(arr.dtype)
            arrays.append(arr)

        if len(arrays) == 1 and arrays[0].ndim == 3:
            vol = np.transpose(arrays[0], (2, 1, 0))
        else:
            vol = np.transpose(np.stack(arrays, axis=-1), (1, 0, 2))

        slope = float(pix.get("RescaleSlope") if pix.get("RescaleSlope") is not None else 1.0)
        inter = float(pix.get("RescaleIntercept") if pix.get("RescaleIntercept") is not None else 0.0)
        orig_dtype = vol.dtype
        if abs(slope - 1.0) > 1e-9 or abs(inter) > 1e-9:
            vol_out = vol.astype(np.float32) * slope + inter
            if abs(slope - round(slope)) < 1e-6 and abs(inter - round(inter)) < 1e-6:
                if vol_out.min() >= -32768 and vol_out.max() <= 32767:
                    vol_out = np.round(vol_out).astype(np.int16)
        else:
            vol_out = vol

        ps = geom.get("PixelSpacing")
        dy = float(ps[0]) if (ps and len(ps) >= 2) else 1.0
        dx = float(ps[1]) if (ps and len(ps) >= 2) else 1.0
        dz = float(geom.get("SpacingBetweenSlices") or geom.get("SliceThickness") or 1.0)

        affine = np.eye(4, dtype=np.float64)
        if iop and len(iop) >= 6:
            lps_to_ras = np.diag([-1.0, -1.0, 1.0])
            row_dir = np.array(iop[:3], dtype=np.float64)
            col_dir = np.array(iop[3:6], dtype=np.float64)
            slc_dir = np.cross(row_dir, col_dir)
            if np.linalg.norm(slc_dir) > 1e-8:
                slc_dir = slc_dir / np.linalg.norm(slc_dir)
            else:
                slc_dir = np.array([0.0, 0.0, 1.0])
            affine[:3, 0] = lps_to_ras @ (row_dir * dx)
            affine[:3, 1] = lps_to_ras @ (col_dir * dy)
            affine[:3, 2] = lps_to_ras @ (slc_dir * dz)
            ipp0 = geom.get("ImagePositionPatientFirst")
            if ipp0 and len(ipp0) >= 3:
                affine[:3, 3] = lps_to_ras @ np.array(ipp0[:3], dtype=np.float64)
        else:
            affine = np.diag([dx, dy, dz, 1.0])

        hdr = nib.Nifti1Header()
        hdr.set_data_dtype(vol_out.dtype)
        hdr.set_xyzt_units("mm")
        img = nib.Nifti1Image(vol_out, affine, hdr)
        img.header.set_sform(affine, code=1)
        img.header.set_qform(affine, code=1)

        if reorient:
            try:
                img = nib.as_closest_canonical(img)
            except Exception:
                pass

        meta = dict(metadata)
        meta.setdefault("Geometry", {})["VoxelSizeMM"] = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
        meta["Geometry"]["NiftiVoxelSizeMM"] = meta["Geometry"]["VoxelSizeMM"]
        meta["Geometry"]["NiftiShape"] = [int(s) for s in img.shape]
        meta["Geometry"]["ReorientedToCanonical"] = bool(reorient)
        try:
            meta["Geometry"]["NiftiOrientation"] = "".join(nib.aff2axcodes(img.affine))
        except Exception:
            pass
        meta.setdefault("PixelInformation", {})["SavedDtype"] = str(img.get_data_dtype())
        meta["PixelInformation"]["OriginalDtype"] = meta["PixelInformation"].get("OriginalDtype") or str(orig_dtype)
        meta["PixelInformation"]["MinPixelValue"] = round(float(np.nanmin(vol_out)), 6)
        meta["PixelInformation"]["MaxPixelValue"] = round(float(np.nanmax(vol_out)), 6)
        meta.setdefault("SourceHeaderTags", {})["ConverterBackend"] = "pydicom_fallback"

        apply_standard_header_fields(img.header, meta, set_window=True)
        if embed_ext:
            embed_metadata_in_header(img.header, meta)

        nib.save(img, out_path)
        if save_sidecar:
            write_sidecar_json(out_path, meta)
        return True

    def start_thread(self):
        input_dir = self.input_path_var.get().strip()
        output_dir = self.output_path_var.get().strip()
        csv_path = self.csv_path_var.get().strip()

        if not input_dir or not output_dir:
            messagebox.showerror("Missing Paths", "Please select both input and output folders.")
            return

        opts = {
            "embed_ext": bool(self.embed_nifti_ext_var.get()),
            "save_sidecar": bool(self.save_json_sidecar_var.get()),
            "reorient": bool(self.reorient_var.get()),
            "include_patient": bool(self.include_patient_meta_var.get()),
        }
        self.btn_run.configure(state="disabled", text="CONVERTING...")
        self.is_running = True
        threading.Thread(
            target=self.run_echo_split_conversion,
            args=(input_dir, output_dir, csv_path, opts),
            daemon=True,
        ).start()

    def run_echo_split_conversion(self, root_dir, output_dir, csv_path, opts=None):
        opts = opts or {
            "embed_ext": True,
            "save_sidecar": True,
            "reorient": True,
            "include_patient": False,
        }
        try:
            os.makedirs(output_dir, exist_ok=True)

            if csv_path and os.path.isfile(csv_path):
                ui_call(self, lambda: self.status_var.set("Loading CSV Data..."))
                self.metadata_map = self.load_csv_data(csv_path)
            else:
                self.metadata_map = {}

            ui_call(self, lambda: self.status_var.set("Deep Scan: indexing files by UID and Echo Time..."))
            series_registry = {}

            file_count = 0
            for current_root, _, files in os.walk(root_dir):
                for f in files:
                    full_path = os.path.join(current_root, f)
                    if file_count % 100 == 0:
                        fc = file_count
                        ui_call(self, lambda c=fc: self.status_var.set(f"Scanning file #{c}..."))
                    file_count += 1

                    tags = self._read_dicom_index_tags(full_path)
                    if tags is not None:
                        series_registry.setdefault(tags, []).append(full_path)

            total_groups = len(series_registry)
            if total_groups == 0:
                ui_call(self, lambda: self.status_var.set("No DICOM series found."))
                return

            converted_files = 0

            # Convert Series
            for i, (key, file_list) in enumerate(series_registry.items()):
                uid, echo_time = key
                try:
                    first_ds = _imp.pydicom.dcmread(
                        file_list[0],
                        stop_before_pixels=True,
                        specific_tags=["PatientID", "SeriesDescription", "ProtocolName"],
                    )
                    patient_id = str(first_ds.get("PatientID", "UnknownID"))
                    series_desc = str(first_ds.get("SeriesDescription", first_ds.get("ProtocolName", "UnknownSeq")))

                    final_base = ""
                    if uid in self.metadata_map:
                        final_base = self.metadata_map[uid].get("TargetName", "")
                    if not final_base and patient_id in self.metadata_map:
                        final_base = f"{self.metadata_map[patient_id].get('TargetName', '')}_{series_desc}"

                    if not final_base:
                        clean_pid = self.sanitize_filename(patient_id)
                        clean_seq = self.sanitize_filename(series_desc)
                        final_base = f"{clean_pid}_{clean_seq}"

                    if echo_time > 0:
                        final_base = f"{final_base}_TE{int(echo_time)}"

                    final_base = self.sanitize_filename(final_base)

                    progress = (i + 1) / total_groups
                    msg = f"Converting ({i + 1}/{total_groups}): {final_base}"
                    ui_call(self, lambda m=msg, p=progress: (self.status_var.set(m), self.progress_var.set(p), self.pbar.set(p)))

                    # Extract full DICOM series metadata BEFORE conversion
                    dicom_meta = extract_dicom_series_metadata(
                        file_list,
                        include_patient_info=opts["include_patient"],
                    )

                    with tempfile.TemporaryDirectory() as temp_dir:
                        for idx_f, src_file in enumerate(file_list):
                            base_name = os.path.basename(src_file)
                            dst_path = os.path.join(temp_dir, base_name)
                            if os.path.exists(dst_path):
                                dst_path = os.path.join(temp_dir, f"dup_{idx_f}_{base_name}")
                            try:
                                os.link(src_file, dst_path)
                            except Exception:
                                shutil.copy2(src_file, dst_path)

                        try:
                            _imp.dicom2nifti.convert_directory(
                                temp_dir,
                                temp_dir,
                                compression=True,
                                reorient=opts["reorient"],
                            )
                        except Exception as d2n_err:
                            print(f"dicom2nifti notice on {uid}: {d2n_err}")

                        generated = sorted(f for f in os.listdir(temp_dir) if f.endswith(".nii.gz"))

                        if generated:
                            for nifti in generated:
                                src = os.path.join(temp_dir, nifti)
                                target_name = f"{final_base}.nii.gz" if len(generated) == 1 else f"{final_base}_{nifti}"

                                dest = os.path.join(output_dir, target_name)
                                c = 1
                                orig = dest
                                while os.path.exists(dest):
                                    dest = orig.replace(".nii.gz", f"_{c}.nii.gz")
                                    c += 1

                                attach_metadata_to_existing_nifti(
                                    src,
                                    dicom_meta,
                                    output_path=dest,
                                    embed_extension=opts["embed_ext"],
                                    save_sidecar=opts["save_sidecar"],
                                    reoriented=opts["reorient"],
                                )
                                converted_files += 1
                        else:
                            dest = os.path.join(output_dir, f"{final_base}.nii.gz")
                            c = 1
                            orig = dest
                            while os.path.exists(dest):
                                dest = orig.replace(".nii.gz", f"_{c}.nii.gz")
                                c += 1
                            ok = self._fallback_convert_dicom_series(
                                file_list,
                                dicom_meta,
                                dest,
                                reorient=opts["reorient"],
                                embed_ext=opts["embed_ext"],
                                save_sidecar=opts["save_sidecar"],
                            )
                            if ok:
                                converted_files += 1

                except Exception as e:
                    print(f"Error on {uid}: {e}")

            summary_parts = [f"Converted {converted_files} NIfTI volume(s) from {total_groups} series group(s)."]
            if opts["embed_ext"]:
                summary_parts.append("• Full DICOM metadata embedded inside each .nii.gz header extension.")
            if opts["save_sidecar"]:
                summary_parts.append("• Companion BIDS-style .json sidecar exported for each volume.")
            msg_done = "\n".join(summary_parts)

            ui_call(self, lambda: self.status_var.set("All conversions complete with header metadata preserved!"))
            ui_call(self, lambda m=msg_done: messagebox.showinfo("Success", m))
        except Exception as e:
            err_msg = str(e)
            ui_call(self, lambda m=err_msg: self.status_var.set(f"Error: {m}"))
            ui_call(self, lambda m=err_msg: messagebox.showerror("Error", m))
        finally:
            ui_call(self, self.finish_process)

    def finish_process(self):
        self.is_running = False
        self.btn_run.configure(state="normal", text="START CONVERSION")
