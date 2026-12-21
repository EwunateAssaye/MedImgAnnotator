# imprep/modules/app_05_channel_splitter.py
from medimg_annotator.imports import ctk, messagebox, nib, np, os, threading

from medimg_annotator.imprep.base import BaseNiftiTool, get_out_name, natural_sort_key, ui_call
from medimg_annotator.imprep.config import COLORS, FONTS
from medimg_annotator.imprep.nifti_metadata import save_nifti_with_metadata

class ChannelSplitterFrame(BaseNiftiTool):
    def __init__(self, parent, title, controller):
        super().__init__(
            parent,
            title,
            controller,
            description="Decomposes 4D / multi-channel NIfTI volumes into individual 3D volumes (one file per channel)."
        )

    def add_custom_widgets(self, parent):
        info_card = ctk.CTkFrame(parent, fg_color="transparent")
        info_card.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(
            info_card,
            text="• Splits multi-sequence / 4D time-series into 3D files.\n• Output files named: <filename>_c0.nii.gz, etc.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            justify="left"
        ).pack(anchor="w")

    def run_logic(self):
        out_folder = self.path_out.get().strip()
        mode = self.mode.get()
        in_path = self.path_in.get().strip()
        threading.Thread(target=self._split, args=(out_folder, mode, in_path), daemon=True).start()

    def _split(self, out_folder=None, mode=None, in_path=None):
        if out_folder is None:
            out_folder = self.path_out.get().strip()
        if mode is None:
            mode = self.mode.get()
        if in_path is None:
            in_path = self.path_in.get().strip()

        if not out_folder:
            ui_call(self, lambda: messagebox.showerror("Missing Output", "Please specify an output folder."))
            return

        os.makedirs(out_folder, exist_ok=True)
        ui_call(self, lambda: self.btn_run.configure(state="disabled", text="SPLITTING..."))

        try:
            if mode == "single":
                if not in_path or not os.path.isfile(in_path):
                    ui_call(self, lambda: messagebox.showerror("Missing Input", "Please select a valid 4D NIfTI file."))
                    return
                files = [in_path]
            else:
                if not in_path or not os.path.isdir(in_path):
                    ui_call(self, lambda: messagebox.showerror("Missing Input", "Please select a valid input directory."))
                    return
                files = [
                    os.path.join(in_path, f)
                    for f in sorted(
                        (fn for fn in os.listdir(in_path) if fn.lower().endswith((".nii", ".nii.gz"))),
                        key=natural_sort_key,
                    )
                ]

            total_split = 0
            for f in files:
                img = nib.load(f)
                # Preserve original voxel dtype (lossless 4D channel split without float32 bloat)
                d = np.asanyarray(img.dataobj)
                if d.ndim == 4:
                    base_name = get_out_name(os.path.basename(f))[:-7]
                    for c in range(d.shape[3]):
                        out_path = os.path.join(out_folder, f"{base_name}_c{c}.nii.gz")
                        ch_data = np.ascontiguousarray(d[..., c])
                        save_nifti_with_metadata(
                            ch_data,
                            img.affine,
                            img.header,
                            out_path,
                            source_path=f,
                            tool_name="5. Channel Splitter",
                            history_details={"ChannelIndex": c},
                            target_dtype=img.get_data_dtype(),
                        )
                        total_split += 1
                else:
                    out_path = os.path.join(out_folder, get_out_name(os.path.basename(f)))
                    save_nifti_with_metadata(
                        d,
                        img.affine,
                        img.header,
                        out_path,
                        source_path=f,
                        tool_name="5. Channel Splitter",
                        target_dtype=img.get_data_dtype(),
                    )
                    total_split += 1

            ui_call(
                self,
                lambda n=total_split, out=out_folder: messagebox.showinfo(
                    "Done", f"Channel splitting completed.\nCreated {n} 3D volumes in:\n{out}"
                ),
            )
        except Exception as e:
            err_msg = str(e)
            ui_call(self, lambda m=err_msg: messagebox.showerror("Error", m))
        finally:
            ui_call(self, lambda: self.btn_run.configure(state="normal", text="PROCESS & SAVE TO DISK"))
