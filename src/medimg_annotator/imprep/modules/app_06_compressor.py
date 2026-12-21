# imprep/modules/app_06_compressor.py
from medimg_annotator.imports import ctk, nib, np, os
from medimg_annotator.imprep.base import BaseNiftiTool
from medimg_annotator.imprep.config import COLORS, FONTS
from medimg_annotator.imprep.nifti_metadata import copy_or_move_sidecar

class CompressorFrame(BaseNiftiTool):
    def __init__(self, parent, title, controller):
        super().__init__(
            parent,
            title,
            controller,
            description="Losslessly compresses uncompressed NIfTI (.nii) files into gzip-compressed (.nii.gz) format."
        )

    def add_custom_widgets(self, parent):
        info_card = ctk.CTkFrame(parent, fg_color="transparent")
        info_card.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(
            info_card,
            text="• Enforces standardized .nii.gz format.\n• Reduces storage requirements without data loss.\n• Preserves exact headers, orientation, and voxel data.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            justify="left"
        ).pack(anchor="w")

    def process_volume(self, data, affine):
        return data, affine

    def _process_batch_file(self, in_path, out_path):
        """Truly lossless pass-through compression preserving exact raw voxel dtype, slope/intercept, and header."""
        nii = nib.load(in_path)
        raw_dtype = nii.get_data_dtype()
        raw_data = np.asanyarray(nii.dataobj)
        hdr = nii.header.copy() if (nii.header is not None and hasattr(nii.header, "copy")) else None
        if hdr is not None:
            hdr.set_data_dtype(raw_dtype)
            try:
                hdr.set_slope_inter(None, None)
            except Exception:
                pass
        out_img = nib.Nifti1Image(raw_data, nii.affine, hdr)
        out_img.set_data_dtype(raw_dtype)
        nib.save(out_img, out_path)
        copy_or_move_sidecar(in_path, out_path, move=False)

    def _save_nifti(self, data, affine, header, save_path):
        """When compressing a single file loaded from disk, preserve raw voxel dtype & header losslessly."""
        in_p = self.path_in.get().strip()
        if self.mode.get() == "single" and in_p and os.path.isfile(in_p) and os.path.basename(in_p) == self.current_fname:
            self._process_batch_file(in_p, save_path)
            return
        super()._save_nifti(data, affine, header, save_path)
