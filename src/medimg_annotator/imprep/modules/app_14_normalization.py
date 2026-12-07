# imprep/modules/app_14_normalization.py
from medimg_annotator.imports import ctk, np, tk
from medimg_annotator.imprep.base import BaseNiftiTool
from medimg_annotator.imprep.config import FONTS

class NormalizationFrame(BaseNiftiTool):
    def __init__(self, parent, title, controller):
        super().__init__(
            parent,
            title,
            controller,
            description="Statistical normalization for deep learning inputs: Min-Max [0,1], standard Z-score, or outlier-robust Median/IQR."
        )

    def add_custom_widgets(self, parent):
        info_card = ctk.CTkFrame(parent, fg_color="transparent")
        info_card.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(info_card, text="Normalization Algorithm:", font=FONTS["sub_header"]).pack(anchor="w", pady=(0, 4))
        self.norm_type = tk.StringVar(value="minmax")

        ctk.CTkRadioButton(info_card, text="Min-Max Scaling [0.0, 1.0]", variable=self.norm_type, value="minmax", font=FONTS["body"], command=self.apply_realtime_change).pack(anchor="w", pady=3)
        ctk.CTkRadioButton(info_card, text="Z-Score Standardization (Mean=0, Std=1)", variable=self.norm_type, value="zscore", font=FONTS["body"], command=self.apply_realtime_change).pack(anchor="w", pady=3)
        ctk.CTkRadioButton(info_card, text="Robust Median / IQR (Resistant to artifacts)", variable=self.norm_type, value="median", font=FONTS["body"], command=self.apply_realtime_change).pack(anchor="w", pady=3)

    def _compute_mode_stats(self, data, mode):
        """Compute only the statistics needed for the active mode; safely cache preview volume stats only."""
        is_preview_vol = self.vol_in is not None and data is self.vol_in
        if is_preview_vol:
            if getattr(self, "_stats_vol_ref", None) is not self.vol_in:
                self._stats_vol_ref = self.vol_in
                self._cached_mode_stats = {}
            cached = self._cached_mode_stats.get(mode)
            if cached is not None:
                return cached

        d = np.asarray(data, dtype=np.float32)
        if mode == "minmax":
            stats = (float(d.min()), float(d.max()))
        elif mode == "zscore":
            stats = (float(d.mean()), float(d.std()))
        elif mode == "median":
            sample = d.flat[::10] if d.size > 500000 else d
            q25, med, q75 = np.percentile(sample, [25, 50, 75])
            stats = (float(med), float(q75 - q25))
        else:
            stats = ()

        if is_preview_vol:
            self._cached_mode_stats[mode] = stats
        return stats

    def _apply_norm(self, arr, stats_source):
        d = np.array(arr, dtype=np.float32, copy=True)
        mode = self.norm_type.get()
        if mode == "minmax":
            mn, mx = self._compute_mode_stats(stats_source, "minmax")
            if mx != mn:
                d -= np.float32(mn)
                d *= np.float32(1.0 / (mx - mn))
            return d
        if mode == "zscore":
            mean, std = self._compute_mode_stats(stats_source, "zscore")
            if std != 0.0:
                d -= np.float32(mean)
                d *= np.float32(1.0 / std)
            return d
        if mode == "median":
            med, iqr = self._compute_mode_stats(stats_source, "median")
            if iqr != 0.0:
                d -= np.float32(med)
                d *= np.float32(1.0 / iqr)
            return d
        return d

    def process_slice(self, slice_data):
        if self.vol_in is None:
            return slice_data
        return self._apply_norm(slice_data, self.vol_in)

    def process_volume(self, data, affine):
        return self._apply_norm(data, data), affine
