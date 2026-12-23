# imprep/modules/app_13_edge_enhancer.py
from medimg_annotator import imports as _imp
from medimg_annotator.imports import ctk, np
from medimg_annotator.imprep.base import BaseNiftiTool
from medimg_annotator.imprep.config import FONTS

class EdgeEnhancerFrame(BaseNiftiTool):
    def __init__(self, parent, title, controller):
        super().__init__(
            parent,
            title,
            controller,
            description="High-frequency feature & structural boundary enhancement via multi-scale Canny edge filtration."
        )

    def add_custom_widgets(self, parent):
        info_card = ctk.CTkFrame(parent, fg_color="transparent")
        info_card.pack(fill="x", padx=8, pady=4)

        # Alpha (Blend Weight)
        self.lbl_a = ctk.CTkLabel(info_card, text="Edge Blend Weight (Alpha): 1.0", font=FONTS["small"])
        self.lbl_a.pack(anchor="w", pady=(2, 0))
        self.slider_a = ctk.CTkSlider(info_card, from_=0.0, to=5.0, command=self._on_a)
        self.slider_a.set(1.0)
        self.slider_a.pack(fill="x", pady=(0, 6))

        # Sigma (Filter Kernel)
        self.lbl_s = ctk.CTkLabel(info_card, text="Gaussian Sigma: 1.0", font=FONTS["small"])
        self.lbl_s.pack(anchor="w", pady=(2, 0))
        self.slider_s = ctk.CTkSlider(info_card, from_=0.1, to=5.0, command=self._on_s)
        self.slider_s.set(1.0)
        self.slider_s.pack(fill="x", pady=(0, 6))

    def _on_a(self, val):
        self.lbl_a.configure(text=f"Edge Blend Weight (Alpha): {val:.2f}")
        self.apply_realtime_change()

    def _on_s(self, val):
        self.lbl_s.configure(text=f"Gaussian Sigma: {val:.2f}")
        self.apply_realtime_change()

    def process_slice(self, slice_data):
        d = np.array(slice_data, dtype=np.float32, copy=True)
        mn, mx = float(d.min()), float(d.max())
        span = mx - mn
        if span <= 0.0:
            return d

        d -= np.float32(mn)
        d *= np.float32(1.0 / span)
        sig = float(self.slider_s.get())
        alpha = np.float32(self.slider_a.get())
        edge = _imp.skimage_feature.canny(d, sigma=sig)
        if alpha != 0.0:
            d[edge] += alpha
        d *= np.float32(span)
        d += np.float32(mn)
        return d

    def process_volume(self, data, affine):
        d = np.array(data, dtype=np.float32, copy=True)
        mn, mx = float(d.min()), float(d.max())
        span = mx - mn
        if span <= 0.0:
            return d, affine

        d -= np.float32(mn)
        d *= np.float32(1.0 / span)

        sig = float(self.slider_s.get())
        alpha = np.float32(self.slider_a.get())
        if alpha != 0.0:
            feature = _imp.skimage_feature
            if d.ndim == 2:
                edge = _imp.skimage_feature.canny(d, sigma=sig)
                d[edge] += alpha
            else:
                for z in range(d.shape[2]):
                    sl = d[:, :, z]
                    # Skip blank/constant slices (e.g. empty background air) where Canny yields all False
                    if float(sl.min()) == float(sl.max()):
                        continue
                    edge = feature.canny(sl, sigma=sig)
                    sl[edge] += alpha

        d *= np.float32(span)
        d += np.float32(mn)
        return d, affine
