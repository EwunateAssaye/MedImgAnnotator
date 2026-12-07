# imprep/modules/app_07_bit_converter.py
from medimg_annotator.imports import ctk, np, tk
from medimg_annotator.imprep.base import BaseNiftiTool
from medimg_annotator.imprep.config import FONTS

class BitConverterFrame(BaseNiftiTool):
    def __init__(self, parent, title, controller):
        super().__init__(
            parent,
            title,
            controller,
            description="Converts volume voxel bit-depth and data types (e.g. 8-bit uint8, 16-bit int16, 32-bit float32)."
        )

    def add_custom_widgets(self, parent):
        info_card = ctk.CTkFrame(parent, fg_color="transparent")
        info_card.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(info_card, text="Target Bit-Depth / Data Type:", font=FONTS["sub_header"]).pack(anchor="w", pady=(0, 4))
        self.bit_mode = tk.StringVar(value="uint8")

        ctk.CTkRadioButton(info_card, text="8-bit unsigned integer (uint8: 0 - 255)", variable=self.bit_mode, value="uint8", font=FONTS["body"], command=self.apply_realtime_change).pack(anchor="w", pady=2)
        ctk.CTkRadioButton(info_card, text="16-bit signed integer (int16)", variable=self.bit_mode, value="int16", font=FONTS["body"], command=self.apply_realtime_change).pack(anchor="w", pady=2)
        ctk.CTkRadioButton(info_card, text="32-bit floating point (float32)", variable=self.bit_mode, value="float32", font=FONTS["body"], command=self.apply_realtime_change).pack(anchor="w", pady=2)

    def _convert_array(self, arr):
        mode = self.bit_mode.get()
        if mode == "uint8":
            f32 = np.asarray(arr, dtype=np.float32)
            mn, mx = float(f32.min()), float(f32.max())
            if mx != mn:
                out = np.array(f32, dtype=np.float32, copy=True)
                out -= np.float32(mn)
                out *= np.float32(255.0 / (mx - mn))
                np.clip(out, 0.0, 255.0, out=out)
                return out.astype(np.uint8)
            return np.zeros(arr.shape, dtype=np.uint8)
        if mode == "int16":
            f32 = np.asarray(arr, dtype=np.float32)
            return np.clip(np.rint(f32), -32768.0, 32767.0).astype(np.int16)
        if mode == "float32":
            return np.asarray(arr, dtype=np.float32)
        return arr

    def process_slice(self, slice_data):
        return self._convert_array(slice_data)

    def process_volume(self, data, affine):
        return self._convert_array(data), affine
