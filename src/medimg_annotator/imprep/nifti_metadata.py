# medimg_annotator/imprep/nifti_metadata.py
"""
Unified NIfTI Header & Medical Metadata Preservation Engine for ImPrep.

Uses strictly centralized imports via `medimg_annotator.imports`.

Provides a hybrid preservation strategy that is 100% compliant with NIfTI-1:
  1. Standard 348-byte NIfTI-1 header fields:
     - pixdim[1..3] & affine (dx, dy, center-to-center dz = SliceThickness + SliceGap)
     - xyzt_units = 'mm'
     - cal_min / cal_max (window bounds)
     - descrip (compact 80-byte summary)
     - accurate datatype / bitpix / slope-intercept handling
  2. Embedded NIfTI-1 Header Extension (ecode=6, UTF-8 JSON):
     - Stores full SliceThickness, SliceGap, SpacingBetweenSlices, PixelSpacing,
       PixelInformation (BitsAllocated/Stored, Rescale, Window, Photometric, Dtype),
       Acquisition metadata, source TIFF/PNG/JPEG tags, and ProcessingHistory
       directly inside the .nii / .nii.gz file itself.
  3. Companion BIDS-style .json sidecar:
     - Writes/reads identically named <stem>.json alongside <stem>.nii.gz for
       human readability and interoperability with external tools.
"""

from medimg_annotator import imports as _imp
from medimg_annotator.imports import (
    Image,
    csv,
    datetime,
    json,
    nib,
    np,
    os,
    re,
    shutil,
)

METADATA_SCHEMA_VERSION = "MedImgAnnotator.NiftiMetadata.v1"
NIFTI_EXT_ECODE_COMMENT = 6  # Official NIfTI-1 'comment' extension code

# Standard EXIF tag ID mapping (avoids importing PIL.ExifTags outside imports hub)
_EXIF_TAG_NAMES = {
    256: "ImageWidth",
    257: "ImageLength",
    258: "BitsPerSample",
    259: "Compression",
    262: "PhotometricInterpretation",
    270: "ImageDescription",
    271: "Make",
    272: "Model",
    274: "Orientation",
    277: "SamplesPerPixel",
    282: "XResolution",
    283: "YResolution",
    296: "ResolutionUnit",
    305: "Software",
    306: "DateTime",
    37510: "UserComment",
}


# ==============================================================================
# UTILITY & SANITIZATION HELPERS
# ==============================================================================

def _utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def get_nifti_stem(filepath):
    """Return path without .nii.gz or .nii suffix."""
    lower = filepath.lower()
    if lower.endswith(".nii.gz"):
        return filepath[:-7]
    if lower.endswith(".nii"):
        return filepath[:-4]
    return os.path.splitext(filepath)[0]


def get_sidecar_path(nifti_path):
    """Return companion BIDS-style .json sidecar path for a NIfTI file."""
    return f"{get_nifti_stem(nifti_path)}.json"


def _to_json_safe(val):
    """Recursively convert pydicom/numpy/PIL/TIFF objects to JSON-serializable Python types."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 6)
    if isinstance(val, bytes):
        try:
            return val.decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            return repr(val)
    if isinstance(val, str):
        return val.strip("\x00").strip()
    if isinstance(val, dict):
        out = {}
        for k, v in val.items():
            sv = _to_json_safe(v)
            if sv is not None:
                out[str(k)] = sv
        return out
    if isinstance(val, np.ndarray):
        return [_to_json_safe(x) for x in val.tolist()]
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        try:
            return round(float(val), 6) if val.denominator != 0 else None
        except Exception:
            return None
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(x) for x in val]
    if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        try:
            return [_to_json_safe(x) for x in list(val)]
        except Exception:
            pass
    try:
        return float(val)
    except Exception:
        pass
    return str(val).strip()


def _safe_float(val, default=None):
    """Safely parse scalar or first item of list/MultiValue into a finite float."""
    if val is None:
        return default
    if isinstance(val, (list, tuple)) or (
        hasattr(val, "__iter__") and not isinstance(val, (str, bytes))
    ):
        try:
            items = list(val)
            if not items:
                return default
            val = items[0]
        except Exception:
            return default
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            if val.denominator == 0:
                return default
            f = float(val.numerator) / float(val.denominator)
        else:
            f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except Exception:
        return default


def _safe_int(val, default=None):
    f = _safe_float(val, default=None)
    if f is None:
        return default
    try:
        return int(round(f))
    except Exception:
        return default


def _unit_to_mm_factor(unit_str):
    """Return multiplicative factor to convert a length unit string into millimeters."""
    if not unit_str:
        return None
    u = str(unit_str).strip().lower().replace("\u00b5", "u").replace("\u03bc", "u")
    mapping = {
        "mm": 1.0,
        "millimeter": 1.0,
        "millimeters": 1.0,
        "millimetre": 1.0,
        "millimetres": 1.0,
        "cm": 10.0,
        "centimeter": 10.0,
        "centimeters": 10.0,
        "m": 1000.0,
        "meter": 1000.0,
        "meters": 1000.0,
        "um": 1e-3,
        "micron": 1e-3,
        "microns": 1e-3,
        "micrometer": 1e-3,
        "micrometers": 1e-3,
        "nm": 1e-6,
        "nanometer": 1e-6,
        "nanometers": 1e-6,
        "in": 25.4,
        "inch": 25.4,
        "inches": 25.4,
    }
    return mapping.get(u)


def _sync_top_level_aliases(meta):
    """Keep BIDS-style top-level fields synchronized with structured Geometry/PixelInformation/Acquisition."""
    geom = meta.setdefault("Geometry", {})
    pix = meta.setdefault("PixelInformation", {})
    acq = meta.setdefault("Acquisition", {})

    meta["SchemaVersion"] = METADATA_SCHEMA_VERSION
    if geom.get("SliceThickness") is not None:
        meta["SliceThickness"] = round(float(geom["SliceThickness"]), 6)
    elif "SliceThickness" not in meta:
        meta["SliceThickness"] = None

    if geom.get("SpacingBetweenSlices") is not None:
        meta["SpacingBetweenSlices"] = round(float(geom["SpacingBetweenSlices"]), 6)
    elif "SpacingBetweenSlices" not in meta:
        meta["SpacingBetweenSlices"] = None

    if geom.get("SliceGap") is not None:
        meta["SliceGap"] = round(float(geom["SliceGap"]), 6)
    elif "SliceGap" not in meta:
        meta["SliceGap"] = None

    if geom.get("PixelSpacing") is not None:
        meta["PixelSpacing"] = _to_json_safe(geom["PixelSpacing"])
    elif geom.get("PixelSizeMM") is not None:
        ps = geom["PixelSizeMM"]
        if isinstance(ps, (list, tuple)) and len(ps) >= 2:
            meta["PixelSpacing"] = _to_json_safe([ps[1], ps[0]])

    if geom.get("VoxelSizeMM") is not None:
        meta["VoxelSizeMM"] = _to_json_safe(geom["VoxelSizeMM"])

    if acq.get("Modality"):
        meta["Modality"] = acq["Modality"]
    if acq.get("EchoTime") is not None:
        meta["EchoTime"] = _to_json_safe(acq["EchoTime"])
    if acq.get("RepetitionTime") is not None:
        meta["RepetitionTime"] = _to_json_safe(acq["RepetitionTime"])

    meta["PixelInformation"] = _to_json_safe(pix)
    meta["Geometry"] = _to_json_safe(geom)
    meta["Acquisition"] = _to_json_safe(acq)
    return meta


# ==============================================================================
# 1. DICOM SERIES METADATA EXTRACTION
# ==============================================================================

def _get_enhanced_dicom_item(ds, group_name, elem_name):
    """Extract attribute from Enhanced Multi-Frame DICOM functional groups if present."""
    for seq_name in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        seq = getattr(ds, seq_name, None)
        if seq and len(seq) > 0:
            item0 = seq[0]
            grp = getattr(item0, group_name, None)
            if grp and len(grp) > 0:
                val = getattr(grp[0], elem_name, None)
                if val is not None:
                    return val
    return None


def extract_dicom_series_metadata(dicom_files, include_patient_info=False):
    """
    Extract comprehensive geometric, pixel, and acquisition metadata from a DICOM series.

    Computes geometrically accurate center-to-center spacing and SliceGap using
    per-slice ImagePositionPatient projections onto the slice normal vector
    (n = row_cosine x col_cosine), with fallbacks to SpacingBetweenSlices and SliceThickness.
    """
    pydicom = _imp.pydicom
    if pydicom is None:
        raise ImportError("pydicom is required to extract DICOM metadata.")
    if not dicom_files:
        return {}

    datasets = []
    for fpath in dicom_files:
        try:
            ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
            datasets.append((fpath, ds))
        except Exception:
            continue

    if not datasets:
        return {}

    _, ref = datasets[0]

    # --- Pixel Spacing [row_mm, col_mm] ---
    pixel_spacing = None
    pixel_spacing_source = None
    for tag_name in ("PixelSpacing", "ImagerPixelSpacing", "NominalScannedPixelSpacing"):
        raw_ps = getattr(ref, tag_name, None)
        if raw_ps is not None and len(raw_ps) >= 2:
            r_mm = _safe_float(raw_ps[0])
            c_mm = _safe_float(raw_ps[1])
            if r_mm and c_mm and r_mm > 0 and c_mm > 0:
                pixel_spacing = [round(r_mm, 6), round(c_mm, 6)]
                pixel_spacing_source = tag_name
                break
    if pixel_spacing is None:
        raw_ps = _get_enhanced_dicom_item(ref, "PixelMeasuresSequence", "PixelSpacing")
        if raw_ps is not None and len(raw_ps) >= 2:
            r_mm = _safe_float(raw_ps[0])
            c_mm = _safe_float(raw_ps[1])
            if r_mm and c_mm and r_mm > 0 and c_mm > 0:
                pixel_spacing = [round(r_mm, 6), round(c_mm, 6)]
                pixel_spacing_source = "PixelMeasuresSequence.PixelSpacing"

    # --- Slice Thickness ---
    slice_thickness = _safe_float(getattr(ref, "SliceThickness", None))
    if slice_thickness is None:
        slice_thickness = _safe_float(
            _get_enhanced_dicom_item(ref, "PixelMeasuresSequence", "SliceThickness")
        )

    # --- DICOM Tag SpacingBetweenSlices ---
    tag_sbs = _safe_float(getattr(ref, "SpacingBetweenSlices", None))
    if tag_sbs is None:
        tag_sbs = _safe_float(
            _get_enhanced_dicom_item(ref, "PixelMeasuresSequence", "SpacingBetweenSlices")
        )

    # --- Orientation & Exact Slice Position Geometry ---
    iop_raw = getattr(ref, "ImageOrientationPatient", None)
    if iop_raw is None:
        iop_raw = _get_enhanced_dicom_item(ref, "PlaneOrientationSequence", "ImageOrientationPatient")
    iop = None
    slice_normal = None
    if iop_raw is not None and len(iop_raw) >= 6:
        try:
            iop = [float(x) for x in iop_raw[:6]]
            row_cos = np.array(iop[:3], dtype=np.float64)
            col_cos = np.array(iop[3:6], dtype=np.float64)
            n_vec = np.cross(row_cos, col_cos)
            n_norm = np.linalg.norm(n_vec)
            if n_norm > 1e-8:
                slice_normal = n_vec / n_norm
        except Exception:
            iop = None
            slice_normal = None

    # Collect per-slice IPPs (including multi-frame PerFrameFunctionalGroupsSequence)
    ipp_list = []
    slice_locations = []
    for _, ds in datasets:
        ipp = getattr(ds, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            try:
                ipp_list.append(np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])], dtype=np.float64))
            except Exception:
                pass
        elif hasattr(ds, "PerFrameFunctionalGroupsSequence"):
            try:
                for frame_grp in ds.PerFrameFunctionalGroupsSequence:
                    pos_seq = getattr(frame_grp, "PlanePositionSequence", None)
                    if pos_seq and len(pos_seq) > 0:
                        f_ipp = getattr(pos_seq[0], "ImagePositionPatient", None)
                        if f_ipp is not None and len(f_ipp) >= 3:
                            ipp_list.append(
                                np.array([float(f_ipp[0]), float(f_ipp[1]), float(f_ipp[2])], dtype=np.float64)
                            )
            except Exception:
                pass

        sl = _safe_float(getattr(ds, "SliceLocation", None))
        if sl is not None:
            slice_locations.append(sl)

    ipp_first = None
    ipp_last = None
    computed_sbs = None
    sbs_min = None
    sbs_max = None
    gap_uniform = None
    gap_method = "Unknown"

    if len(ipp_list) >= 2:
        if slice_normal is not None:
            proj = sorted((float(np.dot(p, slice_normal)), p) for p in ipp_list)
            positions = [x[0] for x in proj]
            ipp_first = [round(float(v), 4) for v in proj[0][1]]
            ipp_last = [round(float(v), 4) for v in proj[-1][1]]
            diffs = np.diff(positions)
            valid_diffs = diffs[diffs > 1e-4]
        else:
            proj = sorted((float(p[2]), p) for p in ipp_list)
            ipp_first = [round(float(v), 4) for v in proj[0][1]]
            ipp_last = [round(float(v), 4) for v in proj[-1][1]]
            diffs = np.array([np.linalg.norm(proj[i + 1][1] - proj[i][1]) for i in range(len(proj) - 1)])
            valid_diffs = diffs[diffs > 1e-4]

        if len(valid_diffs) > 0:
            computed_sbs = float(np.median(valid_diffs))
            sbs_min = float(np.min(valid_diffs))
            sbs_max = float(np.max(valid_diffs))
            gap_uniform = bool((sbs_max - sbs_min) <= 0.05)
            gap_method = "ImagePositionPatient"
    elif len(ipp_list) == 1:
        ipp_first = [round(float(v), 4) for v in ipp_list[0]]
        ipp_last = ipp_first

    if computed_sbs is None and len(slice_locations) >= 2:
        sl_sorted = sorted(slice_locations)
        diffs = np.diff(sl_sorted)
        valid_diffs = diffs[diffs > 1e-4]
        if len(valid_diffs) > 0:
            computed_sbs = float(np.median(valid_diffs))
            sbs_min = float(np.min(valid_diffs))
            sbs_max = float(np.max(valid_diffs))
            gap_uniform = bool((sbs_max - sbs_min) <= 0.05)
            gap_method = "SliceLocation"

    # Resolve final SpacingBetweenSlices and SliceGap
    spacing_between_slices = None
    slice_gap = None

    if computed_sbs is not None:
        spacing_between_slices = round(computed_sbs, 6)
        if slice_thickness is not None:
            gap_val = computed_sbs - slice_thickness
            if abs(gap_val) < 1e-4:
                gap_val = 0.0
            slice_gap = round(gap_val, 6)
    elif tag_sbs is not None:
        spacing_between_slices = round(abs(tag_sbs), 6)
        gap_method = "SpacingBetweenSlicesTag"
        if slice_thickness is not None:
            gap_val = abs(tag_sbs) - slice_thickness
            if abs(gap_val) < 1e-4:
                gap_val = 0.0
            slice_gap = round(gap_val, 6)
    elif slice_thickness is not None:
        spacing_between_slices = round(slice_thickness, 6)
        if len(datasets) == 1 and _safe_int(getattr(ref, "NumberOfFrames", 1), 1) == 1:
            slice_gap = 0.0
            gap_method = "SingleSlice"
        else:
            slice_gap = 0.0
            gap_method = "SliceThicknessFallback"

    dx = pixel_spacing[1] if pixel_spacing else 1.0
    dy = pixel_spacing[0] if pixel_spacing else 1.0
    dz = spacing_between_slices if (spacing_between_slices and spacing_between_slices > 0) else (
        slice_thickness if (slice_thickness and slice_thickness > 0) else 1.0
    )

    # --- Pixel Information ---
    rescale_slope = _safe_float(getattr(ref, "RescaleSlope", None))
    if rescale_slope is None:
        rescale_slope = _safe_float(
            _get_enhanced_dicom_item(ref, "PixelValueTransformationSequence", "RescaleSlope"),
            default=1.0,
        )
    rescale_intercept = _safe_float(getattr(ref, "RescaleIntercept", None))
    if rescale_intercept is None:
        rescale_intercept = _safe_float(
            _get_enhanced_dicom_item(ref, "PixelValueTransformationSequence", "RescaleIntercept"),
            default=0.0,
        )
    rescale_type = getattr(ref, "RescaleType", None)
    if rescale_type is None:
        rescale_type = _get_enhanced_dicom_item(ref, "PixelValueTransformationSequence", "RescaleType")
    if rescale_type is None and str(getattr(ref, "Modality", "")).upper() == "CT":
        rescale_type = "HU"

    wc_raw = getattr(ref, "WindowCenter", None)
    ww_raw = getattr(ref, "WindowWidth", None)
    if wc_raw is None:
        wc_raw = _get_enhanced_dicom_item(ref, "FrameVOILUTSequence", "WindowCenter")
    if ww_raw is None:
        ww_raw = _get_enhanced_dicom_item(ref, "FrameVOILUTSequence", "WindowWidth")

    bits_alloc = _safe_int(getattr(ref, "BitsAllocated", None))
    bits_stored = _safe_int(getattr(ref, "BitsStored", None))
    high_bit = _safe_int(getattr(ref, "HighBit", None))
    pix_rep = _safe_int(getattr(ref, "PixelRepresentation", None))
    pix_rep_str = "signed" if pix_rep == 1 else ("unsigned" if pix_rep == 0 else None)

    inferred_dtype = None
    if bits_alloc == 8:
        inferred_dtype = "int8" if pix_rep == 1 else "uint8"
    elif bits_alloc == 16:
        inferred_dtype = "int16" if pix_rep == 1 else "uint16"
    elif bits_alloc == 32:
        inferred_dtype = "int32" if pix_rep == 1 else "uint32"

    num_frames = _safe_int(getattr(ref, "NumberOfFrames", None))
    num_slices = max(len(datasets), num_frames or 0)

    pixel_info = {
        "OriginalDtype": inferred_dtype,
        "BitsAllocated": bits_alloc,
        "BitsStored": bits_stored,
        "HighBit": high_bit,
        "PixelRepresentation": pix_rep,
        "PixelRepresentationLabel": pix_rep_str,
        "PhotometricInterpretation": _to_json_safe(getattr(ref, "PhotometricInterpretation", None)),
        "SamplesPerPixel": _safe_int(getattr(ref, "SamplesPerPixel", 1), 1),
        "RescaleSlope": rescale_slope,
        "RescaleIntercept": rescale_intercept,
        "RescaleType": _to_json_safe(rescale_type),
        "WindowCenter": _to_json_safe(wc_raw),
        "WindowWidth": _to_json_safe(ww_raw),
        "SmallestImagePixelValue": _safe_float(getattr(ref, "SmallestImagePixelValue", None)),
        "LargestImagePixelValue": _safe_float(getattr(ref, "LargestImagePixelValue", None)),
    }

    acq_fields = [
        "Modality", "Manufacturer", "ManufacturerModelName", "MagneticFieldStrength",
        "SeriesDescription", "ProtocolName", "StudyDescription", "BodyPartExamined",
        "ScanningSequence", "SequenceVariant", "MRAcquisitionType",
        "EchoTime", "RepetitionTime", "InversionTime", "FlipAngle", "EchoTrainLength",
        "ImagingFrequency", "PixelBandwidth",
        "KVP", "Exposure", "ExposureTime", "XRayTubeCurrent", "ConvolutionKernel",
        "ReconstructionDiameter", "SeriesNumber", "SeriesInstanceUID",
        "ImageType", "PhotometricInterpretation", "PatientPosition",
    ]
    acquisition = {}
    for field in acq_fields:
        val = getattr(ref, field, None)
        if val is not None:
            jval = _to_json_safe(val)
            if jval not in (None, "", []):
                acquisition[field] = jval

    if include_patient_info:
        for pfield in ("PatientID", "StudyDate", "SeriesDate", "StudyInstanceUID", "AccessionNumber"):
            val = getattr(ref, pfield, None)
            if val is not None:
                jval = _to_json_safe(val)
                if jval not in (None, ""):
                    acquisition[pfield] = jval

    geometry = {
        "PixelSizeMM": [round(dx, 6), round(dy, 6)],
        "PixelSpacing": pixel_spacing,
        "PixelSpacingSource": pixel_spacing_source,
        "VoxelSizeMM": [round(dx, 6), round(dy, 6), round(dz, 6)],
        "SliceThickness": round(slice_thickness, 6) if slice_thickness is not None else None,
        "SpacingBetweenSlices": spacing_between_slices,
        "DICOMTagSpacingBetweenSlices": round(tag_sbs, 6) if tag_sbs is not None else None,
        "SliceGap": slice_gap,
        "SliceGapMethod": gap_method,
        "SliceGapUniform": gap_uniform,
        "SliceSpacingMinMM": round(sbs_min, 6) if sbs_min is not None else None,
        "SliceSpacingMaxMM": round(sbs_max, 6) if sbs_max is not None else None,
        "NumSlices": num_slices,
        "Rows": _safe_int(getattr(ref, "Rows", None)),
        "Columns": _safe_int(getattr(ref, "Columns", None)),
        "SpatialUnits": "mm",
        "ImageOrientationPatient": _to_json_safe(iop),
        "ImagePositionPatientFirst": ipp_first,
        "ImagePositionPatientLast": ipp_last,
        "PatientPosition": _to_json_safe(getattr(ref, "PatientPosition", None)),
    }

    metadata = {
        "SchemaVersion": METADATA_SCHEMA_VERSION,
        "SourceFormat": "DICOM",
        "CreatedTimestamp": _utc_now_iso(),
        "Geometry": geometry,
        "PixelInformation": pixel_info,
        "Acquisition": acquisition,
        "SourceHeaderTags": {
            "TransferSyntaxUID": _to_json_safe(getattr(getattr(ref, "file_meta", None), "TransferSyntaxUID", None)),
            "SourceFileCount": len(datasets),
        },
        "ProcessingHistory": [],
    }

    return _sync_top_level_aliases(metadata)


# ==============================================================================
# 2. TIFF / OME-TIFF / IMAGEJ / PNG / JPEG / BMP METADATA EXTRACTION
# ==============================================================================

def _parse_ome_xml_spacing(ome_xml):
    """Parse PhysicalSizeX/Y/Z (converted to mm) from OME-TIFF XML string using regex."""
    result = {}
    if not ome_xml:
        return result
    try:
        m = re.search(r"<(?:\w+:)?Pixels\b([^>]*)>", str(ome_xml))
        if not m:
            return result
        attrs = dict(re.findall(r'([A-Za-z0-9_:-]+)\s*=\s*"([^"]*)"', m.group(1)))
        for axis, key in (("X", "dx"), ("Y", "dy"), ("Z", "dz")):
            val = _safe_float(attrs.get(f"PhysicalSize{axis}"))
            unit = attrs.get(f"PhysicalSize{axis}Unit", "um")
            factor = _unit_to_mm_factor(unit)
            if val is not None and val > 0 and factor is not None:
                result[key] = round(val * factor, 6)
                result[f"{key}_unit_orig"] = unit
        if attrs.get("Type"):
            result["ome_pixel_type"] = attrs["Type"]
    except Exception:
        pass
    return result


def extract_2d_image_metadata(filepaths):
    """
    Extract embedded resolution, Z-spacing, bit-depth, and header tags from
    TIFF (including OME-TIFF, ImageJ TIFF, multi-page TIFF), PNG, JPEG, or BMP files.
    """
    if isinstance(filepaths, str):
        filepaths = [filepaths]
    if not filepaths:
        return {}

    first_path = filepaths[0]
    ext = os.path.splitext(first_path)[1].lower()

    info = {
        "source_format": ext.lstrip(".").upper() or "IMAGE",
        "file_count": len(filepaths),
        "num_slices": len(filepaths),
        "is_multipage_tiff": False,
        "width": None,
        "height": None,
        "detected_dx_mm": None,
        "detected_dy_mm": None,
        "detected_dz_mm": None,
        "detected_slice_thickness_mm": None,
        "detected_slice_gap_mm": None,
        "calibration_source": None,
        "is_calibrated": False,
        "pixel_info": {},
        "source_tags": {},
    }

    # --- A. TIFF / OME-TIFF / ImageJ TIFF ---
    tifffile = _imp.tifffile
    if ext in (".tif", ".tiff") and tifffile is not None:
        info["source_format"] = "TIFF"
        try:
            with tifffile.TiffFile(first_path) as tif:
                page0 = tif.pages[0]
                shape = page0.shape
                dtype_str = str(page0.dtype)
                bits_per_sample = _to_json_safe(getattr(page0, "bitspersample", None))
                samples_per_pixel = _safe_int(getattr(page0, "samplesperpixel", 1), 1)
                photometric = str(getattr(page0, "photometric", ""))

                num_pages = len(tif.pages)
                if len(filepaths) == 1 and num_pages > 1:
                    info["is_multipage_tiff"] = True
                    info["num_slices"] = num_pages

                if len(shape) >= 2:
                    info["height"] = int(shape[0])
                    info["width"] = int(shape[1])

                info["pixel_info"] = {
                    "OriginalDtype": dtype_str,
                    "BitsAllocated": int(np.dtype(page0.dtype).itemsize * 8),
                    "BitsStored": _safe_int(bits_per_sample) or int(np.dtype(page0.dtype).itemsize * 8),
                    "PixelRepresentation": 1 if np.issubdtype(page0.dtype, np.signedinteger) else 0,
                    "PixelRepresentationLabel": (
                        "float" if np.issubdtype(page0.dtype, np.floating)
                        else ("signed" if np.issubdtype(page0.dtype, np.signedinteger) else "unsigned")
                    ),
                    "PhotometricInterpretation": photometric,
                    "SamplesPerPixel": samples_per_pixel,
                    "ColorMode": "rgb" if samples_per_pixel in (3, 4) else "grayscale",
                }

                tags = {}
                for tname in (
                    "XResolution", "YResolution", "ResolutionUnit", "ImageDescription",
                    "Software", "DateTime", "Compression", "BitsPerSample",
                    "SampleFormat", "PhotometricInterpretation", "MinSampleValue", "MaxSampleValue",
                ):
                    t = page0.tags.get(tname)
                    if t is not None:
                        tags[tname] = _to_json_safe(t.value)

                # 1. OME-TIFF XML
                if getattr(tif, "is_ome", False) and tif.ome_metadata:
                    ome_sp = _parse_ome_xml_spacing(tif.ome_metadata)
                    if ome_sp.get("dx"):
                        info["detected_dx_mm"] = ome_sp["dx"]
                    if ome_sp.get("dy"):
                        info["detected_dy_mm"] = ome_sp["dy"]
                    if ome_sp.get("dz"):
                        info["detected_dz_mm"] = ome_sp["dz"]
                        info["detected_slice_thickness_mm"] = ome_sp["dz"]
                    if any(k in ome_sp for k in ("dx", "dy", "dz")):
                        info["calibration_source"] = "OME-TIFF XML"
                        info["is_calibrated"] = True
                    tags["OME_Parsed"] = ome_sp

                # 2. ImageJ TIFF metadata
                ij_meta = getattr(tif, "imagej_metadata", None)
                if ij_meta and isinstance(ij_meta, dict):
                    tags["ImageJ"] = _to_json_safe(ij_meta)
                    ij_unit = ij_meta.get("unit")
                    unit_factor = _unit_to_mm_factor(ij_unit)
                    if unit_factor is not None:
                        xres = page0.tags.get("XResolution")
                        yres = page0.tags.get("YResolution")
                        if xres is not None and info["detected_dx_mm"] is None:
                            xv = xres.value
                            xr = (xv[0] / xv[1]) if (isinstance(xv, tuple) and len(xv) == 2 and xv[1]) else _safe_float(xv)
                            if xr and xr > 0:
                                info["detected_dx_mm"] = round(unit_factor / xr, 6)
                        if yres is not None and info["detected_dy_mm"] is None:
                            yv = yres.value
                            yr = (yv[0] / yv[1]) if (isinstance(yv, tuple) and len(yv) == 2 and yv[1]) else _safe_float(yv)
                            if yr and yr > 0:
                                info["detected_dy_mm"] = round(unit_factor / yr, 6)
                        ij_z = _safe_float(ij_meta.get("spacing"))
                        if ij_z and ij_z > 0 and info["detected_dz_mm"] is None:
                            info["detected_dz_mm"] = round(ij_z * unit_factor, 6)
                            info["detected_slice_thickness_mm"] = round(ij_z * unit_factor, 6)
                        if info["calibration_source"] is None and (info["detected_dx_mm"] or info["detected_dz_mm"]):
                            info["calibration_source"] = f"ImageJ TIFF (unit={ij_unit})"
                            info["is_calibrated"] = True

                # 3. Standard TIFF XResolution / YResolution / ResolutionUnit
                if info["detected_dx_mm"] is None or info["detected_dy_mm"] is None:
                    res_unit_tag = page0.tags.get("ResolutionUnit")
                    xres_tag = page0.tags.get("XResolution")
                    yres_tag = page0.tags.get("YResolution")
                    res_unit = None
                    if res_unit_tag is not None:
                        ru_val = res_unit_tag.value
                        ru_str = str(ru_val).upper()
                        if ru_val == 2 or "INCH" in ru_str:
                            res_unit = ("inch", 25.4)
                        elif ru_val == 3 or "CENTIMETER" in ru_str:
                            res_unit = ("cm", 10.0)
                    if res_unit is not None:
                        unit_label, mm_per_unit = res_unit
                        if xres_tag is not None and info["detected_dx_mm"] is None:
                            xv = xres_tag.value
                            xr = (xv[0] / xv[1]) if (isinstance(xv, tuple) and len(xv) == 2 and xv[1]) else _safe_float(xv)
                            if xr and xr > 0:
                                info["detected_dx_mm"] = round(mm_per_unit / xr, 6)
                        if yres_tag is not None and info["detected_dy_mm"] is None:
                            yv = yres_tag.value
                            yr = (yv[0] / yv[1]) if (isinstance(yv, tuple) and len(yv) == 2 and yv[1]) else _safe_float(yv)
                            if yr and yr > 0:
                                info["detected_dy_mm"] = round(mm_per_unit / yr, 6)
                        if info["calibration_source"] is None and (info["detected_dx_mm"] or info["detected_dy_mm"]):
                            info["calibration_source"] = f"TIFF Resolution ({unit_label})"
                            info["is_calibrated"] = (unit_label == "cm")

                desc_tag = page0.tags.get("ImageDescription")
                if desc_tag is not None and isinstance(desc_tag.value, str):
                    _try_extract_embedded_text_kv(desc_tag.value, info)

                info["source_tags"] = _to_json_safe(tags)
        except Exception as e:
            info["source_tags"]["tiff_read_warning"] = str(e)

    # --- B. PNG / JPEG / BMP (or TIFF fallback via PIL) ---
    if info["width"] is None:
        try:
            with Image.open(first_path) as pil_img:
                info["width"], info["height"] = pil_img.size
                info["source_format"] = (pil_img.format or ext.lstrip(".").upper() or "IMAGE").upper()
                mode = pil_img.mode
                arr_sample = np.array(pil_img)
                dtype_str = str(arr_sample.dtype)
                bits_alloc = int(arr_sample.dtype.itemsize * 8)

                info["pixel_info"] = {
                    "OriginalDtype": dtype_str,
                    "BitsAllocated": bits_alloc,
                    "BitsStored": bits_alloc,
                    "PixelRepresentation": 1 if np.issubdtype(arr_sample.dtype, np.signedinteger) else 0,
                    "PixelRepresentationLabel": (
                        "float" if np.issubdtype(arr_sample.dtype, np.floating)
                        else ("signed" if np.issubdtype(arr_sample.dtype, np.signedinteger) else "unsigned")
                    ),
                    "PhotometricInterpretation": "RGB" if mode in ("RGB", "RGBA") else "MONOCHROME2",
                    "SamplesPerPixel": 4 if mode == "RGBA" else (3 if mode == "RGB" else 1),
                    "ColorMode": mode,
                }

                tags = {}
                for k, v in (pil_img.info or {}).items():
                    if k in ("icc_profile", "exif"):
                        continue
                    tags[str(k)] = _to_json_safe(v)
                    if isinstance(v, str):
                        _try_extract_embedded_text_kv(v, info)

                dpi = pil_img.info.get("dpi")
                if dpi and isinstance(dpi, (tuple, list)) and len(dpi) >= 2:
                    dx_dpi = _safe_float(dpi[0])
                    dy_dpi = _safe_float(dpi[1])
                    if dx_dpi and dy_dpi and dx_dpi > 0 and dy_dpi > 0:
                        if info["detected_dx_mm"] is None:
                            info["detected_dx_mm"] = round(25.4 / dx_dpi, 6)
                        if info["detected_dy_mm"] is None:
                            info["detected_dy_mm"] = round(25.4 / dy_dpi, 6)
                        if info["calibration_source"] is None:
                            is_generic_dpi = (
                                abs(dx_dpi - dy_dpi) < 0.5
                                and any(abs(dx_dpi - d) < 1.0 for d in (72.0, 96.0, 150.0, 300.0))
                            )
                            info["calibration_source"] = f"{info['source_format']} DPI ({dx_dpi:.1f}x{dy_dpi:.1f})"
                            info["is_calibrated"] = not is_generic_dpi

                try:
                    exif = pil_img.getexif()
                    if exif:
                        exif_dict = {}
                        for tag_id, val in exif.items():
                            tname = _EXIF_TAG_NAMES.get(tag_id, f"Tag_{tag_id}")
                            exif_dict[tname] = _to_json_safe(val)
                            if tname in ("ImageDescription", "UserComment") and isinstance(val, str):
                                _try_extract_embedded_text_kv(val, info)
                        if exif_dict:
                            tags["EXIF"] = exif_dict
                            if info["detected_dx_mm"] is None and "XResolution" in exif_dict and "YResolution" in exif_dict:
                                ru = _safe_int(exif_dict.get("ResolutionUnit"), 2)
                                mm_per_unit = 10.0 if ru == 3 else (25.4 if ru == 2 else None)
                                xr = _safe_float(exif_dict.get("XResolution"))
                                yr = _safe_float(exif_dict.get("YResolution"))
                                if mm_per_unit and xr and yr and xr > 0 and yr > 0:
                                    info["detected_dx_mm"] = round(mm_per_unit / xr, 6)
                                    info["detected_dy_mm"] = round(mm_per_unit / yr, 6)
                                    info["calibration_source"] = f"EXIF Resolution ({'cm' if ru == 3 else 'inch'})"
                                    info["is_calibrated"] = (ru == 3)
                except Exception:
                    pass

                info["source_tags"] = _to_json_safe(tags)
        except Exception as e:
            info["source_tags"]["pil_read_warning"] = str(e)

    parts = [
        f"Format: {info['source_format']}",
        f"Dims: {info['width'] or '?'}x{info['height'] or '?'} x {info['num_slices']} slice(s)",
        f"Dtype: {info['pixel_info'].get('OriginalDtype', '?')} ({info['pixel_info'].get('BitsAllocated', '?')}-bit)",
    ]
    if info["detected_dx_mm"] or info["detected_dz_mm"]:
        cal_tag = "calibrated" if info["is_calibrated"] else "DPI hint - verify"
        sp_txt = (
            f"dx={info['detected_dx_mm'] or '?'} mm, "
            f"dy={info['detected_dy_mm'] or '?'} mm"
        )
        if info["detected_dz_mm"] is not None:
            sp_txt += f", dz={info['detected_dz_mm']} mm"
        parts.append(f"Detected ({info['calibration_source']}, {cal_tag}): {sp_txt}")
    else:
        parts.append("No physical spacing tags embedded (enter spacing or import metadata)")

    info["summary_text"] = " | ".join(parts)
    return info


def _try_extract_embedded_text_kv(text, info):
    """Look for JSON metadata inside PNG/TIFF/EXIF text descriptions."""
    if not text or not isinstance(text, str):
        return
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                st = _safe_float(parsed.get("SliceThickness"))
                sg = _safe_float(parsed.get("SliceGap"))
                sbs = _safe_float(parsed.get("SpacingBetweenSlices"))
                ps = parsed.get("PixelSpacing")
                if st is not None and st > 0:
                    info["detected_slice_thickness_mm"] = round(st, 6)
                    info["is_calibrated"] = True
                    info["calibration_source"] = "Embedded Text JSON"
                if sg is not None:
                    info["detected_slice_gap_mm"] = round(sg, 6)
                if sbs is not None and sbs > 0:
                    info["detected_dz_mm"] = round(sbs, 6)
                if isinstance(ps, (list, tuple)) and len(ps) >= 2:
                    r_mm, c_mm = _safe_float(ps[0]), _safe_float(ps[1])
                    if r_mm and c_mm:
                        info["detected_dy_mm"] = round(r_mm, 6)
                        info["detected_dx_mm"] = round(c_mm, 6)
                        info["is_calibrated"] = True
                        info["calibration_source"] = "Embedded Text JSON"
        except Exception:
            pass


def build_stack_metadata(
    source_info,
    dx_mm,
    dy_mm,
    slice_thickness_mm,
    slice_gap_mm,
    saved_dtype,
    volume_shape,
    min_val,
    max_val,
    reference_metadata=None,
):
    """Construct standardized NIfTI metadata dictionary for 2D/stack (JPG/PNG/TIFF) -> NIfTI."""
    dz_mm = float(slice_thickness_mm) + float(slice_gap_mm)
    if dz_mm <= 0:
        dz_mm = float(slice_thickness_mm) if float(slice_thickness_mm) > 0 else 1.0

    pix_info = dict((source_info or {}).get("pixel_info", {}))
    pix_info["SavedDtype"] = str(saved_dtype)
    pix_info["MinPixelValue"] = round(float(min_val), 6) if min_val is not None else None
    pix_info["MaxPixelValue"] = round(float(max_val), 6) if max_val is not None else None

    acquisition = {}
    ref_geom = {}
    if reference_metadata and isinstance(reference_metadata, dict):
        acquisition = dict(reference_metadata.get("Acquisition", {}))
        ref_geom = dict(reference_metadata.get("Geometry", {}))
        for k, v in reference_metadata.get("PixelInformation", {}).items():
            if k not in pix_info or pix_info[k] is None:
                pix_info[k] = v

    geometry = {
        "PixelSizeMM": [round(float(dx_mm), 6), round(float(dy_mm), 6)],
        "PixelSpacing": [round(float(dy_mm), 6), round(float(dx_mm), 6)],
        "VoxelSizeMM": [round(float(dx_mm), 6), round(float(dy_mm), 6), round(float(dz_mm), 6)],
        "SliceThickness": round(float(slice_thickness_mm), 6),
        "SpacingBetweenSlices": round(float(dz_mm), 6),
        "SliceGap": round(float(slice_gap_mm), 6),
        "SliceGapMethod": (
            "ReferenceImport" if reference_metadata else
            ((source_info or {}).get("calibration_source") or "UserInput")
        ),
        "SliceGapUniform": True,
        "NumSlices": int(volume_shape[2]) if len(volume_shape) >= 3 else 1,
        "Width": int(volume_shape[0]) if len(volume_shape) >= 1 else None,
        "Height": int(volume_shape[1]) if len(volume_shape) >= 2 else None,
        "SpatialUnits": "mm",
    }
    for extra_k in ("ImageOrientationPatient", "PatientPosition"):
        if ref_geom.get(extra_k) is not None:
            geometry[extra_k] = ref_geom[extra_k]

    metadata = {
        "SchemaVersion": METADATA_SCHEMA_VERSION,
        "SourceFormat": (source_info or {}).get("source_format", "2D_STACK"),
        "CreatedTimestamp": _utc_now_iso(),
        "Geometry": geometry,
        "PixelInformation": pix_info,
        "Acquisition": acquisition,
        "SourceHeaderTags": (source_info or {}).get("source_tags", {}),
        "ProcessingHistory": [],
    }
    return _sync_top_level_aliases(metadata)


# ==============================================================================
# 3. EXTERNAL METADATA IMPORT (JSON / CSV / DICOM / NIFTI)
# ==============================================================================

def load_reference_metadata(filepath):
    """
    Import geometry & pixel metadata from a reference JSON sidecar, CSV file,
    DICOM file, or NIfTI file.
    """
    if not filepath or not os.path.exists(filepath):
        return {}

    lower = filepath.lower()

    if lower.endswith(".json"):
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        if str(raw.get("SchemaVersion", "")).startswith("MedImgAnnotator"):
            return _sync_top_level_aliases(raw)

        st = _safe_float(raw.get("SliceThickness"))
        sbs = _safe_float(raw.get("SpacingBetweenSlices"))
        sg = _safe_float(raw.get("SliceGap"))
        if sg is None and st is not None and sbs is not None:
            sg = round(sbs - st, 6)
        if sbs is None and st is not None:
            sbs = round(st + (sg or 0.0), 6)

        dx, dy = 1.0, 1.0
        if isinstance(raw.get("PixelSpacing"), (list, tuple)) and len(raw["PixelSpacing"]) >= 2:
            dy = _safe_float(raw["PixelSpacing"][0], 1.0)
            dx = _safe_float(raw["PixelSpacing"][1], 1.0)
        elif isinstance(raw.get("VoxelSizeMM"), (list, tuple)) and len(raw["VoxelSizeMM"]) >= 2:
            dx = _safe_float(raw["VoxelSizeMM"][0], 1.0)
            dy = _safe_float(raw["VoxelSizeMM"][1], 1.0)

        meta = {
            "SchemaVersion": METADATA_SCHEMA_VERSION,
            "SourceFormat": "JSON_IMPORT",
            "CreatedTimestamp": _utc_now_iso(),
            "Geometry": {
                "PixelSizeMM": [dx, dy],
                "PixelSpacing": [dy, dx],
                "VoxelSizeMM": [dx, dy, sbs or st or 1.0],
                "SliceThickness": st,
                "SpacingBetweenSlices": sbs,
                "SliceGap": sg,
                "SpatialUnits": "mm",
                "ImageOrientationPatient": raw.get("ImageOrientationPatientDICOM") or raw.get("ImageOrientationPatient"),
            },
            "PixelInformation": {
                "RescaleSlope": _safe_float(raw.get("RescaleSlope")),
                "RescaleIntercept": _safe_float(raw.get("RescaleIntercept")),
                "WindowCenter": raw.get("WindowCenter"),
                "WindowWidth": raw.get("WindowWidth"),
                "BitsAllocated": _safe_int(raw.get("BitsAllocated")),
                "BitsStored": _safe_int(raw.get("BitsStored")),
            },
            "Acquisition": {
                k: raw[k] for k in (
                    "Modality", "Manufacturer", "ManufacturersModelName", "ManufacturerModelName",
                    "MagneticFieldStrength", "SeriesDescription", "ProtocolName",
                    "EchoTime", "RepetitionTime", "InversionTime", "FlipAngle", "KVP",
                ) if k in raw
            },
            "SourceHeaderTags": {"ImportedFrom": os.path.basename(filepath)},
            "ProcessingHistory": [],
        }
        return _sync_top_level_aliases(meta)

    if lower.endswith(".csv"):
        with open(filepath, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            row = next(reader, None)
        if not row:
            return {}
        norm = {str(k).strip().lower().replace(" ", "").replace("_", ""): v for k, v in row.items() if k}
        dx = _safe_float(norm.get("dx") or norm.get("pixelsizex") or norm.get("pixelspacingx") or norm.get("voxelx"), 1.0)
        dy = _safe_float(norm.get("dy") or norm.get("pixelsizey") or norm.get("pixelspacingy") or norm.get("voxely"), dx)
        ps_raw = norm.get("pixelspacing")
        if ps_raw and ("," in str(ps_raw) or "\\" in str(ps_raw) or "x" in str(ps_raw).lower()):
            parts = re.split(r"[,\\xX\s]+", str(ps_raw).strip("[]() "))
            if len(parts) >= 2:
                r_mm, c_mm = _safe_float(parts[0]), _safe_float(parts[1])
                if r_mm and c_mm:
                    dy, dx = r_mm, c_mm
        st = _safe_float(norm.get("slicethickness") or norm.get("thickness") or norm.get("dz") or norm.get("voxelz"), 1.0)
        sg = _safe_float(norm.get("slicegap") or norm.get("gap") or norm.get("interslicegap"))
        sbs = _safe_float(norm.get("spacingbetweenslices") or norm.get("slicespacing"))
        if sg is None:
            sg = round(sbs - st, 6) if (sbs is not None and st is not None) else 0.0
        if sbs is None:
            sbs = round((st or 1.0) + (sg or 0.0), 6)
        meta = {
            "SchemaVersion": METADATA_SCHEMA_VERSION,
            "SourceFormat": "CSV_IMPORT",
            "CreatedTimestamp": _utc_now_iso(),
            "Geometry": {
                "PixelSizeMM": [dx, dy],
                "PixelSpacing": [dy, dx],
                "VoxelSizeMM": [dx, dy, sbs],
                "SliceThickness": st,
                "SpacingBetweenSlices": sbs,
                "SliceGap": sg,
                "SpatialUnits": "mm",
            },
            "PixelInformation": {},
            "Acquisition": {k: v for k, v in row.items() if k and v not in (None, "")},
            "SourceHeaderTags": {"ImportedFrom": os.path.basename(filepath)},
            "ProcessingHistory": [],
        }
        return _sync_top_level_aliases(meta)

    if lower.endswith((".nii", ".nii.gz")):
        report = inspect_nifti_file(filepath)
        emb = report.get("embedded_metadata") or report.get("sidecar_metadata")
        if emb:
            return _sync_top_level_aliases(dict(emb))
        nh = report.get("nifti_header", {})
        zooms = nh.get("zooms", [1.0, 1.0, 1.0])
        dx = zooms[0] if len(zooms) > 0 else 1.0
        dy = zooms[1] if len(zooms) > 1 else 1.0
        dz = zooms[2] if len(zooms) > 2 else 1.0
        return _sync_top_level_aliases({
            "SchemaVersion": METADATA_SCHEMA_VERSION,
            "SourceFormat": "NIFTI_IMPORT",
            "CreatedTimestamp": _utc_now_iso(),
            "Geometry": {
                "PixelSizeMM": [dx, dy],
                "PixelSpacing": [dy, dx],
                "VoxelSizeMM": [dx, dy, dz],
                "SliceThickness": dz,
                "SpacingBetweenSlices": dz,
                "SliceGap": 0.0,
                "SpatialUnits": "mm",
            },
            "PixelInformation": {"OriginalDtype": nh.get("datatype")},
            "Acquisition": {},
            "SourceHeaderTags": {"ImportedFrom": os.path.basename(filepath)},
            "ProcessingHistory": [],
        })

    if _imp.pydicom is not None:
        try:
            return extract_dicom_series_metadata([filepath])
        except Exception:
            pass

    return {}


# ==============================================================================
# 4. NIFTI-1 HEADER EXTENSION & SIDECAR READ / WRITE ENGINE
# ==============================================================================

def build_compact_descrip(metadata):
    """Build an informative <=79-byte ASCII NIfTI-1 descrip summary string."""
    geom = metadata.get("Geometry", {})
    acq = metadata.get("Acquisition", {})
    parts = []
    if geom.get("SliceThickness") is not None:
        parts.append(f"ST={float(geom['SliceThickness']):.3g}mm")
    if geom.get("SliceGap") is not None:
        parts.append(f"SG={float(geom['SliceGap']):.3g}mm")
    ps = geom.get("PixelSizeMM") or geom.get("PixelSpacing")
    if isinstance(ps, (list, tuple)) and len(ps) >= 2:
        parts.append(f"PS={float(ps[0]):.3g}x{float(ps[1]):.3g}")
    if acq.get("Modality"):
        parts.append(f"Mod={acq['Modality']}")
    if acq.get("EchoTime") is not None:
        parts.append(f"TE={float(acq['EchoTime']):.3g}")
    if not parts and metadata.get("SourceFormat"):
        parts.append(f"Src={metadata['SourceFormat']}")
    text = ";".join(parts)
    return text.encode("ascii", errors="ignore")[:79]


def apply_standard_header_fields(header, metadata, set_window=True):
    """Populate standard NIfTI-1 348-byte fields (xyzt_units, cal_min/cal_max, descrip)."""
    if header is None or not isinstance(header, nib.Nifti1Header):
        return header

    try:
        sp_unit, t_unit = header.get_xyzt_units()
        if sp_unit in (None, "unknown", ""):
            header.set_xyzt_units("mm", t_unit if t_unit not in (None, "unknown", "") else "unknown")
    except Exception:
        try:
            header.set_xyzt_units("mm")
        except Exception:
            pass

    if metadata and isinstance(metadata, dict):
        if set_window:
            pix = metadata.get("PixelInformation", {})
            wc = _safe_float(pix.get("WindowCenter"))
            ww = _safe_float(pix.get("WindowWidth"))
            if wc is not None and ww is not None and ww > 0:
                try:
                    header["cal_min"] = float(wc - ww / 2.0)
                    header["cal_max"] = float(wc + ww / 2.0)
                except Exception:
                    pass

        try:
            curr_desc = bytes(header["descrip"]).decode("ascii", errors="ignore").strip("\x00").strip()
            if not curr_desc or curr_desc.startswith(("ST=", "SG=", "PS=", "Src=")):
                header["descrip"] = build_compact_descrip(metadata)
        except Exception:
            pass

    return header


def embed_metadata_in_header(header, metadata):
    """
    Embed a metadata JSON dictionary directly into a NIfTI-1 header as an
    official NIfTI-1 Header Extension (ecode=6, UTF-8 JSON).
    Replaces any prior MedImgAnnotator extension to prevent duplicates.
    """
    if header is None or not isinstance(header, nib.Nifti1Header) or not metadata:
        return header

    clean_meta = _sync_top_level_aliases(dict(metadata))
    payload = json.dumps(clean_meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    kept_exts = nib.nifti1.Nifti1Extensions()
    for ext in getattr(header, "extensions", []):
        is_ours = False
        if ext.get_code() == NIFTI_EXT_ECODE_COMMENT:
            try:
                content = ext.get_content()
                txt = (
                    content.decode("utf-8", errors="ignore")
                    if isinstance(content, bytes)
                    else str(content)
                ).strip("\x00").strip()
                if '"MedImgAnnotator.NiftiMetadata' in txt:
                    is_ours = True
            except Exception:
                pass
        if not is_ours:
            kept_exts.append(ext)

    kept_exts.append(nib.nifti1.Nifti1Extension(NIFTI_EXT_ECODE_COMMENT, payload))
    header.extensions = kept_exts
    return header


def read_metadata_from_header(header):
    """Extract embedded MedImgAnnotator (or generic JSON) metadata dict from a NIfTI header."""
    if header is None or not hasattr(header, "extensions"):
        return None

    fallback_json = None
    for ext in header.extensions:
        try:
            content = ext.get_content()
            txt = (
                content.decode("utf-8", errors="ignore")
                if isinstance(content, bytes)
                else str(content)
            ).strip("\x00").strip()
            if txt.startswith("{") and txt.endswith("}"):
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    if str(parsed.get("SchemaVersion", "")).startswith("MedImgAnnotator"):
                        return parsed
                    if fallback_json is None:
                        fallback_json = parsed
        except Exception:
            continue
    return fallback_json


def write_sidecar_json(nifti_path, metadata):
    """Write companion BIDS-style <stem>.json sidecar next to nifti_path."""
    if not metadata:
        return None
    sidecar_path = get_sidecar_path(nifti_path)
    clean_meta = _sync_top_level_aliases(dict(metadata))
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(clean_meta, f, indent=2, ensure_ascii=False)
    return sidecar_path


def read_sidecar_json(nifti_path):
    """Read companion <stem>.json sidecar if present next to nifti_path."""
    sidecar_path = get_sidecar_path(nifti_path)
    if not os.path.isfile(sidecar_path):
        return None
    try:
        with open(sidecar_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def copy_or_move_sidecar(src_nifti_path, dst_nifti_path, move=False):
    """Copy or move a companion .json sidecar if it exists alongside src_nifti_path."""
    src_json = get_sidecar_path(src_nifti_path)
    if not os.path.isfile(src_json):
        return None
    dst_json = get_sidecar_path(dst_nifti_path)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(dst_json)), exist_ok=True)
        if move:
            shutil.move(src_json, dst_json)
        else:
            shutil.copy2(src_json, dst_json)
        return dst_json
    except Exception:
        return None


def attach_metadata_to_existing_nifti(
    nifti_path,
    metadata,
    output_path=None,
    embed_extension=True,
    save_sidecar=True,
    reoriented=None,
):
    """
    Attach standard NIfTI fields + Header Extension + optional .json sidecar to an
    existing NIfTI file WITHOUT altering its voxel intensities or dtype.
    """
    dst_path = output_path or nifti_path
    nii = nib.load(nifti_path)

    raw_dtype = nii.get_data_dtype()
    slope = getattr(nii.dataobj, "slope", None)
    inter = getattr(nii.dataobj, "inter", None)
    if slope is None and inter is None:
        slope, inter = nii.header.get_slope_inter()
    has_scaling = (
        (slope is not None and not np.isnan(slope) and abs(float(slope) - 1.0) > 1e-9)
        or (inter is not None and not np.isnan(inter) and abs(float(inter)) > 1e-9)
    )
    if has_scaling:
        data_for_save = nii.get_fdata(dtype=np.float64)
        vol_shape = data_for_save.shape
    else:
        data_for_save = np.asanyarray(nii.dataobj.get_unscaled())
        vol_shape = data_for_save.shape

    hdr = nii.header.copy()
    affine = nii.affine.copy() if nii.affine is not None else np.eye(4)

    meta = _sync_top_level_aliases(dict(metadata)) if metadata else {}
    geom = meta.setdefault("Geometry", {})
    pix = meta.setdefault("PixelInformation", {})

    zooms = [round(float(z), 6) for z in hdr.get_zooms()[:3]]
    geom["NiftiVoxelSizeMM"] = zooms
    geom["NiftiShape"] = [int(s) for s in vol_shape]
    try:
        geom["NiftiOrientation"] = "".join(nib.aff2axcodes(affine))
    except Exception:
        pass
    if reoriented is not None:
        geom["ReorientedToCanonical"] = bool(reoriented)

    geom["VoxelSizeMM"] = zooms
    if geom.get("SpacingBetweenSlices") is None and len(zooms) >= 3:
        geom["SpacingBetweenSlices"] = zooms[2]
    if geom.get("SliceThickness") is None and len(zooms) >= 3:
        geom["SliceThickness"] = zooms[2]
    if (
        geom.get("SliceGap") is None
        and geom.get("SliceThickness") is not None
        and geom.get("SpacingBetweenSlices") is not None
    ):
        gap = float(geom["SpacingBetweenSlices"]) - float(geom["SliceThickness"])
        geom["SliceGap"] = 0.0 if abs(gap) < 1e-4 else round(gap, 6)

    pix["SavedDtype"] = str(raw_dtype)
    try:
        scaled = data_for_save if has_scaling else data_for_save.astype(np.float32)
        pix["MinPixelValue"] = round(float(np.nanmin(scaled)), 6)
        pix["MaxPixelValue"] = round(float(np.nanmax(scaled)), 6)
    except Exception:
        pass

    meta = _sync_top_level_aliases(meta)

    if embed_extension:
        apply_standard_header_fields(hdr, meta, set_window=True)
        embed_metadata_in_header(hdr, meta)

        hdr.set_data_dtype(raw_dtype)
        hdr.set_slope_inter(None, None)
        new_img = nib.Nifti1Image(data_for_save, affine, hdr)
        new_img.set_data_dtype(raw_dtype)
        nib.save(new_img, dst_path)
    elif dst_path != nifti_path:
        shutil.copy2(nifti_path, dst_path)

    if save_sidecar and meta:
        write_sidecar_json(dst_path, meta)

    return dst_path, meta


def save_nifti_with_metadata(
    data,
    affine,
    header,
    output_path,
    metadata=None,
    save_sidecar=None,
    source_path=None,
    tool_name=None,
    history_details=None,
    target_dtype=None,
):
    """
    Unified safe NIfTI writer for ImPrep modules.

    - Clones header cleanly (never mutating caller's header in-place).
    - Synchronizes datatype & resets stale slope/intercept to prevent data truncation.
    - Preserves any existing NIfTI Header Extension (and companion .json sidecar)
      from header or source_path, updating VoxelSizeMM / SavedDtype / ProcessingHistory.
    """
    arr = np.asarray(data)
    aff = np.array(affine, dtype=np.float64) if affine is not None else np.eye(4)

    if header is not None and isinstance(header, nib.Nifti1Header):
        hdr = header.copy()
    else:
        hdr = nib.Nifti1Header()

    meta = dict(metadata) if isinstance(metadata, dict) else None
    has_existing_sidecar = False
    if meta is None:
        meta = read_metadata_from_header(hdr)
    if source_path:
        sidecar = read_sidecar_json(source_path)
        if sidecar is not None:
            has_existing_sidecar = True
            if meta is None:
                meta = sidecar

    disk_dtype = np.dtype(target_dtype) if target_dtype is not None else arr.dtype
    hdr.set_data_dtype(disk_dtype)
    try:
        hdr.set_slope_inter(None, None)
    except Exception:
        pass
    try:
        hdr.set_data_shape(arr.shape)
    except Exception:
        pass
    try:
        sp_unit, t_unit = hdr.get_xyzt_units()
        if sp_unit in (None, "unknown", ""):
            hdr.set_xyzt_units("mm", t_unit if t_unit not in (None, "unknown", "") else "unknown")
    except Exception:
        try:
            hdr.set_xyzt_units("mm")
        except Exception:
            pass

    new_zooms = [round(float(x), 6) for x in np.linalg.norm(aff[:3, :3], axis=0)]
    if len(arr.shape) >= 3:
        try:
            hdr.set_zooms(tuple(new_zooms[: len(arr.shape)]))
        except Exception:
            pass
    try:
        hdr.set_sform(aff, code=1)
        hdr.set_qform(aff, code=1)
    except Exception:
        pass

    if meta is not None:
        meta = _sync_top_level_aliases(dict(meta))
        geom = meta.setdefault("Geometry", {})
        pix = meta.setdefault("PixelInformation", {})

        prev_voxel = geom.get("VoxelSizeMM")
        spacing_changed = (
            prev_voxel is not None
            and len(prev_voxel) >= 3
            and any(abs(float(prev_voxel[i]) - new_zooms[i]) > 1e-3 for i in range(3))
        )

        if spacing_changed and "OriginalVoxelSizeMM" not in geom:
            geom["OriginalVoxelSizeMM"] = prev_voxel
            if geom.get("SliceThickness") is not None:
                geom["OriginalSliceThickness"] = geom["SliceThickness"]
            if geom.get("SliceGap") is not None:
                geom["OriginalSliceGap"] = geom["SliceGap"]
            geom["SliceThickness"] = new_zooms[2]
            geom["SpacingBetweenSlices"] = new_zooms[2]
            geom["SliceGap"] = 0.0
            geom["SliceGapMethod"] = f"Resampled ({tool_name or 'ImPrep'})"

        geom["VoxelSizeMM"] = new_zooms
        geom["NiftiVoxelSizeMM"] = new_zooms
        geom["NiftiShape"] = [int(s) for s in arr.shape]
        try:
            geom["NiftiOrientation"] = "".join(nib.aff2axcodes(aff))
        except Exception:
            pass

        pix["SavedDtype"] = str(disk_dtype)
        try:
            pix["MinPixelValue"] = round(float(np.nanmin(arr)), 6)
            pix["MaxPixelValue"] = round(float(np.nanmax(arr)), 6)
        except Exception:
            pass

        if tool_name:
            hist = meta.setdefault("ProcessingHistory", [])
            entry = {
                "Tool": tool_name,
                "Timestamp": _utc_now_iso(),
                "OutputShape": [int(s) for s in arr.shape],
                "OutputVoxelSizeMM": new_zooms,
                "OutputDtype": str(disk_dtype),
            }
            if history_details:
                entry["Details"] = _to_json_safe(history_details)
            hist.append(entry)

        meta = _sync_top_level_aliases(meta)
        apply_standard_header_fields(hdr, meta, set_window=False)
        embed_metadata_in_header(hdr, meta)

    img = nib.Nifti1Image(arr, aff, hdr)
    img.set_data_dtype(disk_dtype)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    nib.save(img, output_path)

    should_write_sidecar = save_sidecar if save_sidecar is not None else has_existing_sidecar
    if should_write_sidecar and meta is not None:
        write_sidecar_json(output_path, meta)

    return img.header, meta


def inspect_nifti_header(header, affine=None, filepath=None, dataobj_slope=None, dataobj_inter=None):
    """
    Build a structured inspection report from a NIfTI header (plus optional
    affine, dataobj slope/inter, and filepath for companion .json sidecar lookup).
    """
    nh_info = {}
    if header is not None:
        try:
            zooms = [round(float(z), 6) for z in header.get_zooms()]
        except Exception:
            zooms = []
        try:
            shape = [int(s) for s in header.get_data_shape()]
        except Exception:
            shape = []
        try:
            dtype_str = str(header.get_data_dtype())
        except Exception:
            dtype_str = "unknown"
        try:
            bitpix = int(header["bitpix"]) if isinstance(header, nib.Nifti1Header) else None
        except Exception:
            bitpix = None
        try:
            slope, inter = header.get_slope_inter()
        except Exception:
            slope, inter = None, None
        if slope is None and dataobj_slope is not None:
            slope = dataobj_slope
        if inter is None and dataobj_inter is not None:
            inter = dataobj_inter
        try:
            sp_unit, t_unit = header.get_xyzt_units()
        except Exception:
            sp_unit, t_unit = "unknown", "unknown"
        try:
            descrip = bytes(header["descrip"]).decode("ascii", errors="ignore").strip("\x00").strip()
        except Exception:
            descrip = ""
        try:
            cal_min = float(header["cal_min"])
            cal_max = float(header["cal_max"])
        except Exception:
            cal_min, cal_max = None, None
        try:
            qcode = int(header["qform_code"])
            scode = int(header["sform_code"])
        except Exception:
            qcode, scode = None, None
        try:
            ext_count = len(header.extensions) if hasattr(header, "extensions") else 0
        except Exception:
            ext_count = 0

        nh_info = {
            "shape": shape,
            "zooms": zooms,
            "datatype": dtype_str,
            "bitpix": bitpix,
            "scl_slope": _safe_float(slope),
            "scl_inter": _safe_float(inter),
            "spatial_unit": sp_unit,
            "temporal_unit": t_unit,
            "cal_min": cal_min,
            "cal_max": cal_max,
            "descrip": descrip,
            "qform_code": qcode,
            "sform_code": scode,
            "extension_count": ext_count,
        }

    if affine is not None:
        try:
            nh_info["orientation"] = "".join(nib.aff2axcodes(affine))
        except Exception:
            nh_info["orientation"] = "Unknown"

    embedded = read_metadata_from_header(header)
    sidecar = read_sidecar_json(filepath) if filepath else None
    active_meta = embedded or sidecar

    return {
        "filepath": filepath,
        "sidecar_path": get_sidecar_path(filepath) if (filepath and sidecar is not None) else None,
        "has_embedded_extension": embedded is not None,
        "has_sidecar_json": sidecar is not None,
        "nifti_header": nh_info,
        "embedded_metadata": embedded,
        "sidecar_metadata": sidecar,
        "active_metadata": active_meta,
    }


def inspect_nifti_file(filepath):
    """Load a NIfTI file (lazy header load) and return its full metadata inspection report."""
    nii = nib.load(filepath)
    return inspect_nifti_header(
        nii.header,
        affine=nii.affine,
        filepath=filepath,
        dataobj_slope=getattr(nii.dataobj, "slope", None),
        dataobj_inter=getattr(nii.dataobj, "inter", None),
    )
