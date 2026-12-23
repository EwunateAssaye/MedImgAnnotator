"""
Isolated TotalSegmentator plugin backend for MedImgAnnotator.

Manages 1-click isolated installation inside `MedImgAnnotator_Plugins/TotalSegmentator/.venv`,
automatic NVIDIA CUDA / Apple MPS / CPU backend detection, runnable single & batch queue
plugin script scaffolding, live task-structure inspection, license key configuration,
cancellable multi-label / single-organ inference, and anatomical label map extraction.
"""

from medimg_annotator import imports as _imp
from medimg_annotator.imports import (
    json,
    os,
    re,
    shutil,
    subprocess,
    sys,
    tempfile,
    threading,
)

from medimg_annotator.core import plugin_runner as pr

TOTALSEG_FOLDER_NAME = "TotalSegmentator"
TOTALSEG_ENTRY_NAME = "run_totalsegmentator.py"
TOTALSEG_LABELS_FILENAME = "totalseg_labels.json"

# PyTorch wheel index URLs for Windows/Linux CUDA acceleration
PYTORCH_INDEX_URLS = {
    "cuda124": "https://download.pytorch.org/whl/cu124",
    "cuda121": "https://download.pytorch.org/whl/cu121",
    "cpu": "https://download.pytorch.org/whl/cpu",
}

COMPUTE_INSTALL_MODES = (
    ("auto", "Auto (Recommended — GPU if available)"),
    ("cuda124", "NVIDIA GPU (CUDA 12.4)"),
    ("cuda121", "NVIDIA GPU (CUDA 12.1)"),
    ("cpu", "CPU Only (Smaller download)"),
)

# Curated catalog of official TotalSegmentator tasks (matching MITK Workbench UX)
TOTALSEGMENTATOR_TASKS = (
    ("total", "total — CT: 117 anatomical structures (organs, bones, muscles, vessels)"),
    ("total_mr", "total_mr — MRI: 50 anatomical structures"),
    ("body", "body — CT: Body trunk & extremities"),
    ("body_mr", "body_mr — MRI: Body trunk & extremities"),
    ("lung_vessels", "lung_vessels — CT: Lung vessels & trachea/airways"),
    ("liver_vessels", "liver_vessels — CT: Liver vessels & tumors"),
    ("vertebrae_body", "vertebrae_body — CT: Vertebral bodies"),
    ("pleural_pericard_effusion", "pleural_pericard_effusion — CT: Pleural & pericardial effusion"),
    ("cerebral_bleed", "cerebral_bleed — CT: Intracerebral hemorrhage"),
    ("hip_implant", "hip_implant — CT: Hip implant"),
    ("head_glands_cavities", "head_glands_cavities — CT: Head glands & cavities"),
    ("head_muscles", "head_muscles — CT: Head muscles"),
    ("headneck_bones_vessels", "headneck_bones_vessels — CT: Head & neck bones/vessels"),
    ("headneck_muscles", "headneck_muscles — CT: Head & neck muscles"),
    ("abdominal_muscles", "abdominal_muscles — CT: Abdominal muscles"),
    ("heartchambers_highres", "heartchambers_highres — CT: Heart chambers high-res (license)"),
    ("appendicular_bones", "appendicular_bones — CT: Appendicular bones (license)"),
    ("tissue_types", "tissue_types — CT: Subcutaneous/torso fat & muscle (license)"),
    ("tissue_types_mr", "tissue_types_mr — MRI: Fat & skeletal muscle (license)"),
    ("brain_structures", "brain_structures — CT: Brain structures (license)"),
    ("craniofacial_structures", "craniofacial_structures — CT: Craniofacial structures (license)"),
    ("teeth", "teeth — CT: Teeth segmentation (license)"),
)

ROI_PRESETS = {
    "Liver Only": "liver",
    "Kidneys": "kidney_right kidney_left",
    "Abdomen": "liver spleen kidney_right kidney_left stomach pancreas gallbladder",
    "Thorax": "heart aorta lung_left lung_right",
    "Pelvis": "urinary_bladder prostate sacrum hip_left hip_right femur_left femur_right",
}

# Built-in fallback class maps used only before TotalSegmentator is probed or offline
_FALLBACK_CLASS_MAPS = {
    "total_mr": {
        1: "spleen", 2: "kidney_right", 3: "kidney_left", 4: "gallbladder", 5: "liver",
        6: "stomach", 7: "pancreas", 8: "adrenal_gland_right", 9: "adrenal_gland_left", 10: "lung_left",
        11: "lung_right", 12: "esophagus", 13: "small_bowel", 14: "duodenum", 15: "colon",
        16: "urinary_bladder", 17: "prostate", 18: "sacrum", 19: "vertebrae", 20: "intervertebral_discs",
        21: "spinal_cord", 22: "heart", 23: "aorta", 24: "inferior_vena_cava", 25: "portal_vein_and_splenic_vein",
        26: "iliac_artery_left", 27: "iliac_artery_right", 28: "iliac_vena_left", 29: "iliac_vena_right",
        30: "humerus_left", 31: "humerus_right", 32: "scapula_left", 33: "scapula_right",
        34: "clavicula_left", 35: "clavicula_right", 36: "femur_left", 37: "femur_right",
        38: "hip_left", 39: "hip_right", 40: "gluteus_maximus_left", 41: "gluteus_maximus_right",
        42: "gluteus_medius_left", 43: "gluteus_medius_right", 44: "gluteus_minimus_left",
        45: "gluteus_minimus_right", 46: "autochthon_left", 47: "autochthon_right",
        48: "iliopsoas_left", 49: "iliopsoas_right", 50: "brain",
    },
    "total": {
        1: "spleen", 2: "kidney_right", 3: "kidney_left", 4: "gallbladder", 5: "liver",
        6: "stomach", 7: "pancreas", 8: "adrenal_gland_right", 9: "adrenal_gland_left",
        10: "lung_upper_lobe_left", 11: "lung_lower_lobe_left", 12: "lung_upper_lobe_right",
        13: "lung_middle_lobe_right", 14: "lung_lower_lobe_right", 15: "esophagus",
        16: "trachea", 17: "thyroid_gland", 18: "small_bowel", 19: "duodenum", 20: "colon",
        21: "urinary_bladder", 22: "prostate", 51: "heart", 52: "aorta", 90: "brain",
    },
}

_TASK_STRUCTURES_CACHE = {}


class ProcessController:
    """Thread-safe subprocess lifecycle controller supporting clean cancellation."""

    def __init__(self):
        self._lock = threading.Lock()
        self.cancel_event = threading.Event()
        self._proc = None

    def attach(self, proc):
        with self._lock:
            self._proc = proc
            already_cancelled = self.cancel_event.is_set()
        if already_cancelled:
            self._terminate_proc(proc)

    def detach(self):
        with self._lock:
            self._proc = None

    def is_cancelled(self):
        return self.cancel_event.is_set()

    def cancel(self):
        self.cancel_event.set()
        with self._lock:
            proc = self._proc
        if proc is not None:
            self._terminate_proc(proc)

    @staticmethod
    def _terminate_proc(proc):
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    creationflags=pr._no_window_flags(),
                    timeout=5,
                    check=False,
                )
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _natural_sort_key(text):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(text))]


def list_nifti_files_in_folder(folder_path):
    """Return naturally sorted list of full paths to all .nii and .nii.gz files inside folder_path."""
    if not folder_path or not os.path.isdir(folder_path):
        return []
    found = []
    try:
        for fname in os.listdir(folder_path):
            if fname.startswith("."):
                continue
            low = fname.lower()
            if not low.endswith((".nii", ".nii.gz")):
                continue
            full = os.path.join(folder_path, fname)
            if os.path.isfile(full):
                found.append(full)
    except Exception:
        return []
    found.sort(key=lambda p: _natural_sort_key(os.path.basename(p)))
    return found


def resolve_batch_output_dir(input_dir, output_dir, task_id="total"):
    """
    Ensure batch output masks never overwrite the original input scans.
    If output_dir is blank or identical to input_dir, route to a dedicated subfolder.
    """
    abs_in = os.path.abspath(input_dir) if input_dir else ""
    safe_task = re.sub(r"[^A-Za-z0-9_-]+", "_", parse_task_name(task_id)) or "total"
    if not output_dir or not output_dir.strip():
        return os.path.join(abs_in, f"totalseg_{safe_task}_masks") if abs_in else os.path.abspath("totalseg_masks")
    abs_out = os.path.abspath(output_dir.strip())
    if abs_in and os.path.normcase(abs_out) == os.path.normcase(abs_in):
        return os.path.join(abs_out, f"totalseg_{safe_task}_masks")
    return abs_out


def get_totalseg_plugin_root(plugin_dir=None):
    """Return the dedicated isolated folder for TotalSegmentator inside the plugins directory."""
    base = plugin_dir or pr.get_plugin_dir()
    return os.path.join(os.path.abspath(base), TOTALSEG_FOLDER_NAME)


def get_totalseg_entry_script(plugin_dir=None):
    """Return path to the runnable TotalSegmentator plugin entrypoint script."""
    return os.path.join(get_totalseg_plugin_root(plugin_dir), TOTALSEG_ENTRY_NAME)


def is_totalseg_plugin_path(target_path, plugin_dir=None):
    """Return True if target_path belongs to the managed TotalSegmentator plugin folder."""
    if not target_path:
        return False
    ts_root = get_totalseg_plugin_root(plugin_dir)
    return pr._is_within_dir(target_path, ts_root)


def detect_compute_backend():
    """
    Detect available acceleration hardware (NVIDIA CUDA GPU, Apple MPS, or CPU)
    without importing PyTorch in the main workstation process.
    """
    info = {
        "has_nvidia_gpu": False,
        "gpu_name": "",
        "driver_version": "",
        "is_apple_silicon": sys.platform == "darwin" and "arm" in (os.uname().machine.lower() if hasattr(os, "uname") else ""),
        "recommended_install_mode": "cpu",
        "recommended_device": "cpu",
        "summary": "CPU",
    }

    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and os.name == "nt":
        for cand in (
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ):
            if os.path.isfile(cand):
                nvidia_smi = cand
                break

    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=pr._no_window_flags(),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                gpu_name = parts[0] if parts else "NVIDIA GPU"
                driver_ver = parts[1] if len(parts) > 1 else ""
                info["has_nvidia_gpu"] = True
                info["gpu_name"] = gpu_name
                info["driver_version"] = driver_ver
                info["recommended_install_mode"] = "cuda124"
                info["recommended_device"] = "gpu"
                info["summary"] = f"CUDA GPU ({gpu_name})"
                return info
        except Exception:
            pass

    if info["is_apple_silicon"]:
        info["recommended_install_mode"] = "auto"
        info["recommended_device"] = "mps"
        info["summary"] = "Apple Silicon (MPS)"
        return info

    return info


def parse_task_name(task_display_or_id):
    """Extract canonical TotalSegmentator task identifier from display label or raw input."""
    raw = (task_display_or_id or "").strip()
    if not raw:
        return "total"
    if "—" in raw:
        raw = raw.split("—", 1)[0].strip()
    elif " - " in raw:
        raw = raw.split(" - ", 1)[0].strip()
    return raw.split()[0].strip() if raw else "total"


def parse_roi_subset(roi_text):
    """Parse space- or comma-separated ROI names into a clean deduplicated list (or None if blank)."""
    if not roi_text or not roi_text.strip():
        return None
    tokens = []
    seen = set()
    for tok in re.split(r"[\s,;]+", roi_text.strip()):
        t = tok.strip()
        if t and t not in seen:
            seen.add(t)
            tokens.append(t)
    return tokens if tokens else None


def get_task_structures(task_name, plugin_dir=None, use_cache=True):
    """
    Query the installed TotalSegmentator environment for all `(label_id, structure_name)` pairs
    belonging to `task_name`, using persistent cache in `.plugin_cache.json` for instant UI load.
    """
    task_id = parse_task_name(task_name)
    ts_root = get_totalseg_plugin_root(plugin_dir)
    venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=plugin_dir)
    cache_key = (venv_py or "", task_id)
    if use_cache and cache_key in _TASK_STRUCTURES_CACHE:
        return list(_TASK_STRUCTURES_CACHE[cache_key])

    if use_cache and venv_py:
        doc = pr.read_plugin_cache_doc(plugin_dir)
        disk_tasks = doc.get("totalseg_tasks") if isinstance(doc.get("totalseg_tasks"), dict) else {}
        cached_list = disk_tasks.get(task_id)
        if isinstance(cached_list, list) and cached_list:
            items = [(int(pair[0]), str(pair[1])) for pair in cached_list if isinstance(pair, (list, tuple)) and len(pair) == 2]
            if items:
                _TASK_STRUCTURES_CACHE[cache_key] = list(items)
                return items

    items = []
    if venv_py and pr.is_valid_python(venv_py):
        probe_code = (
            "import json, sys\n"
            "task = sys.argv[1]\n"
            "res = {}\n"
            "try:\n"
            "    from totalsegmentator.map_to_binary import class_map\n"
            "    raw = class_map.get(task) or {}\n"
            "    res = {str(int(k)): str(v) for k, v in raw.items()}\n"
            "except Exception:\n"
            "    pass\n"
            "if not res:\n"
            "    try:\n"
            "        from totalsegmentator.registry import get_task_classes\n"
            "        raw = get_task_classes(task) or {}\n"
            "        if isinstance(raw, dict):\n"
            "            res = {str(int(k)): str(v) for k, v in raw.items()}\n"
            "    except Exception:\n"
            "        pass\n"
            "print(json.dumps(res))\n"
        )
        try:
            proc = subprocess.run(
                [venv_py, "-c", probe_code, task_id],
                cwd=ts_root if os.path.isdir(ts_root) else None,
                env=pr.build_clean_plugin_env(),
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=pr._no_window_flags(),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                items = sorted(((int(k), str(v)) for k, v in data.items()), key=lambda kv: kv[0])
                if items:
                    doc = pr.read_plugin_cache_doc(plugin_dir)
                    disk_tasks = doc.get("totalseg_tasks") if isinstance(doc.get("totalseg_tasks"), dict) else {}
                    disk_tasks[task_id] = [[int(k), str(v)] for k, v in items]
                    pr.write_plugin_cache_section(plugin_dir, "totalseg_tasks", disk_tasks)
        except Exception:
            items = []

    if not items and task_id in _FALLBACK_CLASS_MAPS:
        items = sorted(_FALLBACK_CLASS_MAPS[task_id].items(), key=lambda kv: kv[0])

    if items:
        _TASK_STRUCTURES_CACHE[cache_key] = list(items)
    return items


def load_labels_json(json_path):
    """Load an integer-keyed `{label_id: organ_name}` mapping from a labels JSON file."""
    mapping = {}
    if not json_path or not os.path.isfile(json_path):
        return mapping
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for k, v in raw.items():
            try:
                mapping[int(k)] = str(v)
            except Exception:
                pass
    except Exception:
        pass
    return mapping


def _build_runner_script_source():
    """Return standalone Python plugin entrypoint supporting single-file and persistent batch queues."""
    return r'''#!/usr/bin/env python3
"""
MedImgAnnotator TotalSegmentator Plugin Runner (Single + Batch Queue).

Executed inside the isolated TotalSegmentator plugin virtual environment (.venv).
Keeps PyTorch & CUDA loaded across an entire batch queue for maximum throughput,
supports native `roi_subset` (for total/total_mr) plus automatic post-filtering for
all other tasks, and optional binary (0/1) export for single-structure masks.
"""

import argparse
import gc
import inspect
import json
import multiprocessing
import os
import sys


def _get_task_class_map(task_name):
    """Query TotalSegmentator's own class map for integer label ID -> organ name."""
    mapping = {}
    try:
        from totalsegmentator.map_to_binary import class_map

        raw = class_map.get(task_name) or {}
        for k, v in raw.items():
            try:
                mapping[int(k)] = str(v)
            except Exception:
                pass
    except Exception:
        pass

    if not mapping:
        try:
            from totalsegmentator.registry import get_task_classes

            raw = get_task_classes(task_name) or {}
            if isinstance(raw, dict):
                for k, v in raw.items():
                    try:
                        mapping[int(k)] = str(v)
                    except Exception:
                        pass
        except Exception:
            pass
    return mapping


def _postprocess_mask(out_path, selected_ids, binarize_single):
    """Optionally filter mask to selected_ids and/or binarize a single selected structure to label 1."""
    if not selected_ids and not binarize_single:
        return
    import nibabel as nib
    import numpy as np

    img = nib.load(out_path)
    data = np.asanyarray(img.dataobj)
    orig_dtype = data.dtype
    modified = False

    if selected_ids:
        keep_mask = np.isin(data, list(selected_ids))
        filtered = np.where(keep_mask, data, 0)
        if not np.array_equal(filtered, data):
            data = filtered
            modified = True

    if binarize_single and selected_ids and len(selected_ids) == 1:
        data = (data > 0).astype(np.uint8)
        orig_dtype = np.uint8
        modified = True

    if modified:
        hdr = img.header.copy()
        try:
            hdr.set_data_dtype(orig_dtype)
            hdr.set_slope_inter(None, None)
        except Exception:
            pass
        nib.save(nib.Nifti1Image(data.astype(orig_dtype), img.affine, hdr), out_path)


def _run_one(totalseg_fn, sig, in_path, out_path, args, req_device, class_map_int):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rois = [r.strip() for r in (args.roi_subset or []) if r and r.strip()]

    # Resolve selected label IDs from class map for post-filtering / single-organ binarization
    name_to_id = {v.lower(): k for k, v in class_map_int.items()}
    selected_ids = []
    for r in rois:
        if r.lower() in name_to_id:
            selected_ids.append(name_to_id[r.lower()])

    # TotalSegmentator natively supports roi_subset only on task names starting with 'total'
    use_native_roi = bool(rois) and args.task.startswith("total")
    if rois and not use_native_roi:
        print(
            f"[TotalSegmentator] Task '{args.task}' does not support native roi_subset; "
            f"will post-filter output to: {', '.join(rois)}",
            flush=True,
        )

    kwargs = {
        "input": in_path,
        "output": out_path,
        "ml": True,
        "task": args.task,
        "fast": bool(args.fast),
    }
    optional_map = {
        "device": req_device,
        "roi_subset": rois if use_native_roi else None,
        "force_split": bool(args.force_split),
        "license_number": args.license.strip() if args.license and args.license.strip() else None,
        "quiet": False,
        "verbose": False,
    }
    for k, v in optional_map.items():
        if k in sig.parameters and v is not None:
            kwargs[k] = v

    totalseg_fn(**kwargs)

    # Apply post-filter (for non-total tasks or strict ROI subset) and optional single-ROI binarization
    need_filter = bool(selected_ids) and (not use_native_roi or args.binarize_single)
    if need_filter or (args.binarize_single and len(selected_ids) == 1):
        _postprocess_mask(out_path, selected_ids if selected_ids else None, bool(args.binarize_single))


def _write_labels_json(labels_json_path, class_map_int, rois, binarize_single):
    out_map = {}
    if rois:
        name_to_id = {v.lower(): (k, v) for k, v in class_map_int.items()}
        matched = [name_to_id[r.lower()] for r in rois if r.lower() in name_to_id]
        if binarize_single and len(matched) == 1:
            out_map["1"] = matched[0][1]
        elif matched:
            for lid, lname in matched:
                out_map[str(lid)] = lname
        elif binarize_single and len(rois) == 1:
            out_map["1"] = rois[0]
    else:
        for lid, lname in sorted(class_map_int.items()):
            out_map[str(lid)] = lname

    try:
        os.makedirs(os.path.dirname(os.path.abspath(labels_json_path)), exist_ok=True)
        with open(labels_json_path, "w", encoding="utf-8") as f:
            json.dump(out_map, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"[Warning] Could not write label map JSON: {exc}", flush=True)


def main():
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="MedImgAnnotator TotalSegmentator Plugin")
    parser.add_argument("--input", "-i", default=os.environ.get("MIA_ACTIVE_IMAGE", ""), help="Input NIfTI image path")
    parser.add_argument("--output", "-o", default="", help="Output multi-label NIfTI path (.nii.gz)")
    parser.add_argument("--batch-manifest", default="", help="JSON file listing [{input, output}, ...] queue")
    parser.add_argument("--skip-existing", action="store_true", help="Skip batch items whose output mask already exists")
    parser.add_argument("--task", "-t", default="total", help="TotalSegmentator task name")
    parser.add_argument("--fast", action="store_true", help="Use fast 3mm model")
    parser.add_argument("--force-split", action="store_true", help="Split large volumes into chunks for low VRAM")
    parser.add_argument("--binarize-single", action="store_true", help="Save single selected ROI as binary (0/1) mask")
    parser.add_argument("--device", default="auto", help="Compute device: auto, gpu, cpu, mps")
    parser.add_argument("--roi-subset", nargs="*", default=None, help="Optional subset of ROI structure names")
    parser.add_argument("--license", default="", help="Optional TotalSegmentator license key")
    parser.add_argument("--labels-json", default="", help="Optional path to write label ID -> name JSON")
    args = parser.parse_args()

    import torch
    from totalsegmentator.python_api import totalsegmentator

    req_device = (args.device or "auto").strip().lower()
    if req_device in ("", "auto"):
        if torch.cuda.is_available():
            req_device = "gpu"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            req_device = "mps"
        else:
            req_device = "cpu"
    elif req_device.startswith("gpu") and not torch.cuda.is_available():
        print("[Notice] CUDA GPU requested but not available in PyTorch; falling back to CPU.", flush=True)
        req_device = "cpu"

    sig = inspect.signature(totalsegmentator)
    class_map_int = _get_task_class_map(args.task)
    rois = [r.strip() for r in (args.roi_subset or []) if r and r.strip()]

    # ---------------- Batch Queue Mode ----------------
    if args.batch_manifest:
        if not os.path.isfile(args.batch_manifest):
            print(f"[Error] Batch manifest not found: {args.batch_manifest}", flush=True)
            sys.exit(2)
        with open(args.batch_manifest, "r", encoding="utf-8") as f:
            items = json.load(f)

        total = len(items)
        print(f"@@BATCH_START {total}", flush=True)
        print(
            f"[TotalSegmentator Batch] Queued {total} volume(s) | Task={args.task} | Fast={args.fast} "
            f"| Split={args.force_split} | Device={req_device}",
            flush=True,
        )
        if rois:
            print(f"[TotalSegmentator Batch] Selected structure(s): {', '.join(rois)}", flush=True)

        succeeded = 0
        skipped = 0
        failed = 0

        for idx, item in enumerate(items, start=1):
            in_p = item["input"]
            out_p = item["output"]
            fname = os.path.basename(in_p)

            if args.skip_existing and os.path.isfile(out_p) and os.path.getsize(out_p) > 0:
                skipped += 1
                print(f"@@ITEM_SKIP {idx} {total} {fname}", flush=True)
                print(f"[{idx}/{total}] Skipping (already exists): {fname}", flush=True)
                continue

            print(f"@@ITEM_START {idx} {total} {fname}", flush=True)
            print(f"\n[{idx}/{total}] Segmenting: {fname}", flush=True)
            try:
                _run_one(totalsegmentator, sig, in_p, out_p, args, req_device, class_map_int)
                if os.path.isfile(out_p):
                    succeeded += 1
                    print(f"@@ITEM_DONE {idx} {total} {fname}", flush=True)
                    print(f"[{idx}/{total}] Saved mask: {out_p}", flush=True)
                else:
                    failed += 1
                    print(f"@@ITEM_ERROR {idx} {total} {fname} Output file was not created", flush=True)
            except Exception as exc:
                failed += 1
                err_line = str(exc).replace("\r", " ").replace("\n", " ")[:240]
                print(f"@@ITEM_ERROR {idx} {total} {fname} {err_line}", flush=True)
                print(f"[Error] [{idx}/{total}] Failed on {fname}: {exc}", flush=True)
            finally:
                gc.collect()
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        if args.labels_json:
            _write_labels_json(args.labels_json, class_map_int, rois, bool(args.binarize_single))

        print(f"@@BATCH_DONE {succeeded} {skipped} {failed} {total}", flush=True)
        print(
            f"\n[TotalSegmentator Batch] Finished: {succeeded} predicted, {skipped} skipped, {failed} failed (total {total}).",
            flush=True,
        )
        if succeeded == 0 and skipped == 0 and total > 0:
            sys.exit(1)
        return

    # ---------------- Single File Mode ----------------
    if not args.input or not os.path.isfile(args.input):
        print(f"[Error] Input volume not found: {args.input}", flush=True)
        sys.exit(2)

    out_path = args.output
    if not out_path:
        out_dir = os.environ.get("MIA_OUTPUT_DIR") or os.path.dirname(os.path.abspath(args.input))
        base = os.path.basename(args.input)
        stem = base[:-7] if base.lower().endswith(".nii.gz") else os.path.splitext(base)[0]
        out_path = os.path.join(out_dir, f"{stem}_totalseg_{args.task}.nii.gz")

    print(f"[TotalSegmentator] Input:  {args.input}", flush=True)
    print(f"[TotalSegmentator] Output: {out_path}", flush=True)
    print(
        f"[TotalSegmentator] Task={args.task} | Fast={args.fast} | Split={args.force_split} | Device={req_device}",
        flush=True,
    )
    if rois:
        print(f"[TotalSegmentator] Selected structure(s): {', '.join(rois)}", flush=True)

    _run_one(totalsegmentator, sig, args.input, out_path, args, req_device, class_map_int)

    labels_json_path = args.labels_json
    if not labels_json_path:
        stem = out_path[:-7] if out_path.lower().endswith(".nii.gz") else os.path.splitext(out_path)[0]
        labels_json_path = f"{stem}_labels.json"
    _write_labels_json(labels_json_path, class_map_int, rois, bool(args.binarize_single))

    print(f"[TotalSegmentator] Completed successfully: {out_path}", flush=True)


if __name__ == "__main__":
    main()
'''


def write_totalseg_plugin_scaffold(plugin_dir=None):
    """
    Create or update the isolated plugin folder `MedImgAnnotator_Plugins/TotalSegmentator`
    with `plugin.json`, `requirements.txt`, and `run_totalsegmentator.py` (preserving `.venv`).
    """
    ts_root = get_totalseg_plugin_root(plugin_dir)
    os.makedirs(ts_root, exist_ok=True)

    manifest_path = os.path.join(ts_root, "plugin.json")
    manifest = {
        "id": "totalsegmentator",
        "name": "TotalSegmentator",
        "description": "AI multi-organ 3D CT/MRI segmentation plugin (isolated .venv)",
        "entry": TOTALSEG_ENTRY_NAME,
        "builtin_dialog": "totalsegmentator",
        "dependencies": ["TotalSegmentator"],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    req_path = os.path.join(ts_root, "requirements.txt")
    with open(req_path, "w", encoding="utf-8") as f:
        f.write("TotalSegmentator\n")

    entry_path = os.path.join(ts_root, TOTALSEG_ENTRY_NAME)
    with open(entry_path, "w", encoding="utf-8") as f:
        f.write(_build_runner_script_source())

    return {
        "plugin_root": ts_root,
        "manifest_path": manifest_path,
        "requirements_path": req_path,
        "entry_path": entry_path,
    }


def _stream_cancellable(cmd, cwd, env, on_output=None, controller=None):
    """Run subprocess with live stdout/stderr streaming and clean cancellation support."""
    if controller is not None and controller.is_cancelled():
        return -1, "Operation cancelled by user."

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=pr._no_window_flags(),
    )
    if controller is not None:
        controller.attach(proc)

    tail_lines = []
    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                if controller is not None and controller.is_cancelled():
                    break
                line = raw_line.rstrip("\r\n")
                tail_lines.append(line)
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
                if on_output:
                    on_output(line)
        ret = proc.wait()
    finally:
        if controller is not None:
            controller.detach()

    if controller is not None and controller.is_cancelled():
        return -1, "Operation cancelled by user."
    return ret, "\n".join(tail_lines[-25:])


def get_cached_totalseg_status(plugin_dir=None):
    """
    Fast filesystem-validated cache lookup for TotalSegmentator status (zero subprocesses).
    Returns the cached status dict if valid for the current `.venv` state, or None on cache miss.
    """
    ts_root = get_totalseg_plugin_root(plugin_dir)
    entry_script = get_totalseg_entry_script(plugin_dir)
    venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=plugin_dir)

    doc = pr.read_plugin_cache_doc(plugin_dir)
    cached = doc.get("totalsegmentator")
    if not isinstance(cached, dict):
        return None

    cached_venv = cached.get("venv_python") or None
    cur_venv_norm = os.path.normcase(os.path.abspath(venv_py)) if venv_py else None
    cached_venv_norm = os.path.normcase(os.path.abspath(cached_venv)) if cached_venv else None
    if cur_venv_norm != cached_venv_norm:
        return None

    result = dict(cached)
    result["plugin_root"] = ts_root
    result["entry_script"] = entry_script
    result["venv_python"] = venv_py
    result["scaffold_present"] = os.path.isfile(entry_script)
    if not venv_py:
        result["installed"] = False
    return result


def get_totalseg_status(plugin_dir=None, use_cache=True):
    """
    Inspect installation status of the isolated TotalSegmentator plugin without touching the main app.
    Uses persistent `.plugin_cache.json` by default so Plugin Manager opens instantaneously without
    importing PyTorch/TotalSegmentator on every launch; pass `use_cache=False` to force a live probe.
    """
    if use_cache:
        cached = get_cached_totalseg_status(plugin_dir)
        if cached is not None:
            return cached

    ts_root = get_totalseg_plugin_root(plugin_dir)
    entry_script = get_totalseg_entry_script(plugin_dir)
    venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=plugin_dir)
    hardware = detect_compute_backend()

    status = {
        "installed": False,
        "scaffold_present": os.path.isfile(entry_script),
        "plugin_root": ts_root,
        "entry_script": entry_script,
        "venv_python": venv_py,
        "version": "",
        "torch_version": "",
        "cuda_available": False,
        "mps_available": False,
        "gpu_name": hardware.get("gpu_name", ""),
        "hardware": hardware,
        "error": None,
    }

    if not venv_py or not pr.is_valid_python(venv_py):
        pr.write_plugin_cache_section(plugin_dir, "totalsegmentator", status)
        return status

    probe_code = (
        "import importlib.metadata as md, json\n"
        "res = {'ts_ok': False, 'ts_ver': '', 'torch_ver': '', 'cuda': False, 'mps': False, 'gpu_name': ''}\n"
        "try:\n"
        "    import totalsegmentator\n"
        "    res['ts_ok'] = True\n"
        "    try:\n"
        "        res['ts_ver'] = md.version('TotalSegmentator')\n"
        "    except Exception:\n"
        "        res['ts_ver'] = getattr(totalsegmentator, '__version__', '')\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    import torch\n"
        "    res['torch_ver'] = getattr(torch, '__version__', '')\n"
        "    res['cuda'] = bool(torch.cuda.is_available())\n"
        "    if res['cuda']:\n"
        "        res['gpu_name'] = torch.cuda.get_device_name(0)\n"
        "    res['mps'] = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(res))\n"
    )
    try:
        proc = subprocess.run(
            [venv_py, "-c", probe_code],
            env=pr.build_clean_plugin_env(),
            capture_output=True,
            text=True,
            timeout=25,
            creationflags=pr._no_window_flags(),
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            status["installed"] = bool(data.get("ts_ok"))
            status["version"] = data.get("ts_ver") or ""
            status["torch_version"] = data.get("torch_ver") or ""
            status["cuda_available"] = bool(data.get("cuda"))
            status["mps_available"] = bool(data.get("mps"))
            if data.get("gpu_name"):
                status["gpu_name"] = data["gpu_name"]
        else:
            status["error"] = (proc.stderr or proc.stdout or "Probe failed").strip()
    except Exception as exc:
        status["error"] = str(exc)

    pr.write_plugin_cache_section(plugin_dir, "totalsegmentator", status)
    return status


def install_totalsegmentator(
    plugin_dir=None,
    compute_mode="auto",
    base_python=None,
    on_output=None,
    controller=None,
):
    """
    1-click MITK-style installation of TotalSegmentator into its own isolated plugin folder
    and dedicated virtual environment (`MedImgAnnotator_Plugins/TotalSegmentator/.venv`).

    Returns (success: bool, message: str, status_dict: dict).
    """
    def _log(msg):
        if on_output:
            on_output(msg)

    scaffold = write_totalseg_plugin_scaffold(plugin_dir)
    ts_root = scaffold["plugin_root"]
    _log(f"[Setup] Plugin folder prepared: {ts_root}")

    if controller is not None and controller.is_cancelled():
        return False, "Installation cancelled.", get_totalseg_status(plugin_dir)

    venv_py, created, env_msg = pr.ensure_plugin_venv(ts_root, base_python=base_python, on_output=_log)
    if not venv_py:
        return False, env_msg, get_totalseg_status(plugin_dir)

    clean_env = pr.build_clean_plugin_env()
    hw = detect_compute_backend()

    mode = (compute_mode or "auto").strip().lower()
    if mode == "auto":
        mode = hw["recommended_install_mode"]
        _log(f"[Hardware] Detected: {hw['summary']} -> install mode: {mode}")
    else:
        _log(f"[Hardware] Selected install mode: {mode}")

    _log("\n[1/3] Preparing pip inside isolated TotalSegmentator environment...")
    ret, tail = _stream_cancellable(
        [venv_py, "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check"],
        cwd=ts_root,
        env=clean_env,
        on_output=_log,
        controller=controller,
    )
    if controller is not None and controller.is_cancelled():
        return False, "Installation cancelled by user.", get_totalseg_status(plugin_dir)
    if ret != 0:
        _log(f"[Notice] pip upgrade exited {ret}; continuing with existing pip.")

    if mode in ("cuda124", "cuda121") and sys.platform != "darwin":
        idx_url = PYTORCH_INDEX_URLS[mode]
        _log(f"\n[2/3] Installing PyTorch with GPU acceleration ({mode}) from PyTorch official index...")
        ret, tail = _stream_cancellable(
            [
                venv_py,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "torch",
                "torchvision",
                "--index-url",
                idx_url,
            ],
            cwd=ts_root,
            env=clean_env,
            on_output=_log,
            controller=controller,
        )
        if controller is not None and controller.is_cancelled():
            return False, "Installation cancelled by user.", get_totalseg_status(plugin_dir)
        if ret != 0:
            _log(f"[Warning] CUDA PyTorch wheel ({mode}) failed (exit {ret}); falling back to standard PyTorch...")
            ret2, tail2 = _stream_cancellable(
                [venv_py, "-m", "pip", "install", "--disable-pip-version-check", "torch", "torchvision"],
                cwd=ts_root,
                env=clean_env,
                on_output=_log,
                controller=controller,
            )
            if controller is not None and controller.is_cancelled():
                return False, "Installation cancelled by user.", get_totalseg_status(plugin_dir)
            if ret2 != 0:
                return False, f"PyTorch installation failed (exit {ret2}).\n{tail2}", get_totalseg_status(plugin_dir)
    elif mode == "cpu" and sys.platform != "darwin":
        _log("\n[2/3] Installing CPU-only PyTorch...")
        ret, tail = _stream_cancellable(
            [
                venv_py,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "torch",
                "torchvision",
                "--index-url",
                PYTORCH_INDEX_URLS["cpu"],
            ],
            cwd=ts_root,
            env=clean_env,
            on_output=_log,
            controller=controller,
        )
        if controller is not None and controller.is_cancelled():
            return False, "Installation cancelled by user.", get_totalseg_status(plugin_dir)
        if ret != 0:
            return False, f"CPU PyTorch installation failed (exit {ret}).\n{tail}", get_totalseg_status(plugin_dir)
    else:
        _log("\n[2/3] Installing standard PyTorch for this platform...")
        ret, tail = _stream_cancellable(
            [venv_py, "-m", "pip", "install", "--disable-pip-version-check", "torch", "torchvision"],
            cwd=ts_root,
            env=clean_env,
            on_output=_log,
            controller=controller,
        )
        if controller is not None and controller.is_cancelled():
            return False, "Installation cancelled by user.", get_totalseg_status(plugin_dir)
        if ret != 0:
            return False, f"PyTorch installation failed (exit {ret}).\n{tail}", get_totalseg_status(plugin_dir)

    _log("\n[3/3] Installing TotalSegmentator into isolated plugin environment...")
    ret, tail = _stream_cancellable(
        [venv_py, "-m", "pip", "install", "--upgrade", "--disable-pip-version-check", "TotalSegmentator"],
        cwd=ts_root,
        env=clean_env,
        on_output=_log,
        controller=controller,
    )
    if controller is not None and controller.is_cancelled():
        return False, "Installation cancelled by user.", get_totalseg_status(plugin_dir)
    if ret != 0:
        return False, f"TotalSegmentator installation failed (exit {ret}).\n{tail}", get_totalseg_status(plugin_dir)

    _log("\n[Verify] Checking TotalSegmentator & PyTorch inside isolated environment...")
    status = get_totalseg_status(plugin_dir, use_cache=False)
    if not status["installed"]:
        return (
            False,
            f"TotalSegmentator did not import cleanly after installation.\n{status.get('error') or ''}",
            status,
        )

    accel = "CUDA GPU" if status["cuda_available"] else ("Apple MPS" if status["mps_available"] else "CPU")
    _log(
        f"[Done] TotalSegmentator {status['version']} ready in isolated .venv "
        f"(PyTorch {status['torch_version']} • {accel})."
    )
    return True, f"TotalSegmentator {status['version']} installed successfully ({accel}).", status


def set_totalseg_license(license_key, plugin_dir=None, on_output=None):
    """Save a TotalSegmentator license key using the isolated plugin environment."""
    key = (license_key or "").strip()
    if not key:
        return False, "Please enter a non-empty license key."
    ts_root = get_totalseg_plugin_root(plugin_dir)
    venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=plugin_dir)
    if not venv_py:
        return False, "TotalSegmentator is not installed yet."

    code = (
        "import sys\n"
        "from totalsegmentator.config import set_license_number\n"
        "set_license_number(sys.argv[1])\n"
        "print('License saved successfully.')\n"
    )
    ret, tail = _stream_cancellable(
        [venv_py, "-c", code, key],
        cwd=ts_root,
        env=pr.build_clean_plugin_env(),
        on_output=on_output,
    )
    if ret == 0:
        return True, "TotalSegmentator license key saved."
    return False, f"Failed to set license key:\n{tail}"


def uninstall_totalsegmentator(plugin_dir=None):
    """Remove the isolated TotalSegmentator plugin folder and its .venv without affecting the main app."""
    ts_root = get_totalseg_plugin_root(plugin_dir)
    removed = False
    if os.path.isdir(ts_root):
        shutil.rmtree(ts_root)
        removed = True
    _TASK_STRUCTURES_CACHE.clear()
    pr.write_plugin_cache_section(plugin_dir, "totalsegmentator", None)
    pr.write_plugin_cache_section(plugin_dir, "totalseg_tasks", {})
    return removed


def export_volume_to_temp_nifti(vol_data, affine, header, prefix="mia_totalseg_"):
    """Write an in-memory 3D volume to a temporary .nii.gz file for TotalSegmentator input."""
    nib = _imp.nib
    np = _imp.np
    if nib is None:
        raise ImportError("nibabel is required to export a volume to NIfTI for TotalSegmentator.")
    tmp_dir = tempfile.mkdtemp(prefix=prefix)
    out_path = os.path.join(tmp_dir, "input_volume.nii.gz")
    aff = np.copy(affine) if affine is not None else np.eye(4)
    hdr = header.copy() if (header is not None and hasattr(header, "copy")) else nib.Nifti1Header()
    arr = np.asarray(vol_data, dtype=np.float32)
    try:
        hdr.set_data_dtype(np.float32)
        hdr.set_slope_inter(None, None)
    except Exception:
        pass
    nib.save(nib.Nifti1Image(arr, aff, hdr), out_path)
    return tmp_dir, out_path


def run_totalsegmentator_inference(
    input_path,
    output_path,
    task="total",
    fast=False,
    force_split=False,
    binarize_single=False,
    device="auto",
    roi_subset=None,
    license_key="",
    plugin_dir=None,
    on_output=None,
    controller=None,
):
    """
    Execute TotalSegmentator on a single volume inside its isolated `.venv`.
    Returns (success: bool, message: str, output_nifti_path: str, label_map: dict[int, str]).
    """
    # Always refresh runner script so existing installs automatically get latest capabilities
    scaffold = write_totalseg_plugin_scaffold(plugin_dir)
    ts_root = scaffold["plugin_root"]
    entry_script = scaffold["entry_path"]

    venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=plugin_dir)
    if not venv_py or not pr.is_valid_python(venv_py):
        return False, "TotalSegmentator isolated environment is not installed.", output_path, {}

    if not input_path or not os.path.isfile(input_path):
        return False, f"Input volume file not found:\n{input_path}", output_path, {}

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    stem = output_path[:-7] if output_path.lower().endswith(".nii.gz") else os.path.splitext(output_path)[0]
    labels_json_path = f"{stem}_labels.json"

    task_id = parse_task_name(task)
    cmd = [
        venv_py,
        entry_script,
        "--input",
        os.path.abspath(input_path),
        "--output",
        os.path.abspath(output_path),
        "--task",
        task_id,
        "--device",
        (device or "auto").strip().lower(),
        "--labels-json",
        labels_json_path,
    ]
    if fast:
        cmd.append("--fast")
    if force_split:
        cmd.append("--force-split")
    if binarize_single:
        cmd.append("--binarize-single")
    rois = parse_roi_subset(roi_subset) if isinstance(roi_subset, str) else (list(roi_subset) if roi_subset else None)
    if rois:
        cmd.append("--roi-subset")
        cmd.extend(rois)
    if license_key and license_key.strip():
        cmd.extend(["--license", license_key.strip()])

    clean_env = pr.build_clean_plugin_env({"MIA_ACTIVE_IMAGE": os.path.abspath(input_path)})
    ret, tail = _stream_cancellable(cmd, cwd=ts_root, env=clean_env, on_output=on_output, controller=controller)

    if controller is not None and controller.is_cancelled():
        return False, "Segmentation cancelled by user.", output_path, {}

    if ret != 0 or not os.path.isfile(output_path):
        return (
            False,
            f"TotalSegmentator failed (exit {ret}).\n\n{tail}",
            output_path,
            {},
        )

    label_map = load_labels_json(labels_json_path)
    return True, f"Segmentation completed: {os.path.basename(output_path)}", output_path, label_map


def run_totalsegmentator_batch(
    input_dir,
    output_dir,
    task="total",
    fast=False,
    force_split=False,
    binarize_single=False,
    skip_existing=True,
    device="auto",
    roi_subset=None,
    license_key="",
    plugin_dir=None,
    on_output=None,
    on_progress=None,
    controller=None,
):
    """
    Queue and segment all NIfTI (.nii / .nii.gz) volumes in `input_dir` sequentially inside
    a single persistent isolated `.venv` Python process, preserving exact 1-to-1 filenames
    in `output_dir` for seamless import into the main MedImgAnnotator window.

    Returns a structured result dictionary.
    """
    scaffold = write_totalseg_plugin_scaffold(plugin_dir)
    ts_root = scaffold["plugin_root"]
    entry_script = scaffold["entry_path"]
    task_id = parse_task_name(task)

    result = {
        "ok": False,
        "cancelled": False,
        "message": "",
        "input_dir": os.path.abspath(input_dir) if input_dir else "",
        "output_dir": "",
        "total": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed": 0,
        "failed_files": [],
        "label_map": {},
        "mask_files": [],
    }

    venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=plugin_dir)
    if not venv_py or not pr.is_valid_python(venv_py):
        result["message"] = "TotalSegmentator isolated environment is not installed."
        return result

    input_files = list_nifti_files_in_folder(input_dir)
    if not input_files:
        result["message"] = f"No NIfTI (.nii / .nii.gz) volumes found in:\n{input_dir}"
        return result

    resolved_out_dir = resolve_batch_output_dir(input_dir, output_dir, task_id=task_id)
    os.makedirs(resolved_out_dir, exist_ok=True)
    result["output_dir"] = resolved_out_dir
    result["total"] = len(input_files)

    manifest_items = [
        {
            "input": os.path.abspath(in_p),
            "output": os.path.join(resolved_out_dir, os.path.basename(in_p)),
        }
        for in_p in input_files
    ]
    labels_json_path = os.path.join(resolved_out_dir, TOTALSEG_LABELS_FILENAME)

    tmp_dir = tempfile.mkdtemp(prefix="mia_totalseg_batch_")
    manifest_path = os.path.join(tmp_dir, "batch_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_items, f, indent=2)

    cmd = [
        venv_py,
        entry_script,
        "--batch-manifest",
        manifest_path,
        "--task",
        task_id,
        "--device",
        (device or "auto").strip().lower(),
        "--labels-json",
        labels_json_path,
    ]
    if skip_existing:
        cmd.append("--skip-existing")
    if fast:
        cmd.append("--fast")
    if force_split:
        cmd.append("--force-split")
    if binarize_single:
        cmd.append("--binarize-single")
    rois = parse_roi_subset(roi_subset) if isinstance(roi_subset, str) else (list(roi_subset) if roi_subset else None)
    if rois:
        cmd.append("--roi-subset")
        cmd.extend(rois)
    if license_key and license_key.strip():
        cmd.extend(["--license", license_key.strip()])

    completed_count = {"n": 0}

    def _handle_line(line):
        if line.startswith("@@ITEM_START "):
            parts = line.split(" ", 3)
            if len(parts) >= 4 and on_progress:
                on_progress(int(parts[1]) - 1, int(parts[2]), parts[3], "running")
            return
        if line.startswith("@@ITEM_DONE "):
            parts = line.split(" ", 3)
            result["succeeded"] += 1
            completed_count["n"] += 1
            if len(parts) >= 4 and on_progress:
                on_progress(completed_count["n"], int(parts[2]), parts[3], "done")
            return
        if line.startswith("@@ITEM_SKIP "):
            parts = line.split(" ", 3)
            result["skipped"] += 1
            completed_count["n"] += 1
            if len(parts) >= 4 and on_progress:
                on_progress(completed_count["n"], int(parts[2]), parts[3], "skipped")
            return
        if line.startswith("@@ITEM_ERROR "):
            parts = line.split(" ", 4)
            result["failed"] += 1
            completed_count["n"] += 1
            fname = parts[3] if len(parts) >= 4 else "unknown"
            err_msg = parts[4] if len(parts) >= 5 else "error"
            result["failed_files"].append((fname, err_msg))
            if len(parts) >= 4 and on_progress:
                on_progress(completed_count["n"], int(parts[2]), fname, "error")
            return
        if line.startswith(("@@BATCH_START ", "@@BATCH_DONE ")):
            return
        if on_output:
            on_output(line)

    try:
        clean_env = pr.build_clean_plugin_env({"MIA_IMAGE_DIR": os.path.abspath(input_dir), "MIA_OUTPUT_DIR": resolved_out_dir})
        ret, tail = _stream_cancellable(cmd, cwd=ts_root, env=clean_env, on_output=_handle_line, controller=controller)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    result["mask_files"] = [
        item["output"] for item in manifest_items if os.path.isfile(item["output"]) and os.path.getsize(item["output"]) > 0
    ]
    result["label_map"] = load_labels_json(labels_json_path)

    if controller is not None and controller.is_cancelled():
        result["cancelled"] = True
        result["message"] = (
            f"Batch cancelled ({len(result['mask_files'])}/{result['total']} masks saved in {resolved_out_dir})."
        )
        return result

    if ret != 0 and not result["mask_files"]:
        result["message"] = f"TotalSegmentator batch failed (exit {ret}).\n\n{tail}"
        return result

    result["ok"] = len(result["mask_files"]) > 0
    summary_parts = [
        f"{result['succeeded']} predicted",
        f"{result['skipped']} skipped (existing)" if result["skipped"] else None,
        f"{result['failed']} failed" if result["failed"] else None,
    ]
    summary_txt = ", ".join(p for p in summary_parts if p)
    result["message"] = f"Batch finished ({summary_txt}) — {len(result['mask_files'])}/{result['total']} matched mask(s) ready."
    return result
