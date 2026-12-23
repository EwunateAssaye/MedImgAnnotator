"""
Backend engine for external plugin discovery, isolated per-plugin virtual environments,
multi-source dependency detection, safe archive extraction, and subprocess execution.
"""

from medimg_annotator.imports import json, os, re, shutil, subprocess, sys, tarfile, zipfile

SKIP_DIRS = {
    "_internal",
    "_shared_env",
    "venv",
    ".venv",
    ".env",
    "env",
    "site-packages",
    "__pycache__",
    ".git",
    ".vscode",
    ".pytest_cache",
    "lib",
    "lib64",
    "include",
    "scripts",
    "bin",
    "tcl",
    "tk",
    "weights",
    "models",
    "checkpoints",
    "data",
    "dataset",
    "logs",
    "assets",
    "__macosx",
}

SKIP_FILES = {"__init__.py", "setup.py", "conftest.py"}

# Map top-level Python import names to canonical PyPI distribution names.
_IMPORT_TO_PYPI = {
    "cv2": "opencv-python",
    "pil": "Pillow",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "yaml": "PyYAML",
    "bs4": "beautifulsoup4",
    "simpleitk": "SimpleITK",
    "sitk": "SimpleITK",
    "nib": "nibabel",
    "nibabel": "nibabel",
    "pydicom": "pydicom",
    "dicom2nifti": "dicom2nifti",
    "customtkinter": "customtkinter",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "crypto": "pycryptodome",
    "fitz": "PyMuPDF",
    "docx": "python-docx",
    "pptx": "python-pptx",
    "magic": "python-magic",
    "serial": "pyserial",
    "wx": "wxPython",
    "ants": "antspyx",
    "medpy": "MedPy",
    "nilearn": "nilearn",
    "torchio": "torchio",
    "monai": "monai",
    "nnunetv2": "nnunetv2",
    "totalsegmentator": "TotalSegmentator",
    "albumentations": "albumentations",
    "timm": "timm",
    "einops": "einops",
    "ultralytics": "ultralytics",
    "onnxruntime": "onnxruntime",
    "transformers": "transformers",
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "jax": "jax",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "openpyxl": "openpyxl",
    "tifffile": "tifffile",
    "imageio": "imageio",
    "tqdm": "tqdm",
    "requests": "requests",
    "httpx": "httpx",
    "fastapi": "fastapi",
    "gradio": "gradio",
    "streamlit": "streamlit",
    "itk": "itk",
    "vtk": "vtk",
    "open3d": "open3d",
    "trimesh": "trimesh",
    "h5py": "h5py",
    "zarr": "zarr",
}

# Reverse map from canonical PyPI distribution name -> primary importable module name.
_PYPI_TO_IMPORT = {
    "opencv-python": "cv2",
    "opencv-python-headless": "cv2",
    "opencv-contrib-python": "cv2",
    "pillow": "PIL",
    "scikit-image": "skimage",
    "scikit-learn": "sklearn",
    "pyyaml": "yaml",
    "beautifulsoup4": "bs4",
    "simpleitk": "SimpleITK",
    "python-dateutil": "dateutil",
    "python-dotenv": "dotenv",
    "pycryptodome": "Crypto",
    "pymupdf": "fitz",
    "python-docx": "docx",
    "python-pptx": "pptx",
    "python-magic": "magic",
    "pyserial": "serial",
    "wxpython": "wx",
    "antspyx": "ants",
    "medpy": "medpy",
    "totalsegmentator": "totalsegmentator",
}

_FALLBACK_STDLIB = frozenset(
    {
        "abc", "argparse", "array", "ast", "asyncio", "atexit", "base64", "bisect", "builtins",
        "calendar", "cmath", "cmd", "codecs", "collections", "colorsys", "concurrent", "configparser",
        "contextlib", "copy", "csv", "ctypes", "curses", "dataclasses", "datetime", "decimal",
        "difflib", "dis", "email", "enum", "errno", "faulthandler", "fcntl", "filecmp", "fileinput",
        "fnmatch", "fractions", "ftplib", "functools", "gc", "getopt", "getpass", "gettext", "glob",
        "graphlib", "gzip", "hashlib", "heapq", "hmac", "html", "http", "imaplib", "importlib",
        "inspect", "io", "ipaddress", "itertools", "json", "keyword", "linecache", "locale", "logging",
        "lzma", "mailbox", "marshal", "math", "mimetypes", "mmap", "multiprocessing", "netrc",
        "numbers", "operator", "optparse", "os", "pathlib", "pdb", "pickle", "pkgutil", "platform",
        "plistlib", "poplib", "posix", "posixpath", "pprint", "profile", "pstats", "pty", "pwd",
        "queue", "quopri", "random", "re", "readline", "reprlib", "resource", "rlcompleter", "runpy",
        "sched", "secrets", "select", "selectors", "shelve", "shlex", "shutil", "signal", "site",
        "smtplib", "socket", "socketserver", "sqlite3", "ssl", "stat", "statistics", "string",
        "stringprep", "struct", "subprocess", "sys", "sysconfig", "syslog", "tarfile", "tempfile",
        "termios", "textwrap", "threading", "time", "timeit", "tkinter", "token", "tokenize",
        "tomllib", "trace", "traceback", "tracemalloc", "tty", "turtle", "types", "typing",
        "unicodedata", "unittest", "urllib", "uuid", "venv", "warnings", "wave", "weakref",
        "webbrowser", "winreg", "winsound", "wsgiref", "xml", "xmlrpc", "zipapp", "zipfile",
        "zipimport", "zlib", "zoneinfo",
    }
)

_IGNORED_IMPORT_MODULES = frozenset(
    {
        "__future__",
        "medimg_annotator",
        "pkg_resources",
        "setuptools",
        "distutils",
        "pip",
        "wheel",
        "win32api",
        "win32con",
        "win32gui",
        "win32com",
        "pythoncom",
        "pywintypes",
    }
)


def _get_stdlib_modules():
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
    return stdlib if stdlib else set(_FALLBACK_STDLIB)


def _no_window_flags():
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def get_plugin_dir():
    """Return path to the workstation plugin directory and migrate legacy plugins if present."""
    plugin_dir = os.path.join(os.path.expanduser("~"), "MedImgAnnotator_Plugins")
    try:
        os.makedirs(plugin_dir, exist_ok=True)
    except Exception:
        pass

    old_dir = os.path.join(os.path.expanduser("~"), "MaskBoard_Plugins")
    if os.path.exists(old_dir) and os.path.isdir(old_dir):
        try:
            for item in os.listdir(old_dir):
                src_p = os.path.join(old_dir, item)
                dst_p = os.path.join(plugin_dir, item)
                if not os.path.exists(dst_p):
                    if os.path.isdir(src_p):
                        shutil.copytree(src_p, dst_p)
                    else:
                        shutil.copy2(src_p, dst_p)
        except Exception as mig_err:
            print(f"Migration note: {mig_err}")

    return plugin_dir


def is_valid_python(exe_path):
    """Validate that exe_path points to a real, non-stub Python interpreter executable."""
    if not exe_path or not isinstance(exe_path, str):
        return False
    if not os.path.isfile(exe_path):
        return False
    norm_lower = os.path.normpath(exe_path).lower()
    # Reject the 0-byte Windows Store alias stub in Microsoft\WindowsApps
    if "windowsapps" in norm_lower:
        return False
    name = os.path.basename(norm_lower)
    if "medimg" in name:
        return False
    if name not in ("python.exe", "pythonw.exe", "python", "python3.exe", "python3"):
        return False
    try:
        if os.path.getsize(exe_path) == 0:
            return False
    except Exception:
        return False
    return True


def _resolve_windows_py_launcher():
    """Ask the Windows 'py -3' launcher for an installed Python interpreter path when available."""
    if os.name != "nt":
        return None
    py_launcher = shutil.which("py.exe") or shutil.which("py")
    if not py_launcher:
        return None
    try:
        proc = subprocess.run(
            [py_launcher, "-3", "-c", "import sys; print(sys.executable)"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=_no_window_flags(),
            check=False,
        )
        if proc.returncode == 0:
            cand = proc.stdout.strip().splitlines()[-1].strip()
            if is_valid_python(cand):
                return os.path.abspath(cand)
    except Exception:
        pass
    return None


def find_python_interpreter(cached_exec=None):
    """Discover a suitable host Python interpreter across Windows, macOS, and Linux."""
    if cached_exec and is_valid_python(cached_exec):
        return os.path.abspath(cached_exec)

    candidates = []
    # When running from source/conda (unfrozen), prefer the active interpreter first
    if not getattr(sys, "frozen", False) and is_valid_python(sys.executable):
        candidates.append(sys.executable)

    for env_var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        env_root = os.environ.get(env_var)
        if env_root:
            candidates.extend(
                [
                    os.path.join(env_root, "python.exe"),
                    os.path.join(env_root, "Scripts", "python.exe"),
                    os.path.join(env_root, "bin", "python3"),
                    os.path.join(env_root, "bin", "python"),
                ]
            )

    home = os.path.expanduser("~")
    if os.name == "nt":
        candidates.extend(
            [
                os.path.join(home, "anaconda3", "python.exe"),
                os.path.join(home, "miniconda3", "python.exe"),
                os.path.join(home, "miniforge3", "python.exe"),
                os.path.join(home, "mambaforge", "python.exe"),
                os.path.join(home, "AppData", "Local", "anaconda3", "python.exe"),
                os.path.join(home, "AppData", "Local", "miniconda3", "python.exe"),
                os.path.join(home, "AppData", "Local", "miniforge3", "python.exe"),
                r"C:\ProgramData\anaconda3\python.exe",
                r"C:\ProgramData\miniconda3\python.exe",
            ]
        )
        appdata_python = os.path.join(home, "AppData", "Local", "Programs", "Python")
        if os.path.isdir(appdata_python):
            try:
                for folder in sorted(os.listdir(appdata_python), reverse=True):
                    candidates.append(os.path.join(appdata_python, folder, "python.exe"))
            except Exception:
                pass
        candidates.extend([shutil.which("python.exe"), shutil.which("python"), shutil.which("python3")])
    else:
        candidates.extend(
            [
                os.path.join(home, "anaconda3", "bin", "python"),
                os.path.join(home, "miniconda3", "bin", "python"),
                os.path.join(home, "miniforge3", "bin", "python"),
                "/opt/anaconda3/bin/python",
                "/opt/miniconda3/bin/python",
                "/opt/homebrew/bin/python3",
                "/usr/local/bin/python3",
                shutil.which("python3"),
                shutil.which("python"),
            ]
        )

    for path in candidates:
        if path and is_valid_python(path):
            return os.path.abspath(path)

    launcher_py = _resolve_windows_py_launcher()
    if launcher_py:
        return launcher_py

    return None


def get_venv_python_path(venv_dir):
    """Return the Python executable inside a virtual environment directory, or None."""
    if not venv_dir or not os.path.isdir(venv_dir):
        return None
    for rel in (
        os.path.join("Scripts", "python.exe"),
        os.path.join("bin", "python3"),
        os.path.join("bin", "python"),
    ):
        cand = os.path.join(venv_dir, rel)
        if is_valid_python(cand):
            return os.path.abspath(cand)
    return None


def _is_within_dir(path, root_dir):
    try:
        p_norm = os.path.normcase(os.path.abspath(path))
        r_norm = os.path.normcase(os.path.abspath(root_dir))
        return os.path.commonpath([p_norm, r_norm]) == r_norm
    except Exception:
        return False


def get_plugin_root_dir(target_path, plugin_dir=None):
    """Resolve the dedicated top-level folder owning target_path inside plugin_dir."""
    if not target_path:
        return plugin_dir or get_plugin_dir()
    abs_target = os.path.abspath(target_path)
    base_dir = abs_target if os.path.isdir(abs_target) else os.path.dirname(abs_target)
    if plugin_dir:
        abs_plugin_dir = os.path.abspath(plugin_dir)
        if _is_within_dir(base_dir, abs_plugin_dir):
            rel = os.path.relpath(base_dir, abs_plugin_dir)
            if rel and rel != ".":
                top_folder = rel.split(os.sep)[0]
                cand = os.path.join(abs_plugin_dir, top_folder)
                if os.path.isdir(cand):
                    return cand
    return base_dir


def find_plugin_venv_python(target_path, plugin_dir=None):
    """Locate a plugin-local virtual environment interpreter (in script dir or plugin root)."""
    if not target_path:
        return None
    abs_target = os.path.abspath(target_path)
    start_dir = abs_target if os.path.isdir(abs_target) else os.path.dirname(abs_target)
    root_dir = get_plugin_root_dir(abs_target, plugin_dir=plugin_dir)

    search_dirs = []
    cur = start_dir
    for _ in range(4):
        if cur and cur not in search_dirs:
            search_dirs.append(cur)
        if os.path.normcase(cur) == os.path.normcase(root_dir):
            break
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        if plugin_dir and not _is_within_dir(parent, plugin_dir):
            break
        cur = parent

    for folder in search_dirs:
        for venv_name in (".venv", "venv", "env"):
            py = get_venv_python_path(os.path.join(folder, venv_name))
            if py:
                return py
    return None


def has_plugin_venv(target_path, plugin_dir=None):
    """Return True if the plugin already has a local isolated virtual environment."""
    return find_plugin_venv_python(target_path, plugin_dir=plugin_dir) is not None


def get_plugin_interpreter(target_path, default_interpreter=None, plugin_dir=None):
    """Prefer a plugin-local isolated venv, then shared isolated plugins env, then host Python."""
    venv_py = find_plugin_venv_python(target_path, plugin_dir=plugin_dir)
    if venv_py:
        return venv_py
    if plugin_dir:
        shared_py = get_venv_python_path(os.path.join(plugin_dir, "_shared_env", ".venv"))
        if shared_py:
            return shared_py
    if default_interpreter and is_valid_python(default_interpreter):
        return os.path.abspath(default_interpreter)
    return find_python_interpreter() or "python"


def build_clean_plugin_env(context_vars=None):
    """Build a sanitized environment dict with UTF-8 I/O and optional MIA_* workstation context."""
    clean_env = os.environ.copy()
    for var in (
        "PYTHONHOME",
        "PYTHONPATH",
        "_MEIPASS",
        "_MEIPASS2",
        "TCL_LIBRARY",
        "TK_LIBRARY",
        "VIRTUAL_ENV",
    ):
        clean_env.pop(var, None)

    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        try:
            meipass = os.path.normcase(os.path.abspath(getattr(sys, "_MEIPASS")))
            cleaned_paths = [
                p
                for p in clean_env.get("PATH", "").split(os.pathsep)
                if p and os.path.normcase(os.path.abspath(p)) != meipass
            ]
            clean_env["PATH"] = os.pathsep.join(cleaned_paths)
        except Exception:
            pass

    clean_env["PYTHONIOENCODING"] = "utf-8"
    clean_env["PYTHONUNBUFFERED"] = "1"
    if context_vars:
        clean_env.update({k: str(v) for k, v in context_vars.items() if v is not None})
    return clean_env


def _stream_process(cmd, cwd, env, on_output=None):
    """Run a subprocess, streaming merged stdout/stderr lines to on_output, returning exit code."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_no_window_flags(),
    )
    output_lines = []
    if proc.stdout is not None:
        for line in proc.stdout:
            text = line.rstrip("\r\n")
            output_lines.append(text)
            if on_output:
                on_output(text)
    ret = proc.wait()
    return ret, "\n".join(output_lines[-25:])


def ensure_plugin_venv(plugin_root, base_python=None, on_output=None):
    """
    Create (or reuse) an isolated `.venv` inside `plugin_root` so plugin packages never
    interfere with the main MedImgAnnotator installation or other plugins.
    Returns (venv_python_path, created_bool, status_message).
    """
    plugin_root = os.path.abspath(plugin_root)
    existing = find_plugin_venv_python(plugin_root)
    if existing:
        if on_output:
            on_output(f"[Env] Reusing isolated environment: {existing}")
        return existing, False, "Using existing isolated plugin environment."

    host_py = base_python if (base_python and is_valid_python(base_python)) else find_python_interpreter()
    if not host_py or not is_valid_python(host_py):
        msg = (
            "No system Python 3 interpreter was found to create an isolated plugin environment. "
            "Please install Python 3.9+ (or Anaconda/Miniconda) and try again."
        )
        if on_output:
            on_output(f"[Error] {msg}")
        return None, False, msg

    venv_dir = os.path.join(plugin_root, ".venv")
    os.makedirs(plugin_root, exist_ok=True)
    clean_env = build_clean_plugin_env()

    if on_output:
        on_output(f"[Env] Creating isolated virtual environment at:\n      {venv_dir}")
        on_output(f"[Env] Base interpreter: {host_py}")

    ret, tail = _stream_process([host_py, "-m", "venv", venv_dir], cwd=plugin_root, env=clean_env, on_output=on_output)
    venv_py = get_venv_python_path(venv_dir)
    if ret != 0 or not venv_py:
        # Clean up broken partial venv folder if creation failed
        shutil.rmtree(venv_dir, ignore_errors=True)
        return None, False, f"Failed to create plugin virtual environment (exit {ret}).\n{tail}"

    # Verify pip exists inside the newly created venv; bootstrap with ensurepip if absent
    pip_check = subprocess.run(
        [venv_py, "-m", "pip", "--version"],
        cwd=plugin_root,
        env=clean_env,
        capture_output=True,
        text=True,
        creationflags=_no_window_flags(),
        check=False,
    )
    if pip_check.returncode != 0:
        if on_output:
            on_output("[Env] Bootstrapping pip inside plugin environment...")
        _stream_process([venv_py, "-m", "ensurepip", "--upgrade"], cwd=plugin_root, env=clean_env, on_output=on_output)

    if on_output:
        on_output(f"[Env] Isolated environment ready: {venv_py}")
    return venv_py, True, "Created isolated plugin virtual environment."


def _canonical_pkg_name(spec):
    """Extract normalized PyPI distribution name from a PEP 508 requirement string."""
    s = spec.strip()
    if not s or s.startswith("#") or s.startswith("-"):
        return ""
    # Handle PEP 508 direct URL: pkg @ https://...
    if " @ " in s:
        s = s.split(" @ ", 1)[0].strip()
    elif "://" in s or s.startswith("git+"):
        m_egg = re.search(r"[#&]egg=([A-Za-z0-9._-]+)", s)
        return m_egg.group(1).lower().replace("_", "-") if m_egg else ""
    s = s.split(";", 1)[0].strip()
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", s)
    if not m:
        return ""
    return re.sub(r"[-_.]+", "-", m.group(1)).lower()


def _parse_requirements_file(req_path, visited=None):
    """Parse package specs and pip options from a requirements.txt file (handling -r includes)."""
    if visited is None:
        visited = set()
    abs_req = os.path.abspath(req_path)
    if abs_req in visited or not os.path.isfile(abs_req):
        return [], []
    visited.add(abs_req)

    specs = []
    options = []
    base_dir = os.path.dirname(abs_req)
    try:
        with open(abs_req, "r", encoding="utf-8-sig", errors="replace") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                # Strip inline comments preceded by whitespace
                line = re.sub(r"\s+#.*$", "", line).strip()
                if not line:
                    continue
                if line.startswith(("-r ", "--requirement ")):
                    inc = line.split(None, 1)[1].strip().strip("\"'")
                    inc_path = inc if os.path.isabs(inc) else os.path.join(base_dir, inc)
                    sub_specs, sub_opts = _parse_requirements_file(inc_path, visited)
                    specs.extend(sub_specs)
                    options.extend(sub_opts)
                elif line.startswith(("--index-url", "--extra-index-url", "--find-links", "-f ", "-i ")):
                    options.extend(line.split())
                elif line.startswith("-"):
                    continue
                else:
                    specs.append(line)
    except Exception:
        pass
    return specs, options


def _parse_manifest_dependencies(plugin_root):
    """Extract dependencies declared in plugin.json / metadata.json / manifest.json or pyproject.toml."""
    specs = []
    if not plugin_root or not os.path.isdir(plugin_root):
        return specs

    for mf in ("plugin.json", "metadata.json", "manifest.json"):
        mf_path = os.path.join(plugin_root, mf)
        if os.path.isfile(mf_path):
            try:
                with open(mf_path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                deps = data.get("dependencies") or data.get("requirements") or []
                if isinstance(deps, str):
                    deps = [d.strip() for d in deps.split(",") if d.strip()]
                if isinstance(deps, list):
                    for item in deps:
                        if isinstance(item, str) and item.strip():
                            specs.append(item.strip())
            except Exception:
                pass
            break

    pyproject = os.path.join(plugin_root, "pyproject.toml")
    if os.path.isfile(pyproject):
        try:
            with open(pyproject, "r", encoding="utf-8-sig", errors="replace") as f:
                content = f.read()
            m_proj = re.search(r"(?ms)^\[project\](.*?)(?=^\[|\Z)", content)
            if m_proj:
                m_deps = re.search(r"(?ms)^\s*dependencies\s*=\s*\[(.*?)\]", m_proj.group(1))
                if m_deps:
                    for item in re.findall(r'["\']([^"\']+)["\']', m_deps.group(1)):
                        if item.strip():
                            specs.append(item.strip())
        except Exception:
            pass
    return specs


def _collect_local_module_names(plugin_root):
    """Return lowercase names of local .py files and subpackages inside plugin_root."""
    local_names = set()
    if os.path.isfile(plugin_root):
        local_names.add(os.path.splitext(os.path.basename(plugin_root))[0].lower())
        return local_names
    for root, dirs, files in os.walk(plugin_root):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith(".")]
        for d in dirs:
            local_names.add(d.lower())
        for fn in files:
            if fn.lower().endswith(".py"):
                local_names.add(os.path.splitext(fn)[0].lower())
    return local_names


def _extract_top_level_imports_from_source(source_text):
    """Extract top-level imported module names from Python source while skipping comments/docstrings."""
    found = set()
    in_triple = None
    for raw_line in source_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if in_triple is not None:
            if in_triple in line:
                in_triple = None
            continue
        if line.startswith("#"):
            continue
        if line.startswith(('"""', "'''")):
            delim = line[:3]
            if line.count(delim) < 2:
                in_triple = delim
            continue

        # Remove trailing inline comment
        code = line.split("#", 1)[0].strip()
        if not code:
            continue

        m_from = re.match(r"^from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\b", code)
        if m_from:
            found.add(m_from.group(1).split(".", 1)[0])
            continue

        m_imp = re.match(r"^import\s+(.+)$", code)
        if m_imp:
            for part in m_imp.group(1).split(","):
                tok = part.strip().split()[0] if part.strip() else ""
                if tok and re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", tok):
                    found.add(tok.split(".", 1)[0])
    return found


def scan_python_imports(plugin_root):
    """Infer third-party PyPI package names imported by Python files in plugin_root."""
    stdlib = {m.lower() for m in _get_stdlib_modules()}
    local_mods = _collect_local_module_names(plugin_root)
    raw_imports = set()

    py_files = []
    if os.path.isfile(plugin_root) and plugin_root.lower().endswith(".py"):
        py_files.append(plugin_root)
    elif os.path.isdir(plugin_root):
        for root, dirs, files in os.walk(plugin_root):
            dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith(".")]
            for fn in files:
                lower = fn.lower()
                if not lower.endswith(".py") or lower in SKIP_FILES or lower.startswith("test_") or lower.endswith("_test.py"):
                    continue
                py_files.append(os.path.join(root, fn))

    for py_path in py_files:
        try:
            with open(py_path, "r", encoding="utf-8-sig", errors="replace") as f:
                raw_imports.update(_extract_top_level_imports_from_source(f.read()))
        except Exception:
            continue

    inferred = []
    seen = set()
    for mod in sorted(raw_imports):
        low = mod.lower()
        if low.startswith("_") or low in stdlib or low in local_mods or low in _IGNORED_IMPORT_MODULES:
            continue
        pypi_name = _IMPORT_TO_PYPI.get(low, mod)
        canon = _canonical_pkg_name(pypi_name)
        if canon and canon not in seen:
            seen.add(canon)
            inferred.append(pypi_name)
    return inferred


def find_requirements_in_tree(search_dir):
    """Return path to the first requirements.txt inside search_dir (pruning venv/cache dirs), or None."""
    if not search_dir or not os.path.isdir(search_dir):
        return None
    for root_c, dirs_c, files_c in os.walk(search_dir):
        dirs_c[:] = [d for d in dirs_c if d.lower() not in SKIP_DIRS and not d.startswith(".")]
        for fn in files_c:
            if fn.lower() == "requirements.txt":
                return os.path.join(root_c, fn)
    return None


def find_all_requirements_in_tree(search_dir):
    """Return all requirements.txt paths inside search_dir (pruning venv/cache dirs)."""
    found = []
    if not search_dir or not os.path.isdir(search_dir):
        return found
    for root_c, dirs_c, files_c in os.walk(search_dir):
        dirs_c[:] = [d for d in dirs_c if d.lower() not in SKIP_DIRS and not d.startswith(".")]
        for fn in sorted(files_c):
            if fn.lower() == "requirements.txt":
                found.append(os.path.join(root_c, fn))
    return found


def detect_plugin_dependencies(target_path, plugin_dir=None):
    """
    Discover all dependencies for a plugin from requirements.txt, manifest/pyproject, and .py imports.
    Explicit specs take precedence over inferred imports so pinned versions are preserved.
    """
    abs_target = os.path.abspath(target_path)
    plugin_root = get_plugin_root_dir(abs_target, plugin_dir=plugin_dir) if os.path.isdir(abs_target) or plugin_dir else abs_target
    scan_root = plugin_root if os.path.isdir(plugin_root) else abs_target

    req_files = find_all_requirements_in_tree(scan_root) if os.path.isdir(scan_root) else []
    req_specs = []
    pip_options = []
    for rf in req_files:
        s_list, o_list = _parse_requirements_file(rf)
        req_specs.extend(s_list)
        pip_options.extend(o_list)

    manifest_specs = _parse_manifest_dependencies(scan_root) if os.path.isdir(scan_root) else []
    inferred_specs = scan_python_imports(scan_root)

    merged_specs = []
    seen_canon = set()
    for spec in req_specs + manifest_specs + inferred_specs:
        canon = _canonical_pkg_name(spec)
        if canon:
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
        merged_specs.append(spec)

    return {
        "plugin_root": plugin_root,
        "req_files": req_files,
        "req_specs": req_specs,
        "manifest_specs": manifest_specs,
        "inferred_specs": [s for s in inferred_specs if _canonical_pkg_name(s) not in {_canonical_pkg_name(x) for x in req_specs + manifest_specs}],
        "pip_specs": merged_specs,
        "pip_options": pip_options,
    }


def check_missing_packages(py_exec, specs):
    """
    Query `py_exec` in a single fast subprocess call to check which packages in `specs` are missing.
    Returns {'installed': [...], 'missing': [...], 'python': py_exec, 'error': str | None}.
    """
    if not specs:
        return {"installed": [], "missing": [], "python": py_exec, "error": None}
    if not py_exec or not is_valid_python(py_exec):
        return {"installed": [], "missing": list(specs), "python": py_exec, "error": "Python interpreter not found"}

    probe_items = []
    for spec in specs:
        canon = _canonical_pkg_name(spec)
        mod_guess = _PYPI_TO_IMPORT.get(canon, canon.replace("-", "_")) if canon else ""
        probe_items.append({"spec": spec, "dist": canon, "mod": mod_guess})

    probe_code = (
        "import importlib.metadata as md, importlib.util as iu, json, sys\n"
        "items = json.loads(sys.argv[1])\n"
        "installed, missing = [], []\n"
        "for it in items:\n"
        "    ok = False\n"
        "    d = it.get('dist') or ''\n"
        "    m = it.get('mod') or ''\n"
        "    if d:\n"
        "        for cand in (d, d.replace('-', '_')):\n"
        "            try:\n"
        "                md.distribution(cand)\n"
        "                ok = True\n"
        "                break\n"
        "            except Exception:\n"
        "                pass\n"
        "    if not ok and m:\n"
        "        try:\n"
        "            if iu.find_spec(m) is not None:\n"
        "                ok = True\n"
        "        except Exception:\n"
        "            pass\n"
        "    (installed if ok else missing).append(it['spec'])\n"
        "print(json.dumps({'installed': installed, 'missing': missing}))\n"
    )
    try:
        proc = subprocess.run(
            [py_exec, "-c", probe_code, json.dumps(probe_items)],
            env=build_clean_plugin_env(),
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=_no_window_flags(),
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return {
                "installed": data.get("installed", []),
                "missing": data.get("missing", []),
                "python": py_exec,
                "error": None,
            }
        return {"installed": [], "missing": list(specs), "python": py_exec, "error": proc.stderr.strip() or "Probe failed"}
    except Exception as exc:
        return {"installed": [], "missing": list(specs), "python": py_exec, "error": str(exc)}


def install_plugin_dependencies(
    plugin_root,
    specs=None,
    req_files=None,
    pip_options=None,
    base_python=None,
    use_isolated_venv=True,
    on_output=None,
):
    """
    Create an isolated `.venv` inside `plugin_root` (when use_isolated_venv=True) and install
    all required packages via pip, streaming live log output to `on_output`.
    Returns (success: bool, message: str, python_exec: str | None).
    """
    plugin_root = os.path.abspath(plugin_root)
    if use_isolated_venv:
        py_exec, _, env_msg = ensure_plugin_venv(plugin_root, base_python=base_python, on_output=on_output)
        if not py_exec:
            return False, env_msg, None
    else:
        py_exec = base_python if (base_python and is_valid_python(base_python)) else find_python_interpreter()
        if not py_exec or not is_valid_python(py_exec):
            return False, "No valid Python interpreter found.", None

    clean_env = build_clean_plugin_env()
    opts = list(pip_options or [])
    req_list = [rf for rf in (req_files or []) if rf and os.path.isfile(rf)]
    spec_list = [s.strip() for s in (specs or []) if s and s.strip()]

    # Install from requirements.txt files first (honors exact pins, index URLs, etc.)
    installed_canon = set()
    for rf in req_list:
        if on_output:
            on_output(f"\n[Pip] Installing from {os.path.basename(rf)}...")
        cmd = [py_exec, "-m", "pip", "install", "--disable-pip-version-check", "-r", rf]
        ret, tail = _stream_process(cmd, cwd=os.path.dirname(rf), env=clean_env, on_output=on_output)
        if ret != 0:
            return False, f"pip install -r {os.path.basename(rf)} failed (exit {ret}).\n{tail}", py_exec
        rf_specs, _ = _parse_requirements_file(rf)
        for rs in rf_specs:
            c = _canonical_pkg_name(rs)
            if c:
                installed_canon.add(c)

    # Install any remaining specs (from plugin.json, pyproject.toml, inferred imports, or manual input)
    extra_specs = []
    for s in spec_list:
        c = _canonical_pkg_name(s)
        if c and c in installed_canon:
            continue
        extra_specs.append(s)

    if extra_specs:
        if on_output:
            on_output(f"\n[Pip] Installing packages: {', '.join(extra_specs)}")
        cmd = [py_exec, "-m", "pip", "install", "--disable-pip-version-check"] + opts + extra_specs
        ret, tail = _stream_process(cmd, cwd=plugin_root, env=clean_env, on_output=on_output)
        if ret != 0:
            return False, f"pip install failed (exit {ret}).\n{tail}", py_exec

    if on_output:
        on_output("\n[Done] Plugin environment and dependencies are ready.")
    return True, "Plugin environment and dependencies installed successfully.", py_exec


def launch_pip_install(pkg_or_req, py_exec, cwd):
    """Spawn pip install in an isolated terminal/process for a package or requirements file."""
    clean_env = build_clean_plugin_env()
    target_str = pkg_or_req.strip()
    is_file = os.path.isfile(target_str) or target_str.lower().endswith(".txt")

    if is_file:
        banner = f"Installing dependencies from {os.path.basename(target_str)}"
        inner_cmd = f'echo {banner}... & "{py_exec}" -m pip install -r "{target_str}"'
    else:
        banner = f"Installing Python library: {target_str}"
        inner_cmd = f'echo {banner}... & "{py_exec}" -m pip install {target_str}'

    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP
        cmd_line = (
            f'cmd.exe /k "{inner_cmd} & echo. & '
            f'echo ==================================================== & '
            f'echo [Completed] Package installation routine finished. & '
            f'echo You can close this console window now. & '
            f'echo ===================================================="'
        )
        subprocess.Popen(cmd_line, cwd=cwd, env=clean_env, creationflags=creationflags, close_fds=True)
    else:
        if is_file:
            subprocess.Popen([py_exec, "-m", "pip", "install", "-r", target_str], cwd=cwd, env=clean_env, close_fds=True)
        else:
            subprocess.Popen([py_exec, "-m", "pip", "install"] + target_str.split(), cwd=cwd, env=clean_env, close_fds=True)


def launch_plugin_process(target_path, py_exec, context_vars=None):
    """Execute a runnable plugin script or binary with isolated workstation environment variables."""
    cwd = os.path.dirname(target_path)
    clean_env = build_clean_plugin_env(context_vars)
    lower_target = target_path.lower()

    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP
        if lower_target.endswith(".py"):
            cmd_line = f'cmd.exe /k ""{py_exec}" "{target_path}""'
            subprocess.Popen(cmd_line, cwd=cwd, env=clean_env, creationflags=creationflags, close_fds=True)
        elif lower_target.endswith((".bat", ".cmd")):
            cmd_line = f'cmd.exe /k ""{target_path}""'
            subprocess.Popen(cmd_line, cwd=cwd, env=clean_env, creationflags=creationflags, close_fds=True)
        else:
            subprocess.Popen([target_path], cwd=cwd, env=clean_env, creationflags=creationflags, close_fds=True)
    else:
        if lower_target.endswith(".py"):
            subprocess.Popen([py_exec, target_path], cwd=cwd, env=clean_env, close_fds=True)
        elif lower_target.endswith(".sh"):
            subprocess.Popen(["bash", target_path], cwd=cwd, env=clean_env, close_fds=True)
        else:
            subprocess.Popen([target_path], cwd=cwd, env=clean_env, close_fds=True)


def _file_has_main_guard(py_path):
    """Return True if a Python file defines an executable __main__ entrypoint."""
    try:
        with open(py_path, "r", encoding="utf-8-sig", errors="replace") as f:
            content = f.read()
        return bool(re.search(r'if\s+__name__\s*==\s*[\'"]__main__[\'"]\s*:', content))
    except Exception:
        return False


def scan_plugins(plugin_dir):
    """Walk plugin_dir up to 3 levels deep and return list of (name, full_path, rel_path)."""
    runnables = []
    if not plugin_dir or not os.path.isdir(plugin_dir):
        return runnables

    valid_exts = (".exe", ".py", ".bat", ".cmd") if os.name == "nt" else (".py", ".sh")

    for root, dirs, files in os.walk(plugin_dir):
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith("."))
        rel_root = os.path.relpath(root, plugin_dir)
        rel_parts = [] if rel_root == "." else rel_root.split(os.sep)
        if len(rel_parts) > 3:
            dirs.clear()
            continue

        manifest_entry = None
        for mf in ("plugin.json", "metadata.json", "manifest.json"):
            mf_path = os.path.join(root, mf)
            if os.path.isfile(mf_path):
                try:
                    with open(mf_path, "r", encoding="utf-8-sig") as f:
                        mdata = json.load(f)
                        manifest_entry = mdata.get("entry") or mdata.get("main")
                except Exception:
                    pass
                break

        if manifest_entry:
            entry_full = os.path.normpath(os.path.join(root, manifest_entry))
            if os.path.isfile(entry_full) and _is_within_dir(entry_full, plugin_dir):
                runnables.append((os.path.basename(entry_full), entry_full, os.path.relpath(entry_full, plugin_dir)))
                # A manifest-declared plugin root owns its subfolder; avoid listing internal helper modules
                dirs.clear()
                continue

        py_candidates = []
        other_candidates = []
        for file in sorted(files):
            lower = file.lower()
            if lower in SKIP_FILES or lower.startswith("test_") or lower.endswith("_test.py"):
                continue
            if not lower.endswith(valid_exts):
                continue
            full_path = os.path.join(root, file)
            if lower.endswith(".py"):
                py_candidates.append((file, full_path))
            else:
                other_candidates.append((file, full_path))

        # When a folder contains multiple .py modules without a manifest, prioritize real entrypoints
        if len(py_candidates) > 1 and rel_root != ".":
            entry_pys = [
                (fn, fp)
                for fn, fp in py_candidates
                if fn.lower() in ("main.py", "run.py", "app.py", "plugin.py") or _file_has_main_guard(fp)
            ]
            if entry_pys:
                py_candidates = entry_pys

        for file, full_path in other_candidates + py_candidates:
            runnables.append((file, full_path, os.path.relpath(full_path, plugin_dir)))

    return runnables


def _safe_extract_zip(zip_path, extract_target):
    """Extract zip archive safely, blocking Zip-Slip path traversal and skipping __MACOSX."""
    abs_target = os.path.abspath(extract_target)
    os.makedirs(abs_target, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        for member in zip_ref.infolist():
            name = member.filename
            if not name or name.startswith("__MACOSX/") or name == "__MACOSX":
                continue
            dest_path = os.path.abspath(os.path.join(abs_target, name))
            if not _is_within_dir(dest_path, abs_target):
                raise ValueError(f"Blocked unsafe path in zip archive: {name}")
            zip_ref.extract(member, abs_target)


def _safe_extract_tar(tar_path, extract_target):
    """Extract tar archive safely, blocking path traversal."""
    abs_target = os.path.abspath(extract_target)
    os.makedirs(abs_target, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tar_ref:
        for member in tar_ref.getmembers():
            if not member.name or member.name.startswith("__MACOSX"):
                continue
            dest_path = os.path.abspath(os.path.join(abs_target, member.name))
            if not _is_within_dir(dest_path, abs_target):
                raise ValueError(f"Blocked unsafe path in tar archive: {member.name}")
            if member.issym() or member.islnk():
                continue
            tar_ref.extract(member, abs_target)


def install_plugin(selected_file, plugin_dir):
    """
    Install a single plugin file or .zip/.tar.gz/.tgz archive into its own isolated subfolder
    inside `plugin_dir`, and return structured installation + dependency analysis metadata.
    """
    os.makedirs(plugin_dir, exist_ok=True)
    abs_src = os.path.normpath(os.path.abspath(selected_file))
    base_name = os.path.basename(abs_src)
    lower_name = base_name.lower()

    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(abs_src, "r") as zip_ref:
            namelist = [n for n in zip_ref.namelist() if n and not n.startswith("__MACOSX")]
            top_levels = {n.split("/")[0] for n in namelist if "/" in n}
            if len(top_levels) == 1:
                top_dir = next(iter(top_levels))
                all_under_top = all(n == top_dir or n.startswith(top_dir + "/") for n in namelist)
            else:
                top_dir = None
                all_under_top = False

        if all_under_top and top_dir:
            extract_target = plugin_dir
            installed_root = os.path.join(plugin_dir, top_dir)
        else:
            folder_name = os.path.splitext(base_name)[0]
            extract_target = os.path.join(plugin_dir, folder_name)
            installed_root = extract_target

        _safe_extract_zip(abs_src, extract_target)
    elif lower_name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(abs_src, "r:*") as tar_ref:
            names = [m.name.lstrip("./") for m in tar_ref.getmembers() if m.name and not m.name.startswith("__MACOSX")]
            top_levels = {n.split("/")[0] for n in names if "/" in n}
            if len(top_levels) == 1:
                top_dir = next(iter(top_levels))
                all_under_top = all(n == top_dir or n.startswith(top_dir + "/") for n in names)
            else:
                top_dir = None
                all_under_top = False

        if all_under_top and top_dir:
            extract_target = plugin_dir
            installed_root = os.path.join(plugin_dir, top_dir)
        else:
            folder_name = re.sub(r"\.(tar\.gz|tgz)$", "", base_name, flags=re.IGNORECASE)
            extract_target = os.path.join(plugin_dir, folder_name)
            installed_root = extract_target

        _safe_extract_tar(abs_src, extract_target)
    else:
        # Place standalone scripts/binaries in their own isolated subfolder so each can have its own .venv
        folder_name = os.path.splitext(base_name)[0] or "plugin"
        installed_root = os.path.join(plugin_dir, folder_name)
        os.makedirs(installed_root, exist_ok=True)
        target_dest = os.path.join(installed_root, base_name)
        if os.path.normcase(abs_src) != os.path.normcase(os.path.abspath(target_dest)):
            shutil.copy2(abs_src, target_dest)

    deps = detect_plugin_dependencies(installed_root, plugin_dir=plugin_dir)
    return {
        "installed_root": installed_root,
        "req_file": deps["req_files"][0] if deps["req_files"] else None,
        "deps": deps,
    }


def install_plugin_folder(selected_dir, plugin_dir):
    """
    Copy an existing plugin directory into `plugin_dir/<folder_name>` (skipping stale venvs/caches)
    and return structured installation + dependency analysis metadata.
    """
    os.makedirs(plugin_dir, exist_ok=True)
    abs_src = os.path.normpath(os.path.abspath(selected_dir))
    folder_name = os.path.basename(abs_src)
    target_dest = os.path.normpath(os.path.abspath(os.path.join(plugin_dir, folder_name)))

    def _ignore_stale(_dirpath, names):
        ignored = set()
        for n in names:
            low = n.lower()
            if low in (".git", "__pycache__", ".pytest_cache", ".venv", "venv", "env", ".mypy_cache"):
                ignored.add(n)
        return ignored

    if os.path.normcase(abs_src) != os.path.normcase(target_dest):
        shutil.copytree(abs_src, target_dest, dirs_exist_ok=True, ignore=_ignore_stale)

    deps = detect_plugin_dependencies(target_dest, plugin_dir=plugin_dir)
    return {
        "installed_root": target_dest,
        "req_file": deps["req_files"][0] if deps["req_files"] else None,
        "deps": deps,
    }


def install_plugin_archive_or_file(selected_file, plugin_dir):
    """Backwards-compatible wrapper returning first requirements.txt inside the newly installed plugin."""
    info = install_plugin(selected_file, plugin_dir)
    return info["req_file"]


def uninstall_plugin(target_path, plugin_dir):
    """Safely remove a single plugin's isolated folder (or loose file) inside plugin_dir."""
    abs_plugin_dir = os.path.abspath(plugin_dir)
    abs_target = os.path.abspath(target_path)
    if not _is_within_dir(abs_target, abs_plugin_dir):
        raise ValueError("Refusing to remove path outside the plugins directory.")

    plugin_root = get_plugin_root_dir(abs_target, plugin_dir=abs_plugin_dir)
    if os.path.normcase(plugin_root) == os.path.normcase(abs_plugin_dir):
        # Loose file directly inside plugin_dir root
        if os.path.isfile(abs_target):
            os.remove(abs_target)
            return abs_target
        raise ValueError("Refusing to remove the root plugins directory.")

    shutil.rmtree(plugin_root)
    return plugin_root


# ------------------------------------------------------------------
# Persistent Plugin Registry Cache (instant Plugin Manager open)
# ------------------------------------------------------------------
PLUGIN_CACHE_FILENAME = ".plugin_cache.json"


def _plugin_cache_path(plugin_dir=None):
    base = plugin_dir or get_plugin_dir()
    return os.path.join(os.path.abspath(base), PLUGIN_CACHE_FILENAME)


def read_plugin_cache_doc(plugin_dir=None):
    """Read the persistent JSON cache document from `plugin_dir/.plugin_cache.json`."""
    path = _plugin_cache_path(plugin_dir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_plugin_cache_section(plugin_dir, section_key, section_value):
    """Atomically update one top-level section inside `plugin_dir/.plugin_cache.json`."""
    base = os.path.abspath(plugin_dir or get_plugin_dir())
    os.makedirs(base, exist_ok=True)
    path = _plugin_cache_path(base)
    doc = read_plugin_cache_doc(base)
    doc[section_key] = section_value
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _entry_cache_key(full_path):
    return os.path.normcase(os.path.abspath(full_path))


def save_custom_plugins_cache(plugin_dir, entries):
    """Persist scanned custom plugin entries (with mtime & venv flags) for instant reopening."""
    payload = {}
    for entry in entries or []:
        fp = entry.get("full_path")
        if not fp or not os.path.isfile(fp):
            continue
        try:
            mtime = float(os.path.getmtime(fp))
        except Exception:
            mtime = 0.0
        payload[_entry_cache_key(fp)] = {
            "name": entry.get("name", os.path.basename(fp)),
            "full_path": os.path.abspath(fp),
            "rel_path": entry.get("rel_path", ""),
            "plugin_root": entry.get("plugin_root", ""),
            "is_py": bool(entry.get("is_py", False)),
            "has_venv": bool(entry.get("has_venv", False)),
            "deps": entry.get("deps") or {"pip_specs": []},
            "missing": list(entry.get("missing") or []),
            "mtime": mtime,
        }
    write_plugin_cache_section(plugin_dir, "custom_plugins", payload)


def get_cached_custom_plugins(plugin_dir, skip_predicate=None):
    """
    Fast filesystem-only plugin listing matched against `.plugin_cache.json` (zero subprocesses).
    Returns `(entries, uncached_entries)` where `entries` are ready to render immediately and
    `uncached_entries` lists any newly added or modified plugins needing a dependency probe.
    """
    doc = read_plugin_cache_doc(plugin_dir)
    cached_map = doc.get("custom_plugins") if isinstance(doc.get("custom_plugins"), dict) else {}
    has_cache = "custom_plugins" in doc

    runnables = scan_plugins(plugin_dir)
    entries = []
    uncached = []

    for file_name, full_path, rel_path in runnables:
        if skip_predicate and skip_predicate(full_path):
            continue
        is_py = full_path.lower().endswith(".py")
        plugin_root = get_plugin_root_dir(full_path, plugin_dir=plugin_dir)
        has_venv = has_plugin_venv(full_path, plugin_dir=plugin_dir) if is_py else False
        try:
            cur_mtime = float(os.path.getmtime(full_path))
        except Exception:
            cur_mtime = 0.0

        rec = cached_map.get(_entry_cache_key(full_path))
        if (
            isinstance(rec, dict)
            and abs(float(rec.get("mtime", -1.0)) - cur_mtime) < 1e-3
            and bool(rec.get("has_venv", False)) == has_venv
        ):
            entries.append(
                {
                    "name": file_name,
                    "full_path": full_path,
                    "rel_path": rel_path,
                    "plugin_root": plugin_root,
                    "is_py": is_py,
                    "has_venv": has_venv,
                    "deps": rec.get("deps") or {"pip_specs": []},
                    "missing": list(rec.get("missing") or []),
                }
            )
        else:
            deps = detect_plugin_dependencies(full_path, plugin_dir=plugin_dir) if is_py else {"pip_specs": []}
            entry = {
                "name": file_name,
                "full_path": full_path,
                "rel_path": rel_path,
                "plugin_root": plugin_root,
                "is_py": is_py,
                "has_venv": has_venv,
                "deps": deps,
                "missing": [],
            }
            entries.append(entry)
            if is_py and deps.get("pip_specs"):
                uncached.append(entry)

    return entries, uncached, has_cache
