"""
MITK-style TotalSegmentator plugin dialog for MedImgAnnotator.

Supports:
  - 1-click isolated installation (.venv + PyTorch CUDA/CPU + TotalSegmentator)
  - Single-volume OR full Batch Folder queue (10s–1000s of NIfTI volumes in one persistent session)
  - Interactive searchable Structure Picker (pick 1 single organ like 'liver' or any subset from 50 MR / 117 CT structures)
  - Optional binary (0/1) output when a single structure is selected
  - Live determinate batch progress, streaming log, cancel & resume (`Skip existing`)
  - Automatic or 1-click export of matched images + predicted masks + organ labels straight into MedImgAnnotator
"""

from medimg_annotator.imports import (
    ctk,
    ctypes,
    filedialog,
    messagebox,
    np,
    os,
    shutil,
    threading,
    tk,
    webbrowser,
)

from medimg_annotator.core import image_io as uio
from medimg_annotator.core import plugin_runner as pr
from medimg_annotator.core import totalsegmentator_plugin as ts


def _raise_toplevel_cleanly(win):
    """Raise a CTkToplevel cleanly above sibling popups after CTk's 10ms titlebar focus restore."""
    def _do():
        try:
            if not win.winfo_exists() or win.state() == "iconic":
                return
            win.lift()
            win.focus_force()
            if os.name == "nt":
                hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
                ctypes.windll.user32.BringWindowToTop(hwnd)
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass

    try:
        win.lift()
        win.focus_force()
        win.after(35, _do)
    except Exception:
        pass


class StructurePickerDialog(ctk.CTkToplevel):
    """Searchable modal dialog for picking a single organ or subset of structures in a TotalSegmentator task."""

    def __init__(self, parent, task_id, structures, currently_selected=None, on_apply=None):
        super().__init__(parent)
        self.task_id = task_id
        self.structures = list(structures)  # list[(int_id, str_name)]
        self.on_apply = on_apply
        self.selected_names = set(s.lower() for s in (currently_selected or []))

        self.title(f"Select Structures — {task_id} ({len(self.structures)} available)")
        self.geometry("540x580")
        self.minsize(460, 440)
        self.grab_set()
        _raise_toplevel_cleanly(self)

        self._vars = {}
        self._build_ui()
        self._render_list("")

    def _build_ui(self):
        outer = ctk.CTkFrame(self, fg_color="transparent")
        outer.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        ctk.CTkLabel(
            outer,
            text=f"Task '{self.task_id}' — {len(self.structures)} Structures",
            font=("Segoe UI", 13, "bold"),
            anchor="w",
        ).pack(fill=tk.X)
        ctk.CTkLabel(
            outer,
            text="Check one or more structures below, or click 'Only' next to any organ (e.g. liver) for 1-click selection.",
            font=("Segoe UI", 9),
            text_color="#8a94a0",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        # Search filter row
        search_row = ctk.CTkFrame(outer, fg_color="transparent")
        search_row.pack(fill=tk.X, pady=(0, 6))
        ctk.CTkLabel(search_row, text="Search:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self.entry_search = ctk.CTkEntry(
            search_row, placeholder_text="Type to filter (e.g. liver, kidney, heart, spleen)...", height=28
        )
        self.entry_search.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry_search.bind("<KeyRelease>", lambda _e: self._render_list(self.entry_search.get().strip()))
        self.entry_search.focus_set()

        # Quick actions row
        top_btns = ctk.CTkFrame(outer, fg_color="transparent")
        top_btns.pack(fill=tk.X, pady=(0, 6))
        ctk.CTkButton(
            top_btns,
            text="Clear All (Use Full Task)",
            width=148,
            height=24,
            font=("Segoe UI", 9),
            fg_color="#3a3f45",
            hover_color="#4c5259",
            command=self._clear_all,
        ).pack(side=tk.LEFT, padx=(0, 4))
        ctk.CTkButton(
            top_btns,
            text="Select Filtered",
            width=102,
            height=24,
            font=("Segoe UI", 9),
            fg_color="#2c3e50",
            hover_color="#3b536b",
            command=self._select_visible,
        ).pack(side=tk.LEFT, padx=4)
        self.lbl_count = ctk.CTkLabel(
            top_btns, text="", font=("Segoe UI", 10, "bold"), text_color="#4daafc", anchor="e"
        )
        self.lbl_count.pack(side=tk.RIGHT)

        # Scrollable checkbox rows
        self.scroll = ctk.CTkScrollableFrame(outer, fg_color="#1a1d21")
        self.scroll.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        # Pre-create BooleanVars for every structure so selection persists across search filtering
        for lid, name in self.structures:
            self._vars[name] = tk.BooleanVar(value=(name.lower() in self.selected_names))

        # Bottom confirm buttons
        bot = ctk.CTkFrame(outer, fg_color="transparent")
        bot.pack(fill=tk.X)
        ctk.CTkButton(
            bot,
            text="Apply Selection",
            width=140,
            height=32,
            fg_color="#1f6aa5",
            hover_color="#144870",
            font=("Segoe UI", 11, "bold"),
            command=self._apply,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        ctk.CTkButton(
            bot,
            text="Cancel",
            width=82,
            height=32,
            fg_color="#3a3f45",
            hover_color="#2a2e32",
            command=self.destroy,
        ).pack(side=tk.RIGHT)

        self._update_count_label()

    def _update_count_label(self):
        chosen = [name for _, name in self.structures if self._vars[name].get()]
        if not chosen:
            self.lbl_count.configure(text="Selected: All structures (no filter)", text_color="#8a94a0")
        elif len(chosen) == 1:
            self.lbl_count.configure(text=f"Selected: 1 ({chosen[0]})", text_color="#2fa572")
        else:
            self.lbl_count.configure(text=f"Selected: {len(chosen)} structures", text_color="#4daafc")

    def _render_list(self, query):
        for w in self.scroll.winfo_children():
            w.destroy()
        q = query.lower()
        visible = [
            (lid, name)
            for lid, name in self.structures
            if not q or q in name.lower() or q == str(lid)
        ]
        self._visible_names = [name for _, name in visible]
        if not visible:
            ctk.CTkLabel(
                self.scroll,
                text=f"No structures matching '{query}'.",
                text_color="gray",
                font=("Segoe UI", 10),
            ).pack(pady=24)
            return

        for lid, name in visible:
            row = ctk.CTkFrame(self.scroll, fg_color="transparent")
            row.pack(fill=tk.X, padx=4, pady=1)

            chk = ctk.CTkCheckBox(
                row,
                text=f"[{lid}]  {name}",
                variable=self._vars[name],
                font=("Segoe UI", 10),
                command=self._update_count_label,
            )
            chk.pack(side=tk.LEFT, fill=tk.X, expand=True)

            ctk.CTkButton(
                row,
                text="Only",
                width=46,
                height=22,
                font=("Segoe UI", 9, "bold"),
                fg_color="#2e7d32",
                hover_color="#1b5e20",
                command=lambda n=name: self._pick_single_only(n),
            ).pack(side=tk.RIGHT, padx=(4, 2))

    def _pick_single_only(self, name):
        for n, var in self._vars.items():
            var.set(n == name)
        self._apply()

    def _clear_all(self):
        for var in self._vars.values():
            var.set(False)
        self._update_count_label()

    def _select_visible(self):
        for name in getattr(self, "_visible_names", []):
            if name in self._vars:
                self._vars[name].set(True)
        self._update_count_label()

    def _apply(self):
        chosen = [name for _, name in self.structures if self._vars[name].get()]
        if callable(self.on_apply):
            self.on_apply(chosen)
        self.destroy()


class TotalSegmentatorDialog(ctk.CTkToplevel):
    """Interactive MITK-inspired plugin window for installing and running TotalSegmentator (single or batch)."""

    def __init__(self, editor, plugin_dir=None, on_status_change=None, auto_start_install=False):
        super().__init__(editor)
        self.editor = editor
        self.plugin_dir = plugin_dir or pr.get_plugin_dir()
        self.on_status_change = on_status_change
        self._auto_start_install = bool(auto_start_install)

        self.title("TotalSegmentator Plugin — AI Multi-Organ Segmentation")
        self.geometry("830x790")
        self.minsize(760, 690)
        _raise_toplevel_cleanly(self)

        # Thread-safe main-thread UI event queue (zero cross-thread Tk calls)
        self._event_lock = threading.Lock()
        self._events = []
        self._poll_job = None
        self._busy = False
        self._busy_kind = ""
        self._controller = None
        self._status = None
        self._queued_files = []
        self._task_structures = []
        self._last_batch_result = None
        self._last_single_result = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_event_drain()
        self.refresh_status()

    # ------------------------------------------------------------------
    # Thread-safe UI event bridge
    # ------------------------------------------------------------------
    def _post_event(self, kind, payload=None):
        with self._event_lock:
            self._events.append((kind, payload))

    def _schedule_event_drain(self):
        try:
            if self.winfo_exists():
                self._poll_job = self.after(50, self._drain_events)
        except Exception:
            self._poll_job = None

    def _drain_events(self):
        self._poll_job = None
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return

        with self._event_lock:
            batch = self._events[:]
            self._events.clear()

        for kind, payload in batch:
            try:
                if kind == "log":
                    self._append_log_line(payload)
                elif kind == "status":
                    self._apply_status(payload)
                elif kind == "task_structures":
                    self._apply_task_structures(*payload)
                elif kind == "batch_progress":
                    self._apply_batch_progress(*payload)
                elif kind == "install_done":
                    self._on_install_finished(*payload)
                elif kind == "run_done":
                    self._on_single_inference_finished(*payload)
                elif kind == "batch_done":
                    self._on_batch_inference_finished(*payload)
                elif kind == "license_done":
                    self._on_license_finished(*payload)
            except Exception as exc:
                self._append_log_line(f"[UI Notice] {exc}")

        self._schedule_event_drain()

    # ------------------------------------------------------------------
    # UI layout
    # ------------------------------------------------------------------
    def _build_ui(self):
        outer = ctk.CTkFrame(self, fg_color="transparent")
        outer.pack(fill=tk.BOTH, expand=True, padx=14, pady=10)

        # 1. Top status & 1-click install banner
        banner = ctk.CTkFrame(outer, fg_color="#1d2228", corner_radius=8, border_width=1, border_color="#2f3742")
        banner.pack(fill=tk.X, pady=(0, 8))

        banner_top = ctk.CTkFrame(banner, fg_color="transparent")
        banner_top.pack(fill=tk.X, padx=12, pady=(8, 2))

        title_col = ctk.CTkFrame(banner_top, fg_color="transparent")
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ctk.CTkLabel(
            title_col,
            text="TotalSegmentator (Isolated AI Plugin)",
            font=("Segoe UI", 14, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        self.lbl_status = ctk.CTkLabel(
            title_col,
            text="Checking isolated TotalSegmentator plugin environment...",
            font=("Segoe UI", 10),
            text_color="#6cb4ee",
            anchor="w",
        )
        self.lbl_status.pack(fill=tk.X, pady=(1, 0))

        self.lbl_hw = ctk.CTkLabel(
            title_col,
            text="",
            font=("Segoe UI", 9),
            text_color="#8a94a0",
            anchor="w",
        )
        self.lbl_hw.pack(fill=tk.X)

        setup_row = ctk.CTkFrame(banner, fg_color="transparent")
        setup_row.pack(fill=tk.X, padx=12, pady=(4, 8))

        ctk.CTkLabel(setup_row, text="Install Backend:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self._compute_label_to_id = {label: cid for cid, label in ts.COMPUTE_INSTALL_MODES}
        compute_labels = [label for _, label in ts.COMPUTE_INSTALL_MODES]
        self.compute_var = tk.StringVar(value=compute_labels[0])
        self.opt_compute = ctk.CTkOptionMenu(
            setup_row,
            values=compute_labels,
            variable=self.compute_var,
            width=250,
            height=26,
            font=("Segoe UI", 10),
        )
        self.opt_compute.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_install = ctk.CTkButton(
            setup_row,
            text="1-Click Install",
            width=130,
            height=26,
            fg_color="#2e7d32",
            hover_color="#1b5e20",
            font=("Segoe UI", 10, "bold"),
            command=self._start_install,
        )
        self.btn_install.pack(side=tk.LEFT, padx=3)

        self.btn_uninstall = ctk.CTkButton(
            setup_row,
            text="Uninstall",
            width=78,
            height=26,
            fg_color="#5c2b2b",
            hover_color="#8c2f2f",
            font=("Segoe UI", 10),
            command=self._handle_uninstall,
            state="disabled",
        )
        self.btn_uninstall.pack(side=tk.RIGHT, padx=(4, 0))

        # 2. Segmentation configuration card
        cfg = ctk.CTkFrame(outer, fg_color="#23272d", corner_radius=8)
        cfg.pack(fill=tk.X, pady=(0, 8))

        ctk.CTkLabel(
            cfg,
            text="Input Data & Queue",
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(8, 2))

        self.input_mode_var = tk.StringVar(value="folder")

        # Option A: Batch Folder (Queue All Images)
        in_row_batch = ctk.CTkFrame(cfg, fg_color="transparent")
        in_row_batch.pack(fill=tk.X, padx=12, pady=2)

        self.rb_folder = ctk.CTkRadioButton(
            in_row_batch,
            text="Batch Folder (Queue All):",
            variable=self.input_mode_var,
            value="folder",
            command=self._sync_input_mode_widgets,
            font=("Segoe UI", 10, "bold"),
            width=182,
        )
        self.rb_folder.pack(side=tk.LEFT)

        self.entry_input_folder = ctk.CTkEntry(
            in_row_batch,
            placeholder_text="Folder with .nii / .nii.gz images (queues all scans automatically)...",
            height=27,
            font=("Segoe UI", 10),
        )
        self.entry_input_folder.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))
        self.entry_input_folder.bind("<FocusOut>", lambda _e: self._scan_batch_folder())
        self.entry_input_folder.bind("<Return>", lambda _e: self._scan_batch_folder())

        self.btn_browse_folder = ctk.CTkButton(
            in_row_batch,
            text="Browse Folder",
            width=98,
            height=27,
            fg_color="#1f6aa5",
            hover_color="#144870",
            font=("Segoe UI", 10, "bold"),
            command=self._browse_input_folder,
        )
        self.btn_browse_folder.pack(side=tk.LEFT)

        queue_meta_row = ctk.CTkFrame(cfg, fg_color="transparent")
        queue_meta_row.pack(fill=tk.X, padx=12, pady=(0, 3))
        self.lbl_queue_info = ctk.CTkLabel(
            queue_meta_row,
            text="Select an input folder to queue all NIfTI volumes for automated batch segmentation.",
            font=("Segoe UI", 9),
            text_color="#8a94a0",
            anchor="w",
        )
        self.lbl_queue_info.pack(side=tk.LEFT, padx=(186, 8), fill=tk.X, expand=True)

        self.skip_existing_var = tk.BooleanVar(value=True)
        self.chk_skip_existing = ctk.CTkCheckBox(
            queue_meta_row,
            text="Skip existing masks (resume)",
            variable=self.skip_existing_var,
            font=("Segoe UI", 9),
            checkbox_width=16,
            checkbox_height=16,
        )
        self.chk_skip_existing.pack(side=tk.RIGHT)

        # Option B: Single NIfTI File
        in_row_file = ctk.CTkFrame(cfg, fg_color="transparent")
        in_row_file.pack(fill=tk.X, padx=12, pady=2)

        self.rb_file = ctk.CTkRadioButton(
            in_row_file,
            text="Single NIfTI File:",
            variable=self.input_mode_var,
            value="file",
            command=self._sync_input_mode_widgets,
            font=("Segoe UI", 10),
            width=182,
        )
        self.rb_file.pack(side=tk.LEFT)

        self.entry_input_file = ctk.CTkEntry(
            in_row_file, placeholder_text="Path to a single .nii or .nii.gz volume...", height=27, font=("Segoe UI", 10)
        )
        self.entry_input_file.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))

        self.btn_browse_input = ctk.CTkButton(
            in_row_file,
            text="Browse File",
            width=98,
            height=27,
            fg_color="#3a3f45",
            hover_color="#4c5259",
            command=self._browse_input_file,
        )
        self.btn_browse_input.pack(side=tk.LEFT)

        # Option C: Active Volume in MedImgAnnotator
        in_row_active = ctk.CTkFrame(cfg, fg_color="transparent")
        in_row_active.pack(fill=tk.X, padx=12, pady=(2, 6))

        self.rb_active = ctk.CTkRadioButton(
            in_row_active,
            text="Active Image in Editor:",
            variable=self.input_mode_var,
            value="active",
            command=self._sync_input_mode_widgets,
            font=("Segoe UI", 10),
            width=182,
        )
        self.rb_active.pack(side=tk.LEFT)

        self.lbl_active_img = ctk.CTkLabel(
            in_row_active,
            text=self._describe_active_volume(),
            font=("Segoe UI", 10),
            text_color="#4daafc",
            anchor="w",
        )
        self.lbl_active_img.pack(side=tk.LEFT, padx=(4, 0), fill=tk.X, expand=True)

        # Task & Structure Selection
        task_row = ctk.CTkFrame(cfg, fg_color="transparent")
        task_row.pack(fill=tk.X, padx=12, pady=(4, 3))

        ctk.CTkLabel(task_row, text="Task:", width=102, anchor="w", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        task_values = [display for _, display in ts.TOTALSEGMENTATOR_TASKS]
        self.combo_task = ctk.CTkComboBox(
            task_row,
            values=task_values,
            height=27,
            font=("Segoe UI", 10),
            command=lambda _v: self._refresh_task_structures(),
        )
        self.combo_task.set(task_values[0])
        self.combo_task.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.combo_task.bind("<FocusOut>", lambda _e: self._refresh_task_structures())

        # Structures (ROI) row + Interactive Picker Button
        roi_row = ctk.CTkFrame(cfg, fg_color="transparent")
        roi_row.pack(fill=tk.X, padx=12, pady=3)

        ctk.CTkLabel(roi_row, text="Structures (ROI):", width=102, anchor="w", font=("Segoe UI", 10, "bold")).pack(
            side=tk.LEFT
        )
        self.entry_roi = ctk.CTkEntry(
            roi_row,
            placeholder_text="Leave blank for ALL structures, or type/pick e.g. liver",
            height=27,
            font=("Segoe UI", 10),
        )
        self.entry_roi.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))

        self.btn_pick_roi = ctk.CTkButton(
            roi_row,
            text="Pick Structures...",
            width=136,
            height=27,
            fg_color="#1b7a58",
            hover_color="#145c42",
            font=("Segoe UI", 10, "bold"),
            command=self._open_structure_picker,
        )
        self.btn_pick_roi.pack(side=tk.LEFT)

        # Quick 1-click organ presets row
        preset_row = ctk.CTkFrame(cfg, fg_color="transparent")
        preset_row.pack(fill=tk.X, padx=12, pady=(1, 4))
        ctk.CTkLabel(preset_row, text="Quick Select:", width=102, anchor="w", font=("Segoe UI", 9), text_color="#8a94a0").pack(
            side=tk.LEFT
        )
        ctk.CTkButton(
            preset_row,
            text="All (Clear)",
            width=72,
            height=22,
            font=("Segoe UI", 9),
            fg_color="#353b42",
            hover_color="#48505a",
            command=lambda: self._set_roi_preset(""),
        ).pack(side=tk.LEFT, padx=2)
        for preset_name, preset_val in ts.ROI_PRESETS.items():
            fg = "#2e7d32" if preset_name == "Liver Only" else "#2c3e50"
            hv = "#1b5e20" if preset_name == "Liver Only" else "#3b536b"
            ctk.CTkButton(
                preset_row,
                text=preset_name,
                width=78,
                height=22,
                font=("Segoe UI", 9, "bold" if preset_name == "Liver Only" else "normal"),
                fg_color=fg,
                hover_color=hv,
                command=lambda v=preset_val: self._set_roi_preset(v),
            ).pack(side=tk.LEFT, padx=2)

        # Compute / speed / binary options row
        opt_row = ctk.CTkFrame(cfg, fg_color="transparent")
        opt_row.pack(fill=tk.X, padx=12, pady=4)

        self.fast_var = tk.BooleanVar(value=False)
        self.chk_fast = ctk.CTkCheckBox(
            opt_row,
            text="Fast mode (3mm)",
            variable=self.fast_var,
            font=("Segoe UI", 10),
        )
        self.chk_fast.pack(side=tk.LEFT, padx=(0, 12))

        self.split_var = tk.BooleanVar(value=False)
        self.chk_split = ctk.CTkCheckBox(
            opt_row,
            text="Low-VRAM Split",
            variable=self.split_var,
            font=("Segoe UI", 10),
        )
        self.chk_split.pack(side=tk.LEFT, padx=(0, 12))

        self.binarize_single_var = tk.BooleanVar(value=False)
        self.chk_binarize_single = ctk.CTkCheckBox(
            opt_row,
            text="Binarize single ROI (label = 1)",
            variable=self.binarize_single_var,
            font=("Segoe UI", 10),
        )
        self.chk_binarize_single.pack(side=tk.LEFT, padx=(0, 12))

        ctk.CTkLabel(opt_row, text="Device:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.device_var = tk.StringVar(value="auto")
        self.opt_device = ctk.CTkOptionMenu(
            opt_row,
            values=["auto", "gpu", "cpu", "mps"],
            variable=self.device_var,
            width=82,
            height=26,
            font=("Segoe UI", 10),
        )
        self.opt_device.pack(side=tk.LEFT)

        # Output folder & auto-export option
        out_row = ctk.CTkFrame(cfg, fg_color="transparent")
        out_row.pack(fill=tk.X, padx=12, pady=4)

        ctk.CTkLabel(out_row, text="Output Masks Dir:", width=102, anchor="w", font=("Segoe UI", 10, "bold")).pack(
            side=tk.LEFT
        )
        self.entry_output_dir = ctk.CTkEntry(
            out_row, placeholder_text="Folder to save predicted masks (.nii.gz)...", height=27, font=("Segoe UI", 10)
        )
        self.entry_output_dir.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))
        default_out = self._default_output_dir()
        if default_out:
            self.entry_output_dir.insert(0, default_out)

        self.btn_browse_out = ctk.CTkButton(
            out_row,
            text="Browse",
            width=82,
            height=27,
            fg_color="#3a3f45",
            hover_color="#4c5259",
            command=self._browse_output_dir,
        )
        self.btn_browse_out.pack(side=tk.LEFT)

        load_row = ctk.CTkFrame(cfg, fg_color="transparent")
        load_row.pack(fill=tk.X, padx=12, pady=(2, 4))

        self.load_into_editor_var = tk.BooleanVar(value=True)
        self.chk_load_editor = ctk.CTkCheckBox(
            load_row,
            text="Auto-export matched images, predicted masks & organ labels to MedImgAnnotator when finished",
            variable=self.load_into_editor_var,
            font=("Segoe UI", 10),
        )
        self.chk_load_editor.pack(side=tk.LEFT)

        # Optional License Key row (clearly labeled so it's never confused with ROI)
        lic_row = ctk.CTkFrame(cfg, fg_color="transparent")
        lic_row.pack(fill=tk.X, padx=12, pady=(2, 8))

        ctk.CTkLabel(
            lic_row, text="License Key:", width=102, anchor="w", font=("Segoe UI", 9), text_color="#8a94a0"
        ).pack(side=tk.LEFT)
        self.entry_license = ctk.CTkEntry(
            lic_row,
            placeholder_text="Leave blank for total & total_mr — only for licensed tasks (e.g. teeth, heartchambers_highres)",
            height=24,
            font=("Segoe UI", 9),
        )
        self.entry_license.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))
        self.btn_set_license = ctk.CTkButton(
            lic_row,
            text="Save Key",
            width=68,
            height=24,
            font=("Segoe UI", 9),
            fg_color="#3a3f45",
            hover_color="#4c5259",
            command=self._save_license_key,
            state="disabled",
        )
        self.btn_set_license.pack(side=tk.LEFT, padx=(0, 4))
        ctk.CTkButton(
            lic_row,
            text="Free Academic Key",
            width=112,
            height=24,
            font=("Segoe UI", 9),
            fg_color="#2a3441",
            hover_color="#39485a",
            command=lambda: self._open_url("https://backend.totalsegmentator.com/license-academic/"),
        ).pack(side=tk.LEFT)

        # 3. Action buttons & progress bar
        act_row = ctk.CTkFrame(outer, fg_color="transparent")
        act_row.pack(fill=tk.X, pady=(0, 5))

        self.btn_run = ctk.CTkButton(
            act_row,
            text="Run TotalSegmentator",
            width=185,
            height=34,
            fg_color="#1f6aa5",
            hover_color="#144870",
            font=("Segoe UI", 11, "bold"),
            command=self._start_inference,
            state="disabled",
        )
        self.btn_run.pack(side=tk.LEFT)

        self.btn_export_annotator = ctk.CTkButton(
            act_row,
            text="Export to Annotator",
            width=148,
            height=34,
            fg_color="#1b7a58",
            hover_color="#145c42",
            font=("Segoe UI", 11, "bold"),
            command=self._export_current_results_to_annotator,
        )
        self.btn_export_annotator.pack(side=tk.LEFT, padx=(6, 0))

        self.btn_cancel = ctk.CTkButton(
            act_row,
            text="Cancel",
            width=76,
            height=34,
            fg_color="#9e2a2b",
            hover_color="#781f20",
            font=("Segoe UI", 10, "bold"),
            command=self._cancel_active,
            state="disabled",
        )
        self.btn_cancel.pack(side=tk.LEFT, padx=6)

        self.lbl_progress = ctk.CTkLabel(
            act_row, text="Ready", font=("Segoe UI", 10), text_color="#8a94a0", anchor="w"
        )
        self.lbl_progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        self.btn_close = ctk.CTkButton(
            act_row,
            text="Close",
            width=66,
            height=34,
            fg_color="#3a3f45",
            hover_color="#2a2e32",
            command=self._on_close,
        )
        self.btn_close.pack(side=tk.RIGHT)

        self.progress_bar = ctk.CTkProgressBar(outer, mode="indeterminate", height=9)
        self.progress_bar.pack(fill=tk.X, pady=(0, 6))
        self.progress_bar.set(0)

        # 4. Live streaming log
        log_wrap = ctk.CTkFrame(outer, fg_color="#16191d", corner_radius=6)
        log_wrap.pack(fill=tk.BOTH, expand=True)

        log_hdr = ctk.CTkFrame(log_wrap, fg_color="transparent")
        log_hdr.pack(fill=tk.X, padx=8, pady=(5, 2))
        ctk.CTkLabel(
            log_hdr,
            text="TotalSegmentator Queue & Output Log",
            font=("Segoe UI", 10, "bold"),
            text_color="#cfd8e3",
        ).pack(side=tk.LEFT)
        ctk.CTkButton(
            log_hdr,
            text="Clear Log",
            width=66,
            height=20,
            font=("Segoe UI", 9),
            fg_color="#2f353d",
            hover_color="#414954",
            command=lambda: self.log_box.delete("1.0", tk.END),
        ).pack(side=tk.RIGHT)

        self.log_box = ctk.CTkTextbox(
            log_wrap,
            font=("Consolas", 10),
            fg_color="#101215",
            text_color="#d0d7de",
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

        # Pre-populate batch folder if editor already has an image_dir open
        editor_img_dir = getattr(self.editor, "image_dir", "") or ""
        if editor_img_dir and os.path.isdir(editor_img_dir):
            self.entry_input_folder.insert(0, os.path.normpath(editor_img_dir))
            self._scan_batch_folder()
            if getattr(self.editor, "single_image_mode", False) and getattr(self.editor, "img_data", None) is not None:
                self.input_mode_var.set("active")
            else:
                self.input_mode_var.set("folder")
        elif getattr(self.editor, "img_data", None) is not None:
            self.input_mode_var.set("active")
        else:
            self.input_mode_var.set("folder")

        self._sync_input_mode_widgets()

    # ------------------------------------------------------------------
    # Helpers & Structure Picker
    # ------------------------------------------------------------------
    def _open_url(self, url):
        try:
            webbrowser.open(url)
        except Exception:
            messagebox.showinfo("Link", f"Please visit:\n{url}", parent=self)

    def _describe_active_volume(self):
        if getattr(self.editor, "img_data", None) is None:
            return "(No volume currently loaded — use 'Batch Folder' or 'Single File')"
        fname = "Active Volume"
        if getattr(self.editor, "file_list", None) and 0 <= getattr(self.editor, "current_index", -1) < len(
            self.editor.file_list
        ):
            fname = os.path.basename(str(self.editor.file_list[self.editor.current_index]))
        shape = self.editor.img_data.shape
        return f"{fname}  ({shape[0]}×{shape[1]}×{shape[2]})"

    def _default_output_dir(self):
        out_dir = getattr(self.editor, "output_dir", "") or ""
        if out_dir and os.path.isdir(out_dir):
            return out_dir
        return os.path.join(self.plugin_dir, ts.TOTALSEG_FOLDER_NAME, "outputs")

    def _sync_input_mode_widgets(self):
        mode = self.input_mode_var.get()
        st_folder = "normal" if mode == "folder" else "disabled"
        st_file = "normal" if mode == "file" else "disabled"
        self.entry_input_folder.configure(state=st_folder)
        self.btn_browse_folder.configure(state=st_folder)
        self.chk_skip_existing.configure(state=st_folder)
        self.entry_input_file.configure(state=st_file)
        self.btn_browse_input.configure(state=st_file)
        self._update_run_button_text()

    def _update_run_button_text(self):
        if self._busy:
            return
        if self.input_mode_var.get() == "folder" and self._queued_files:
            self.btn_run.configure(text=f"Run Batch ({len(self._queued_files)} scans)")
        else:
            self.btn_run.configure(text="Run TotalSegmentator")

    def _scan_batch_folder(self):
        folder = self.entry_input_folder.get().strip()
        if not folder or not os.path.isdir(folder):
            self._queued_files = []
            self.lbl_queue_info.configure(
                text="Select an input folder to queue all NIfTI volumes for automated batch segmentation.",
                text_color="#8a94a0",
            )
            self._update_run_button_text()
            return
        files = ts.list_nifti_files_in_folder(folder)
        self._queued_files = files
        if files:
            sample = ", ".join(os.path.basename(p) for p in files[:3])
            more = f", ... (+{len(files) - 3} more)" if len(files) > 3 else ""
            self.lbl_queue_info.configure(
                text=f"✓ {len(files)} NIfTI volume(s) queued: {sample}{more}",
                text_color="#2fa572",
            )
        else:
            self.lbl_queue_info.configure(
                text="⚠ No .nii or .nii.gz files found directly in this folder.",
                text_color="#f0ad4e",
            )
        self._update_run_button_text()

    def _browse_input_folder(self):
        init_dir = self.entry_input_folder.get().strip() or getattr(self.editor, "image_dir", "") or os.path.expanduser("~")
        path = filedialog.askdirectory(
            title="Select Folder Containing Input NIfTI Volumes (.nii / .nii.gz)",
            initialdir=init_dir if os.path.isdir(init_dir) else None,
            parent=self,
        )
        if path:
            self.input_mode_var.set("folder")
            self._sync_input_mode_widgets()
            self.entry_input_folder.delete(0, tk.END)
            self.entry_input_folder.insert(0, os.path.normpath(path))
            self._scan_batch_folder()

    def _browse_input_file(self):
        init_dir = getattr(self.editor, "image_dir", "") or os.path.expanduser("~")
        path = filedialog.askopenfilename(
            title="Select Input 3D Medical Image (NIfTI)",
            initialdir=init_dir if os.path.isdir(init_dir) else None,
            filetypes=[("NIfTI Volumes (*.nii.gz;*.nii)", "*.nii.gz *.nii"), ("All Files (*.*)", "*.*")],
            parent=self,
        )
        if path:
            self.input_mode_var.set("file")
            self._sync_input_mode_widgets()
            self.entry_input_file.delete(0, tk.END)
            self.entry_input_file.insert(0, os.path.normpath(path))

    def _browse_output_dir(self):
        init_dir = self.entry_output_dir.get().strip() or self._default_output_dir()
        path = filedialog.askdirectory(
            title="Select Output Folder for Predicted Masks",
            initialdir=init_dir if os.path.isdir(init_dir) else None,
            parent=self,
        )
        if path:
            self.entry_output_dir.delete(0, tk.END)
            self.entry_output_dir.insert(0, os.path.normpath(path))

    def _set_roi_preset(self, text):
        self.entry_roi.delete(0, tk.END)
        if text:
            self.entry_roi.insert(0, text)

    def _refresh_task_structures(self):
        task_id = ts.parse_task_name(self.combo_task.get())

        # Fast path: apply cached task structures immediately without spawning a subprocess
        ts_root = ts.get_totalseg_plugin_root(self.plugin_dir)
        venv_py = pr.find_plugin_venv_python(ts_root, plugin_dir=self.plugin_dir)
        if (venv_py or "", task_id) in ts._TASK_STRUCTURES_CACHE:
            self._apply_task_structures(task_id, ts._TASK_STRUCTURES_CACHE[(venv_py or "", task_id)])
            return
        doc = pr.read_plugin_cache_doc(self.plugin_dir)
        disk_tasks = doc.get("totalseg_tasks") if isinstance(doc.get("totalseg_tasks"), dict) else {}
        cached_list = disk_tasks.get(task_id)
        if isinstance(cached_list, list) and cached_list:
            structs = [(int(pair[0]), str(pair[1])) for pair in cached_list if isinstance(pair, (list, tuple)) and len(pair) == 2]
            if structs:
                ts._TASK_STRUCTURES_CACHE[(venv_py or "", task_id)] = list(structs)
                self._apply_task_structures(task_id, structs)
                return

        def _worker():
            structs = ts.get_task_structures(task_id, plugin_dir=self.plugin_dir, use_cache=True)
            self._post_event("task_structures", (task_id, structs))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_task_structures(self, task_id, structs):
        cur_task = ts.parse_task_name(self.combo_task.get())
        if cur_task != task_id:
            return
        self._task_structures = list(structs or [])
        if self._task_structures:
            self.btn_pick_roi.configure(text=f"Pick Structures ({len(self._task_structures)})")
        else:
            self.btn_pick_roi.configure(text="Pick Structures...")

    def _open_structure_picker(self):
        task_id = ts.parse_task_name(self.combo_task.get())
        structs = self._task_structures
        if not structs:
            structs = ts.get_task_structures(task_id, plugin_dir=self.plugin_dir)
            self._task_structures = list(structs)
        if not structs:
            messagebox.showinfo(
                "Task Structures Unavailable",
                f"Could not read structure list for task '{task_id}'.\n"
                "You can still type structure names directly into the Structures (ROI) box.",
                parent=self,
            )
            return

        current_rois = ts.parse_roi_subset(self.entry_roi.get()) or []

        def _on_apply(chosen_list):
            self._set_roi_preset(" ".join(chosen_list))

        StructurePickerDialog(
            self,
            task_id=task_id,
            structures=structs,
            currently_selected=current_rois,
            on_apply=_on_apply,
        )

    def _append_log_line(self, text):
        if not self.winfo_exists():
            return
        self.log_box.insert(tk.END, f"{text}\n")
        # Cap log history during 100s–1000s-volume batch runs so Tk text memory stays bounded
        try:
            n_lines = int(self.log_box.index("end-1c").split(".")[0])
            if n_lines > 2200:
                self.log_box.delete("1.0", f"{n_lines - 1800}.0")
        except Exception:
            pass
        self.log_box.see(tk.END)

    def _set_busy(self, busy, kind="", label_text="Ready", determinate=False):
        self._busy = busy
        self._busy_kind = kind if busy else ""
        self.lbl_progress.configure(text=label_text, text_color="#4daafc" if busy else "#8a94a0")
        if busy:
            if determinate:
                self.progress_bar.stop()
                self.progress_bar.configure(mode="determinate")
                self.progress_bar.set(0.0)
            else:
                self.progress_bar.configure(mode="indeterminate")
                self.progress_bar.start()
            self.btn_install.configure(state="disabled")
            self.btn_uninstall.configure(state="disabled")
            self.btn_run.configure(state="disabled")
            self.btn_export_annotator.configure(state="disabled")
            self.btn_set_license.configure(state="disabled")
            self.btn_cancel.configure(state="normal")
        else:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate")
            self.progress_bar.set(1.0 if "complete" in label_text.lower() or "finished" in label_text.lower() else 0.0)
            self.btn_cancel.configure(state="disabled")
            self._sync_buttons_from_status()

    def _sync_buttons_from_status(self):
        installed = bool(self._status and self._status.get("installed"))
        self.btn_install.configure(
            state="normal",
            text="Update / Reinstall" if installed else "1-Click Install",
            fg_color="#3b5998" if installed else "#2e7d32",
            hover_color="#2d4373" if installed else "#1b5e20",
        )
        self.btn_uninstall.configure(
            state="normal" if (installed or (self._status and self._status.get("scaffold_present"))) else "disabled"
        )
        self.btn_run.configure(state="normal" if installed else "disabled")
        self.btn_export_annotator.configure(state="normal")
        self.btn_set_license.configure(state="normal" if installed else "disabled")
        self._update_run_button_text()

    # ------------------------------------------------------------------
    # Status inspection
    # ------------------------------------------------------------------
    def refresh_status(self, force_probe=False):
        self.lbl_active_img.configure(text=self._describe_active_volume())
        if self.input_mode_var.get() == "folder":
            self._scan_batch_folder()

        if not force_probe:
            cached = ts.get_cached_totalseg_status(self.plugin_dir)
            if cached is not None:
                self._apply_status(cached)
                self._refresh_task_structures()
                return

        def _probe():
            st = ts.get_totalseg_status(self.plugin_dir, use_cache=not force_probe)
            self._post_event("status", st)

        threading.Thread(target=_probe, daemon=True).start()
        self._refresh_task_structures()

    def _apply_status(self, st):
        self._status = st
        hw = st.get("hardware", {})
        hw_summary = hw.get("summary", "CPU")
        if hw.get("driver_version"):
            hw_summary += f" • Driver {hw['driver_version']}"
        self.lbl_hw.configure(
            text=f"Detected Hardware: {hw_summary}  |  Isolated Folder: {st['plugin_root']}"
        )

        if st.get("installed"):
            accel = (
                f"CUDA GPU ({st['gpu_name']})"
                if st.get("cuda_available")
                else ("Apple MPS" if st.get("mps_available") else "CPU")
            )
            ver = f"v{st['version']}" if st.get("version") else "Installed"
            self.lbl_status.configure(
                text=f"✓ Installed ({ver}) in Isolated .venv • PyTorch {st.get('torch_version', '')} • {accel}",
                text_color="#2fa572",
            )
            if not st.get("cuda_available") and not st.get("mps_available"):
                self.fast_var.set(True)
            self._refresh_task_structures()
        else:
            self.lbl_status.configure(
                text="Not Installed — Click '1-Click Install' to install into an isolated plugin environment (.venv)",
                text_color="#f0ad4e",
            )

        if not self._busy:
            self._sync_buttons_from_status()

        if self._auto_start_install and not st.get("installed") and not self._busy:
            self._auto_start_install = False
            self._start_install()
        else:
            self._auto_start_install = False

    # ------------------------------------------------------------------
    # 1-Click Install / Uninstall / License
    # ------------------------------------------------------------------
    def _start_install(self):
        if self._busy:
            return
        mode_id = self._compute_label_to_id.get(self.compute_var.get(), "auto")
        if self._status and self._status.get("installed"):
            ok_confirm = messagebox.askyesno(
                "Update / Reinstall TotalSegmentator?",
                "TotalSegmentator is already installed in its isolated plugin environment.\n\n"
                "Re-run setup / update packages now? (The main MedImgAnnotator app will not be modified.)",
                parent=self,
            )
            if not ok_confirm:
                return

        self.log_box.delete("1.0", tk.END)
        self._controller = ts.ProcessController()
        self._set_busy(True, kind="install", label_text="Installing TotalSegmentator in isolated .venv...")
        self._append_log_line("=== 1-Click TotalSegmentator Plugin Installation ===")
        self._append_log_line("Note: First-time installation downloads PyTorch & TotalSegmentator (~1–3 GB).")

        def _worker():
            cached_py = getattr(self.editor, "_cached_python_exec", None)
            base_py = pr.find_python_interpreter(cached_py)
            if base_py:
                self.editor._cached_python_exec = base_py
            ok, msg, new_status = ts.install_totalsegmentator(
                plugin_dir=self.plugin_dir,
                compute_mode=mode_id,
                base_python=base_py,
                on_output=lambda line: self._post_event("log", line),
                controller=self._controller,
            )
            self._post_event("install_done", (ok, msg, new_status))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_install_finished(self, ok, msg, new_status):
        self._controller = None
        self._apply_status(new_status)
        self._set_busy(False, label_text="Installation complete" if ok else "Installation stopped")
        if callable(self.on_status_change):
            try:
                self.on_status_change()
            except Exception:
                pass
        if ok:
            messagebox.showinfo(
                "TotalSegmentator Ready",
                f"{msg}\n\nSelect a Batch Folder or Single Image, choose your Task & Structures, and click Run.",
                parent=self,
            )
        elif "cancelled" not in msg.lower():
            messagebox.showerror("Installation Failed", msg[-700:], parent=self)

    def _handle_uninstall(self):
        if self._busy:
            return
        ans = messagebox.askyesno(
            "Uninstall TotalSegmentator Plugin?",
            f"Remove the isolated TotalSegmentator plugin folder and its virtual environment?\n\n"
            f"{ts.get_totalseg_plugin_root(self.plugin_dir)}\n\n"
            "This will not affect MedImgAnnotator or any other plugins.",
            parent=self,
        )
        if not ans:
            return
        try:
            ts.uninstall_totalsegmentator(self.plugin_dir)
            self._append_log_line("[Uninstall] Removed isolated TotalSegmentator plugin folder.")
            self.refresh_status(force_probe=True)
            if callable(self.on_status_change):
                self.on_status_change()
        except Exception as exc:
            messagebox.showerror("Uninstall Failed", str(exc), parent=self)

    def _save_license_key(self):
        if self._busy:
            return
        key = self.entry_license.get().strip()
        if not key:
            messagebox.showinfo("License Key", "Please paste your TotalSegmentator license key first.", parent=self)
            return
        self._set_busy(True, kind="license", label_text="Saving license key...")

        def _worker():
            ok, msg = ts.set_totalseg_license(
                key,
                plugin_dir=self.plugin_dir,
                on_output=lambda line: self._post_event("log", line),
            )
            self._post_event("license_done", (ok, msg))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_license_finished(self, ok, msg):
        self._set_busy(False, label_text="Ready")
        if ok:
            messagebox.showinfo("License Saved", msg, parent=self)
        else:
            messagebox.showerror("License Error", msg, parent=self)

    # ------------------------------------------------------------------
    # Single & Batch Queue Segmentation Execution
    # ------------------------------------------------------------------
    def _resolve_single_input_volume(self):
        """Return (input_nifti_path, display_stem, temp_dir_to_cleanup, is_active_volume)."""
        if self.input_mode_var.get() == "file":
            p = self.entry_input_file.get().strip()
            if not p or not os.path.isfile(p):
                raise ValueError("Please select a valid input NIfTI (.nii / .nii.gz) file.")
            base = os.path.basename(p)
            stem = base[:-7] if base.lower().endswith(".nii.gz") else os.path.splitext(base)[0]
            return p, stem, None, False

        if getattr(self.editor, "img_data", None) is None:
            raise ValueError(
                "No volume is currently loaded in MedImgAnnotator.\n"
                "Load an image or switch to 'Batch Folder' or 'Single NIfTI File'."
            )

        if self.editor.img_data.ndim == 3 and self.editor.img_data.shape[2] <= 1:
            raise ValueError(
                "TotalSegmentator requires a 3D CT or MRI volume (multiple slices), "
                "but the currently loaded image only has 1 slice."
            )

        active_path = ""
        if getattr(self.editor, "file_list", None) and 0 <= getattr(self.editor, "current_index", -1) < len(
            self.editor.file_list
        ):
            fname = str(self.editor.file_list[self.editor.current_index])
            img_dir = getattr(self.editor, "image_dir", "") or ""
            cand = os.path.join(img_dir, fname) if img_dir else ""
            if cand and os.path.isfile(cand) and cand.lower().endswith((".nii", ".nii.gz")):
                active_path = cand

        vol_raw, affine, header, fname = self.editor.get_current_volume()
        base = fname or "active_volume.nii.gz"
        stem = base[:-7] if base.lower().endswith(".nii.gz") else os.path.splitext(base)[0]

        if active_path and getattr(self.editor, "img_data_raw", None) is not None:
            lbl_txt = self.editor.lbl_file_info.cget("text") if hasattr(self.editor, "lbl_file_info") else ""
            if not str(lbl_txt).startswith("[ImPrep]"):
                return active_path, stem, None, True

        tmp_dir, tmp_nii = ts.export_volume_to_temp_nifti(vol_raw, affine, header)
        return tmp_nii, stem, tmp_dir, True

    def _start_inference(self):
        if self._busy:
            return
        if not (self._status and self._status.get("installed")):
            messagebox.showwarning(
                "TotalSegmentator Not Installed",
                "Please click '1-Click Install' first to set up TotalSegmentator.",
                parent=self,
            )
            return

        if self.input_mode_var.get() == "folder":
            self._start_batch_inference()
        else:
            self._start_single_inference()

    def _start_batch_inference(self):
        in_folder = self.entry_input_folder.get().strip()
        self._scan_batch_folder()
        if not in_folder or not os.path.isdir(in_folder):
            messagebox.showwarning("Input Folder Required", "Please select a valid input folder containing NIfTI files.", parent=self)
            return
        if not self._queued_files:
            messagebox.showwarning("No NIfTI Files Found", f"No .nii or .nii.gz files were found in:\n{in_folder}", parent=self)
            return

        task_id = ts.parse_task_name(self.combo_task.get())
        out_dir = ts.resolve_batch_output_dir(in_folder, self.entry_output_dir.get().strip(), task_id=task_id)
        if os.path.normcase(out_dir) != os.path.normcase(self.entry_output_dir.get().strip() or ""):
            self.entry_output_dir.delete(0, tk.END)
            self.entry_output_dir.insert(0, out_dir)

        fast = bool(self.fast_var.get())
        force_split = bool(self.split_var.get())
        binarize_single = bool(self.binarize_single_var.get())
        skip_existing = bool(self.skip_existing_var.get())
        device = self.device_var.get()
        roi_text = self.entry_roi.get().strip()
        license_key = self.entry_license.get().strip()
        auto_export = bool(self.load_into_editor_var.get())

        total = len(self._queued_files)
        self.log_box.delete("1.0", tk.END)
        self._controller = ts.ProcessController()
        self._set_busy(
            True,
            kind="batch",
            label_text=f"[0 / {total}] Starting batch queue ({task_id})...",
            determinate=True,
        )
        self._append_log_line(f"=== TotalSegmentator Batch Queue: {total} volume(s) ===")
        self._append_log_line(f"Input Folder:  {in_folder}")
        self._append_log_line(f"Output Folder: {out_dir}")

        def _worker():
            res = ts.run_totalsegmentator_batch(
                input_dir=in_folder,
                output_dir=out_dir,
                task=task_id,
                fast=fast,
                force_split=force_split,
                binarize_single=binarize_single,
                skip_existing=skip_existing,
                device=device,
                roi_subset=roi_text,
                license_key=license_key,
                plugin_dir=self.plugin_dir,
                on_output=lambda line: self._post_event("log", line),
                on_progress=lambda done, tot, fn, tag: self._post_event("batch_progress", (done, tot, fn, tag)),
                controller=self._controller,
            )
            self._post_event("batch_done", (res, auto_export))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_batch_progress(self, done_count, total_count, fname, tag):
        if total_count > 0:
            frac = max(0.0, min(1.0, float(done_count) / float(total_count)))
            self.progress_bar.set(frac)
            pct = int(round(frac * 100))
        else:
            pct = 0
        verb = {"running": "Segmenting", "done": "Saved", "skipped": "Skipped", "error": "Failed"}.get(tag, "Processing")
        short_name = fname if len(fname) <= 32 else f"{fname[:29]}..."
        self.lbl_progress.configure(text=f"[{done_count}/{total_count}] {verb}: {short_name} ({pct}%)")

    def _on_batch_inference_finished(self, res, auto_export):
        self._controller = None
        self._last_batch_result = res
        ok = bool(res.get("ok"))
        cancelled = bool(res.get("cancelled"))
        self._set_busy(False, label_text="Batch finished!" if ok else ("Batch cancelled" if cancelled else "Batch stopped"))

        if ok and auto_export:
            exported_count = self._export_batch_to_annotator(
                res["input_dir"], res["output_dir"], res.get("label_map") or {}, show_popup=False
            )
            extra = (
                f"\n\nExported {exported_count} matched image–mask pair(s) directly into MedImgAnnotator.\n"
                "You can now use 'prev-vol' / 'Next-vol' and Paint/Erase/Fill/Draw/RG to review & refine masks."
                if exported_count > 0
                else ""
            )
            messagebox.showinfo(
                "TotalSegmentator Batch Complete",
                f"{res['message']}\n\nMasks folder:\n{res['output_dir']}{extra}",
                parent=self,
            )
        elif ok:
            messagebox.showinfo(
                "TotalSegmentator Batch Complete",
                f"{res['message']}\n\nMasks folder:\n{res['output_dir']}\n\n"
                "Click 'Export to Annotator' whenever you want to open all matched images & masks in MedImgAnnotator.",
                parent=self,
            )
        elif cancelled:
            if res.get("mask_files"):
                messagebox.showinfo(
                    "Batch Cancelled",
                    f"{res['message']}\n\nAlready-finished masks are kept on disk. "
                    "You can resume later with 'Skip existing masks' or click 'Export to Annotator' now.",
                    parent=self,
                )
        else:
            messagebox.showerror("TotalSegmentator Batch Error", res.get("message", "Unknown error")[-800:], parent=self)

    def _start_single_inference(self):
        try:
            input_path, stem, temp_dir, is_active = self._resolve_single_input_volume()
        except Exception as exc:
            messagebox.showwarning("Input Volume Required", str(exc), parent=self)
            return

        task_id = ts.parse_task_name(self.combo_task.get())
        out_dir = self.entry_output_dir.get().strip() or self._default_output_dir()
        os.makedirs(out_dir, exist_ok=True)
        # Keep matching filename when output dir is separate from input file dir so pairing is seamless
        in_dir = os.path.dirname(os.path.abspath(input_path))
        if os.path.normcase(os.path.abspath(out_dir)) != os.path.normcase(in_dir):
            base_name = os.path.basename(input_path)
            if not base_name.lower().endswith((".nii", ".nii.gz")):
                base_name = f"{stem}.nii.gz"
            output_path = os.path.join(out_dir, base_name)
        else:
            output_path = os.path.join(out_dir, f"{stem}_totalseg_{task_id}.nii.gz")

        fast = bool(self.fast_var.get())
        force_split = bool(self.split_var.get())
        binarize_single = bool(self.binarize_single_var.get())
        device = self.device_var.get()
        roi_text = self.entry_roi.get().strip()
        license_key = self.entry_license.get().strip()
        load_into_editor = bool(self.load_into_editor_var.get())

        self.log_box.delete("1.0", tk.END)
        self._controller = ts.ProcessController()
        self._set_busy(True, kind="run", label_text=f"Running TotalSegmentator ({task_id})...", determinate=False)
        self._append_log_line(f"=== Running TotalSegmentator (task='{task_id}') ===")

        def _worker():
            try:
                ok, msg, out_file, label_map = ts.run_totalsegmentator_inference(
                    input_path=input_path,
                    output_path=output_path,
                    task=task_id,
                    fast=fast,
                    force_split=force_split,
                    binarize_single=binarize_single,
                    device=device,
                    roi_subset=roi_text,
                    license_key=license_key,
                    plugin_dir=self.plugin_dir,
                    on_output=lambda line: self._post_event("log", line),
                    controller=self._controller,
                )
            finally:
                if temp_dir and os.path.isdir(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)
            self._post_event(
                "run_done",
                (ok, msg, out_file, label_map, input_path, is_active, load_into_editor),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _on_single_inference_finished(self, ok, msg, out_file, label_map, input_path, is_active, load_into_editor):
        self._controller = None
        self._set_busy(False, label_text="Segmentation complete!" if ok else "Segmentation stopped")

        if not ok:
            if "cancelled" not in msg.lower():
                messagebox.showerror("TotalSegmentator Error", msg[-800:], parent=self)
            return

        self._last_single_result = {
            "input_path": input_path,
            "output_path": out_file,
            "label_map": label_map,
            "is_active": is_active,
        }

        loaded_note = ""
        if load_into_editor and os.path.isfile(out_file):
            loaded_note = self._load_single_result_into_editor(out_file, label_map, input_path, is_active)

        messagebox.showinfo(
            "TotalSegmentator Complete",
            f"{msg}\n\nSaved to:\n{out_file}{loaded_note}",
            parent=self,
        )

    # ------------------------------------------------------------------
    # Exporting Single & Batch Results Into Main MedImgAnnotator Window
    # ------------------------------------------------------------------
    def _apply_label_metadata_to_editor(self, label_map, present_ids=None):
        """Populate editor.label_names, enable multi-label view, and select the first segmented label ID."""
        ids = sorted(int(v) for v in (present_ids if present_ids is not None else label_map.keys()) if int(v) > 0)
        if label_map and hasattr(self.editor, "label_names"):
            for lid, lname in label_map.items():
                self.editor.label_names[int(lid)] = str(lname)

        max_lid = max(ids + list(label_map.keys()), default=1)
        if max_lid > 100 and hasattr(self.editor, "combo_value"):
            try:
                self.editor.combo_value.configure(values=[str(i) for i in range(1, max_lid + 1)])
            except Exception:
                pass

        if hasattr(self.editor, "multilabel_var") and not self.editor.multilabel_var.get():
            self.editor.multilabel_var.set(True)
            if hasattr(self.editor, "toggle_multilabel"):
                self.editor.toggle_multilabel()

        # Select the first segmented label ID (e.g. '5' for liver, or '1' if binarized) so Brush matches immediately
        first_lid = ids[0] if ids else (min(label_map.keys()) if label_map else 1)
        if hasattr(self.editor, "combo_value"):
            try:
                self.editor.combo_value.set(str(first_lid))
                if hasattr(self.editor, "on_value_selection"):
                    self.editor.on_value_selection(str(first_lid))
            except Exception:
                pass

        self.editor._color_lut_dirty = True
        self.editor._last_vol_stats_state = None

    def _load_single_result_into_editor(self, out_file, label_map, input_path, is_active):
        try:
            mask_data, mask_aff, mask_hdr, _ = uio.read_universal_image(out_file, as_mask=True)
            if hasattr(self.editor, "_bincount_positive_labels"):
                _, present_ids = self.editor._bincount_positive_labels(mask_data)
            else:
                present_ids = sorted(int(v) for v in np.unique(np.round(mask_data)) if int(v) > 0)

            can_overlay = (
                getattr(self.editor, "img_data", None) is not None
                and mask_data.shape == self.editor.img_data.shape
            )
            if not can_overlay and not is_active and os.path.isfile(input_path):
                if getattr(self.editor, "img_data", None) is None or messagebox.askyesno(
                    "Load External Scan & Mask?",
                    "Segmentation completed for the selected external file.\n\n"
                    "Load both that input scan and its TotalSegmentator mask into MedImgAnnotator?",
                    parent=self,
                ):
                    in_data, in_aff, in_hdr, _ = uio.read_universal_image(input_path)
                    self.editor.set_external_volume(in_data, in_aff, in_hdr, os.path.basename(input_path), as_mask=False)
                    can_overlay = mask_data.shape == self.editor.img_data.shape

            if can_overlay:
                self._apply_label_metadata_to_editor(label_map, present_ids=present_ids)
                self.editor.set_external_volume(
                    mask_data, mask_aff, mask_hdr, os.path.basename(out_file), as_mask=True
                )
                return f"\n\nLoaded {len(present_ids)} segmented structure(s) directly into MedImgAnnotator."
            return "\n\n(Output shape did not match the currently open volume; saved to disk only.)"
        except Exception as exc:
            self._append_log_line(f"[Warning] Could not auto-load mask into editor: {exc}")
            return f"\n\n(Saved to disk, but auto-load into editor reported: {exc})"

    def _export_batch_to_annotator(self, input_dir, output_dir, label_map=None, show_popup=True):
        """Load matched batch image folder + predicted mask folder + organ label map into MedImgAnnotator."""
        if not input_dir or not os.path.isdir(input_dir):
            if show_popup:
                messagebox.showwarning("Missing Input Folder", "Input images folder not found.", parent=self)
            return 0
        if not output_dir or not os.path.isdir(output_dir):
            if show_popup:
                messagebox.showwarning("Missing Masks Folder", "Predicted masks output folder not found.", parent=self)
            return 0

        img_paths = ts.list_nifti_files_in_folder(input_dir)
        if not img_paths:
            if show_popup:
                messagebox.showwarning("No Images", f"No NIfTI images found in:\n{input_dir}", parent=self)
            return 0

        mask_names = {os.path.basename(p) for p in ts.list_nifti_files_in_folder(output_dir)}
        matched_names = [os.path.basename(p) for p in img_paths if os.path.basename(p) in mask_names]
        if not matched_names:
            if show_popup:
                messagebox.showwarning(
                    "No Predicted Masks Yet",
                    f"No matching predicted masks were found in:\n{output_dir}\n\n"
                    "Run TotalSegmentator first to generate masks.",
                    parent=self,
                )
            return 0

        resolved_labels = dict(label_map or {})
        if not resolved_labels:
            resolved_labels = ts.load_labels_json(os.path.join(output_dir, ts.TOTALSEG_LABELS_FILENAME))
        if not resolved_labels:
            # Derive from current task + ROI settings if labels JSON was absent
            task_id = ts.parse_task_name(self.combo_task.get())
            task_map = dict(ts.get_task_structures(task_id, plugin_dir=self.plugin_dir))
            rois = ts.parse_roi_subset(self.entry_roi.get())
            if rois and self.binarize_single_var.get() and len(rois) == 1:
                resolved_labels = {1: rois[0]}
            elif rois:
                name_to_id = {v.lower(): (k, v) for k, v in task_map.items()}
                for r in rois:
                    if r.lower() in name_to_id:
                        k, v = name_to_id[r.lower()]
                        resolved_labels[k] = v
            else:
                resolved_labels = task_map

        # Configure editor with matched batch folders + labels and load first matched volume
        self.editor.image_dir = os.path.abspath(input_dir)
        self.editor.mask_dir = os.path.abspath(output_dir)
        self.editor.specific_mask_file = None
        self.editor.single_image_mode = False
        self.editor.initial_start_file = matched_names[0]
        if not getattr(self.editor, "output_dir", "") or not os.path.isdir(self.editor.output_dir):
            self.editor.output_dir = os.path.abspath(output_dir)

        self._apply_label_metadata_to_editor(resolved_labels)
        self.editor.scan_pairs(start_file=matched_names[0], single_image=False)
        if hasattr(self.editor, "update_csv_path_display"):
            self.editor.update_csv_path_display()
        self.editor._last_vol_stats_state = None
        if hasattr(self.editor, "update_volume_stats"):
            self.editor.update_volume_stats()

        try:
            self.editor.deiconify()
            self.editor.lift()
        except Exception:
            pass

        self._append_log_line(
            f"[Export] Loaded {len(matched_names)} matched image–mask pair(s) into MedImgAnnotator "
            f"(Images: {input_dir} | Masks: {output_dir})."
        )
        if show_popup:
            messagebox.showinfo(
                "Exported to MedImgAnnotator",
                f"Loaded {len(matched_names)} matched image–mask pair(s) into the main MedImgAnnotator window!\n\n"
                f"Images folder: {input_dir}\n"
                f"Masks folder:  {output_dir}\n\n"
                "Use 'prev-vol' / 'Next-vol' to inspect and refine each scan, and press 'S' to save.",
                parent=self,
            )
        return len(matched_names)

    def _export_current_results_to_annotator(self):
        """Manual 1-click button to export either batch or single results into MedImgAnnotator."""
        if self._busy:
            return
        if self.input_mode_var.get() == "folder":
            in_dir = (self._last_batch_result or {}).get("input_dir") or self.entry_input_folder.get().strip()
            out_dir = (self._last_batch_result or {}).get("output_dir") or self.entry_output_dir.get().strip()
            lmap = (self._last_batch_result or {}).get("label_map") or {}
            self._export_batch_to_annotator(in_dir, out_dir, label_map=lmap, show_popup=True)
            return

        if self._last_single_result and os.path.isfile(self._last_single_result.get("output_path", "")):
            r = self._last_single_result
            note = self._load_single_result_into_editor(
                r["output_path"], r.get("label_map") or {}, r.get("input_path", ""), r.get("is_active", False)
            )
            messagebox.showinfo("Exported to MedImgAnnotator", f"Loaded segmentation into MedImgAnnotator.{note}", parent=self)
            return

        # Fallback: if user pointed to an existing folder with masks, still allow exporting
        in_dir = self.entry_input_folder.get().strip()
        out_dir = self.entry_output_dir.get().strip()
        if in_dir and out_dir and os.path.isdir(in_dir) and os.path.isdir(out_dir):
            self._export_batch_to_annotator(in_dir, out_dir, show_popup=True)
        else:
            messagebox.showinfo(
                "Nothing to Export Yet",
                "Run TotalSegmentator first (or choose a Batch Folder & Output Masks Dir containing predictions).",
                parent=self,
            )

    def _cancel_active(self):
        if self._controller is not None:
            self._append_log_line("[Cancel] Requesting cancellation...")
            self._controller.cancel()
            self.btn_cancel.configure(state="disabled")

    def _on_close(self):
        if self._busy:
            ans = messagebox.askyesno(
                "Operation In Progress",
                "TotalSegmentator is currently running.\n\nCancel the running process and close this window?",
                parent=self,
            )
            if not ans:
                return
            self._cancel_active()
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self.destroy()
