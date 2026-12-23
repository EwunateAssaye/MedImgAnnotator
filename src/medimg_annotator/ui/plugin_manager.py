"""
Plugin Manager dialog UI built on top of `medimg_annotator.core.plugin_runner`.
Manages isolated plugin installation, automatic dependency detection, per-plugin virtual
environments, pre-flight dependency checks, and isolated subprocess launching.
"""

from medimg_annotator.imports import (
    ctk,
    ctypes,
    filedialog,
    messagebox,
    os,
    subprocess,
    threading,
    tk,
)

from medimg_annotator.core import plugin_runner as pr
from medimg_annotator.core import totalsegmentator_plugin as ts


class PluginManagerMixin:
    """Provides the Plugin Manager dialog for installing, managing isolated environments, and running plugins."""

    @staticmethod
    def _bring_window_to_front(win):
        """
        Raise a top-level popup cleanly above sibling windows (e.g. Plugin Manager)
        after CustomTkinter's 10ms Windows dark-titlebar focus restore completes,
        without topmost flashing or interfering with user minimize/taskbar control.
        """
        def _raise_now():
            try:
                if not win.winfo_exists():
                    return
                if win.state() == "iconic":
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
            win.deiconify()
            win.lift()
            win.focus_force()
            # Run once at 35ms (strictly after CTkToplevel's 5ms deiconify + 10ms old-focus restore)
            win.after(35, _raise_now)
        except Exception:
            pass

    def open_totalsegmentator_dialog(self, auto_start_install=False, on_status_change=None):
        """Open or focus the MITK-style TotalSegmentator AI segmentation plugin dialog."""
        from medimg_annotator.ui.totalsegmentator_dialog import TotalSegmentatorDialog

        existing = getattr(self, "totalseg_dialog", None)
        if existing is not None and existing.winfo_exists():
            if on_status_change is not None:
                existing.on_status_change = on_status_change
            existing.refresh_status()
            self._bring_window_to_front(existing)
            if auto_start_install and not existing._busy and not (existing._status and existing._status.get("installed")):
                existing._start_install()
            return existing

        dlg = TotalSegmentatorDialog(
            editor=self,
            plugin_dir=pr.get_plugin_dir(),
            on_status_change=on_status_change,
            auto_start_install=auto_start_install,
        )
        self.totalseg_dialog = dlg
        self._bring_window_to_front(dlg)
        return dlg

    def _build_plugin_context_env(self):
        """Collect current image/mask/output workstation paths for child plugin processes."""
        ctx = {
            "MIA_PLUGIN_DIR": pr.get_plugin_dir(),
            "MIA_IMAGE_DIR": getattr(self, "image_dir", "") or "",
            "MIA_MASK_DIR": getattr(self, "mask_dir", "") or "",
            "MIA_OUTPUT_DIR": getattr(self, "output_dir", "") or "",
        }
        if getattr(self, "file_list", None) and 0 <= getattr(self, "current_index", -1) < len(self.file_list):
            current_fname = self.file_list[self.current_index]
            ctx["MIA_ACTIVE_IMAGE"] = os.path.join(self.image_dir, current_fname) if self.image_dir else ""
            if getattr(self, "specific_mask_file", None) and os.path.exists(self.specific_mask_file):
                ctx["MIA_ACTIVE_MASK"] = self.specific_mask_file
            elif getattr(self, "mask_dir", None) and os.path.exists(self.mask_dir):
                exact_mask = os.path.join(self.mask_dir, current_fname)
                if os.path.isfile(exact_mask):
                    ctx["MIA_ACTIVE_MASK"] = exact_mask
                elif hasattr(self, "get_best_mask_match"):
                    try:
                        mask_files = [
                            f for f in os.listdir(self.mask_dir) if os.path.isfile(os.path.join(self.mask_dir, f))
                        ]
                        matched = self.get_best_mask_match(current_fname, mask_files)
                        ctx["MIA_ACTIVE_MASK"] = os.path.join(self.mask_dir, matched) if matched else exact_mask
                    except Exception:
                        ctx["MIA_ACTIVE_MASK"] = exact_mask
                else:
                    ctx["MIA_ACTIVE_MASK"] = exact_mask
            ctx["MIA_CURRENT_SLICE"] = str(getattr(self, "current_slice", 0) + 1)
            ctx["MIA_CURRENT_AXIS"] = str(getattr(self, "axis_index", 2))
        return ctx

    def manage_plugins(self):
        """Open or focus the workstation Plugin Manager dialog."""
        if hasattr(self, "plugin_dialog") and self.plugin_dialog is not None and self.plugin_dialog.winfo_exists():
            self._bring_window_to_front(self.plugin_dialog)
            return

        plugin_dir = pr.get_plugin_dir()

        dialog = ctk.CTkToplevel(self)
        self.plugin_dialog = dialog
        dialog.title("Plugin Manager")
        dialog.geometry("820x580")
        dialog.minsize(740, 480)
        self._bring_window_to_front(dialog)

        state = {"busy_install": False, "last_entries": []}
        ui_lock = threading.Lock()
        ui_queue = []

        def _ui(fn):
            with ui_lock:
                ui_queue.append(fn)

        def _drain_ui():
            try:
                if not dialog.winfo_exists():
                    return
            except Exception:
                return
            with ui_lock:
                batch = ui_queue[:]
                ui_queue.clear()
            for fn in batch:
                try:
                    if dialog.winfo_exists():
                        fn()
                except Exception:
                    pass
            try:
                if dialog.winfo_exists():
                    dialog.after(40, _drain_ui)
            except Exception:
                pass

        dialog.after(40, _drain_ui)

        # Header
        ctk.CTkLabel(dialog, text="Workstation Plugin Manager", font=("Segoe UI", 15, "bold")).pack(pady=(12, 2))
        lbl_status = ctk.CTkLabel(
            dialog,
            text=f"Plugins folder: {plugin_dir}  (Each plugin runs in isolation)",
            font=("Segoe UI", 10),
            text_color="#8a94a0",
        )
        lbl_status.pack(pady=(0, 6))

        # Plugin cards container
        scroll_frame = ctk.CTkScrollableFrame(dialog, height=270)
        scroll_frame.pack(padx=14, pady=(4, 6), fill=tk.BOTH, expand=True)

        # Collapsible live installation / setup log panel
        log_frame = ctk.CTkFrame(dialog, fg_color="#1d2024", corner_radius=6)
        log_header = ctk.CTkFrame(log_frame, fg_color="transparent")
        log_header.pack(fill=tk.X, padx=8, pady=(6, 2))
        lbl_log_title = ctk.CTkLabel(
            log_header, text="Environment & Package Setup Log", font=("Segoe UI", 10, "bold"), text_color="#dce4ee"
        )
        lbl_log_title.pack(side=tk.LEFT)
        btn_hide_log = ctk.CTkButton(
            log_header,
            text="Hide Log",
            width=68,
            height=22,
            font=("Segoe UI", 9),
            fg_color="#3a3f45",
            hover_color="#4c5259",
            command=lambda: log_frame.pack_forget(),
        )
        btn_hide_log.pack(side=tk.RIGHT)

        log_box = ctk.CTkTextbox(
            log_frame, height=120, font=("Consolas", 10), fg_color="#121417", text_color="#d0d7de"
        )
        log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))
        log_visible = {"shown": False}

        def show_log(title_text=None, clear=False):
            if title_text:
                lbl_log_title.configure(text=title_text)
            if clear:
                log_box.delete("1.0", tk.END)
            if not log_visible["shown"]:
                log_frame.pack(padx=14, pady=(2, 4), fill=tk.X, before=bottom_layout)
                log_visible["shown"] = True
            elif not log_frame.winfo_ismapped():
                log_frame.pack(padx=14, pady=(2, 4), fill=tk.X, before=bottom_layout)

        def append_log(line):
            def _do():
                if not log_frame.winfo_ismapped():
                    show_log()
                log_box.insert(tk.END, f"{line}\n")
                try:
                    n_lines = int(log_box.index("end-1c").split(".")[0])
                    if n_lines > 2200:
                        log_box.delete("1.0", f"{n_lines - 1800}.0")
                except Exception:
                    pass
                log_box.see(tk.END)

            _ui(_do)

        def set_status(text, color="#8a94a0"):
            _ui(lambda: lbl_status.configure(text=text, text_color=color))

        def get_interpreter_cached():
            cached = getattr(self, "_cached_python_exec", None)
            resolved = pr.find_python_interpreter(cached)
            self._cached_python_exec = resolved
            return resolved

        def get_plugin_interp(target_path):
            return pr.get_plugin_interpreter(
                target_path, default_interpreter=get_interpreter_cached(), plugin_dir=plugin_dir
            )

        def run_managed_env_setup(plugin_root, deps_info, label, on_success=None, use_isolated_venv=True):
            if state["busy_install"]:
                messagebox.showinfo(
                    "Setup In Progress",
                    "Another environment or package installation is currently running. Please wait for it to finish.",
                    parent=dialog,
                )
                return

            state["busy_install"] = True
            _ui(lambda: show_log(title_text=f"Setting up isolated environment for {label}...", clear=True))
            set_status(f"Creating isolated environment & installing libraries for {label}...", "#1f6aa5")

            def _install_worker():
                try:
                    base_py = get_interpreter_cached()
                    ok, msg, venv_py = pr.install_plugin_dependencies(
                        plugin_root=plugin_root,
                        specs=deps_info.get("pip_specs", []),
                        req_files=deps_info.get("req_files", []),
                        pip_options=deps_info.get("pip_options", []),
                        base_python=base_py,
                        use_isolated_venv=use_isolated_venv,
                        on_output=append_log,
                    )
                    if ok:
                        set_status(f"✓ Environment ready for {label}", "#2fa572")
                        _ui(
                            lambda: refresh_list(
                                status_override=f"✓ Isolated environment ready for {label}", force_rescan=True
                            )
                        )
                        if on_success:
                            _ui(lambda py=venv_py: on_success(py))
                        else:
                            _ui(
                                lambda: messagebox.showinfo(
                                    "Environment Ready",
                                    f"Isolated environment and libraries are installed for {label}.\n\n"
                                    "The main MedImgAnnotator installation was not modified.",
                                    parent=dialog,
                                )
                            )
                    else:
                        set_status(f"Setup failed for {label} — see log below", "#e74c3c")
                        _ui(
                            lambda m=msg: messagebox.showerror(
                                "Dependency Setup Failed",
                                f"Could not finish installing libraries for {label}:\n\n{m[-600:]}",
                                parent=dialog,
                            )
                        )
                except Exception as exc:
                    err_str = str(exc)
                    append_log(f"[Error] {err_str}")
                    set_status(f"Setup error: {err_str[:60]}", "#e74c3c")
                finally:
                    state["busy_install"] = False

            threading.Thread(target=_install_worker, daemon=True).start()

        def prompt_auto_dependency_setup(installed_root, deps_info, source_label, on_ready=None):
            specs = deps_info.get("pip_specs", [])
            if not specs:
                return

            has_venv = pr.has_plugin_venv(installed_root, plugin_dir=plugin_dir)
            sources = []
            if deps_info.get("req_files"):
                sources.append("requirements.txt")
            if deps_info.get("manifest_specs"):
                sources.append("plugin manifest")
            if deps_info.get("inferred_specs"):
                sources.append("Python import scan")
            src_note = ", ".join(sources) if sources else "plugin metadata"

            preview_list = "\n".join(f"  • {s}" for s in specs[:12])
            if len(specs) > 12:
                preview_list += f"\n  • ... and {len(specs) - 12} more"

            env_desc = (
                "install them into this plugin's isolated environment (.venv)"
                if has_venv
                else "automatically create a dedicated isolated environment (.venv) for this plugin and install them"
            )

            def _ask():
                ans = messagebox.askyesno(
                    "Install Plugin Libraries?",
                    f"Plugin {source_label} requires {len(specs)} library package(s) (detected via {src_note}):\n\n"
                    f"{preview_list}\n\n"
                    f"Would you like to {env_desc} now?\n"
                    "(This keeps the main MedImgAnnotator tool completely unaffected.)",
                    parent=dialog,
                )
                if ans:
                    run_managed_env_setup(installed_root, deps_info, source_label, on_success=on_ready)

            _ui(_ask)

        def launch_now(target_p, btn_widget=None, py_override=None):
            if btn_widget is not None:
                _ui(lambda: btn_widget.configure(text="Running...", state="disabled"))

            def _run_worker():
                try:
                    ctx = self._build_plugin_context_env()
                    py_exec = py_override or get_plugin_interp(target_p)
                    pr.launch_plugin_process(target_p, py_exec, context_vars=ctx)
                except Exception as err:
                    err_s = str(err)
                    _ui(lambda m=err_s: messagebox.showerror("Run Failure", f"Could not launch plugin:\n{m}", parent=dialog))
                finally:
                    if btn_widget is not None:
                        try:
                            if dialog.winfo_exists():
                                dialog.after(
                                    800,
                                    lambda: btn_widget.configure(text="Run", state="normal")
                                    if dialog.winfo_exists() and btn_widget.winfo_exists()
                                    else None,
                                )
                        except Exception:
                            pass

            threading.Thread(target=_run_worker, daemon=True).start()

        def handle_run_plugin(target_p, plugin_root, display_name, btn_widget):
            if not target_p.lower().endswith(".py"):
                launch_now(target_p, btn_widget=btn_widget)
                return

            btn_widget.configure(text="Checking...", state="disabled")

            def _preflight_worker():
                try:
                    deps = pr.detect_plugin_dependencies(target_p, plugin_dir=plugin_dir)
                    specs = deps.get("pip_specs", [])
                    py_exec = get_plugin_interp(target_p)
                    if specs:
                        probe = pr.check_missing_packages(py_exec, specs)
                        missing = probe.get("missing", [])
                    else:
                        missing = []
                except Exception:
                    deps = {"pip_specs": [], "req_files": [], "pip_options": []}
                    missing = []

                if not missing:
                    launch_now(target_p, btn_widget=btn_widget)
                    return

                def _prompt_missing():
                    if btn_widget.winfo_exists():
                        btn_widget.configure(text="Run", state="normal")
                    preview = "\n".join(f"  • {m}" for m in missing[:10])
                    if len(missing) > 10:
                        preview += f"\n  • ... and {len(missing) - 10} more"
                    ans = messagebox.askyesno(
                        "Missing Plugin Libraries",
                        f"'{display_name}' requires libraries not found in its environment:\n\n"
                        f"{preview}\n\n"
                        "Would you like to automatically set up an isolated environment (.venv) "
                        "and install these libraries before running?",
                        parent=dialog,
                    )
                    if ans:
                        run_managed_env_setup(
                            plugin_root,
                            deps,
                            f"'{display_name}'",
                            on_success=lambda py: launch_now(target_p, btn_widget=btn_widget, py_override=py),
                        )

                _ui(_prompt_missing)

            threading.Thread(target=_preflight_worker, daemon=True).start()

        def handle_remove_plugin(target_p, display_name):
            ans = messagebox.askyesno(
                "Remove Plugin?",
                f"Remove plugin '{display_name}' and its isolated folder/environment?\n\n"
                "This only deletes files inside MedImgAnnotator_Plugins and will not affect the main app.",
                parent=dialog,
            )
            if not ans:
                return
            try:
                pr.uninstall_plugin(target_p, plugin_dir)
                refresh_list(status_override=f"Removed plugin '{display_name}'.", force_rescan=True)
            except Exception as exc:
                messagebox.showerror("Remove Error", f"Could not remove plugin:\n{exc}", parent=dialog)

        def handle_remove_totalseg():
            ans = messagebox.askyesno(
                "Remove TotalSegmentator Plugin?",
                f"Remove TotalSegmentator and its isolated environment (.venv)?\n\n"
                f"{ts.get_totalseg_plugin_root(plugin_dir)}\n\n"
                "This only deletes files inside MedImgAnnotator_Plugins and will not affect the main app.",
                parent=dialog,
            )
            if not ans:
                return
            try:
                ts.uninstall_totalsegmentator(plugin_dir)
                refresh_list(status_override="Removed TotalSegmentator plugin.", force_rescan=True)
            except Exception as exc:
                messagebox.showerror("Remove Error", f"Could not remove TotalSegmentator:\n{exc}", parent=dialog)

        def populate_ui(entries, ts_status=None, status_override=None):
            if not dialog.winfo_exists():
                return
            state["last_entries"] = entries
            for widget in scroll_frame.winfo_children():
                widget.destroy()

            ts_installed = bool(ts_status and ts_status.get("installed"))
            total_installed = len(entries) + (1 if ts_installed else 0)
            if status_override:
                lbl_status.configure(text=status_override, text_color="#2fa572")
            else:
                lbl_status.configure(
                    text=f"{total_installed} installed plugin(s) in {plugin_dir}",
                    text_color="#8a94a0",
                )

            # Featured MITK-style TotalSegmentator AI Plugin Card
            ts_card = ctk.CTkFrame(
                scroll_frame,
                fg_color="#1d2630",
                corner_radius=8,
                border_width=1,
                border_color="#2e4a66",
            )
            ts_card.pack(fill=tk.X, pady=(4, 8), padx=4)

            ts_info = ctk.CTkFrame(ts_card, fg_color="transparent")
            ts_info.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=8)

            ctk.CTkLabel(
                ts_info,
                text="TotalSegmentator  [AI Multi-Organ Segmentation Plugin]",
                anchor="w",
                font=("Segoe UI", 11, "bold"),
                text_color="#e8f1fb",
            ).pack(fill=tk.X)

            hw_summary = (ts_status or {}).get("hardware", {}).get("summary", "CPU")
            if ts_installed:
                accel = (
                    f"CUDA GPU ({ts_status.get('gpu_name') or 'GPU'})"
                    if ts_status.get("cuda_available")
                    else ("Apple MPS" if ts_status.get("mps_available") else "CPU")
                )
                ver_tag = f"v{ts_status['version']} • " if ts_status.get("version") else ""
                ts_sub = f"✓ Installed ({ver_tag}Isolated .venv) • {accel} • 117 CT / 50 MRI structures"
                ts_sub_color = "#2fa572"
            else:
                ts_sub = f"Not Installed • 1-Click Isolated Setup (.venv) • Detected: {hw_summary}"
                ts_sub_color = "#f0ad4e"

            ctk.CTkLabel(
                ts_info,
                text=ts_sub,
                anchor="w",
                font=("Segoe UI", 9),
                text_color=ts_sub_color,
            ).pack(fill=tk.X)

            ts_btns = ctk.CTkFrame(ts_card, fg_color="transparent")
            ts_btns.pack(side=tk.RIGHT, padx=8, pady=8)

            if ts_installed:
                ctk.CTkButton(
                    ts_btns,
                    text="Use TotalSegmentator",
                    width=145,
                    height=28,
                    fg_color="#1f6aa5",
                    hover_color="#144870",
                    font=("Segoe UI", 10, "bold"),
                    command=lambda: self.open_totalsegmentator_dialog(
                        auto_start_install=False, on_status_change=refresh_list
                    ),
                ).pack(side=tk.LEFT, padx=2)
                ctk.CTkButton(
                    ts_btns,
                    text="Remove",
                    width=62,
                    height=28,
                    fg_color="#5c2b2b",
                    hover_color="#8c2f2f",
                    command=handle_remove_totalseg,
                ).pack(side=tk.LEFT, padx=2)
            else:
                ctk.CTkButton(
                    ts_btns,
                    text="1-Click Install",
                    width=112,
                    height=28,
                    fg_color="#2e7d32",
                    hover_color="#1b5e20",
                    font=("Segoe UI", 10, "bold"),
                    command=lambda: self.open_totalsegmentator_dialog(
                        auto_start_install=True, on_status_change=refresh_list
                    ),
                ).pack(side=tk.LEFT, padx=2)
                ctk.CTkButton(
                    ts_btns,
                    text="Options",
                    width=66,
                    height=28,
                    fg_color="#3a3f45",
                    hover_color="#4c5259",
                    command=lambda: self.open_totalsegmentator_dialog(
                        auto_start_install=False, on_status_change=refresh_list
                    ),
                ).pack(side=tk.LEFT, padx=2)

            ctk.CTkLabel(
                scroll_frame,
                text=f"Custom Plugins ({len(entries)})",
                anchor="w",
                font=("Segoe UI", 10, "bold"),
                text_color="#8a94a0",
            ).pack(fill=tk.X, padx=6, pady=(2, 2))

            if not entries:
                ctk.CTkLabel(
                    scroll_frame,
                    text="No custom plugins installed yet.\nUse 'Install File / Zip' or 'Install Folder' to add more isolated plugins.",
                    text_color="gray",
                    font=("Segoe UI", 10),
                ).pack(pady=24)
                return

            for entry in entries:
                file_name = entry["name"]
                full_path = entry["full_path"]
                rel_path = entry["rel_path"]
                plugin_root = entry["plugin_root"]
                is_py = entry["is_py"]
                has_venv = entry["has_venv"]
                deps = entry["deps"]
                missing = entry["missing"]

                card = ctk.CTkFrame(scroll_frame, fg_color="#25292e", corner_radius=6)
                card.pack(fill=tk.X, pady=4, padx=4)

                info_col = ctk.CTkFrame(card, fg_color="transparent")
                info_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=6)

                loc_info = os.path.dirname(rel_path) or "Root"
                ctk.CTkLabel(
                    info_col,
                    text=f"{file_name}  [{loc_info}]",
                    anchor="w",
                    font=("Segoe UI", 11, "bold"),
                ).pack(fill=tk.X)

                if not is_py:
                    sub_text = "Native Executable • Isolated Plugin Folder"
                    sub_color = "#8a94a0"
                elif missing:
                    miss_preview = ", ".join(missing[:4]) + ("..." if len(missing) > 4 else "")
                    env_tag = "Isolated Env" if has_venv else "Needs Env Setup"
                    sub_text = f"⚠ {env_tag} • Missing {len(missing)} pkg(s): {miss_preview}"
                    sub_color = "#f0ad4e"
                elif has_venv:
                    sub_text = "✓ Isolated Env (.venv) • Dependencies Ready"
                    sub_color = "#2fa572"
                elif deps.get("pip_specs"):
                    sub_text = f"Host Python • {len(deps['pip_specs'])} req(s) satisfied (click Setup Env to isolate)"
                    sub_color = "#6cb4ee"
                else:
                    sub_text = "✓ Ready • Standard Library Only"
                    sub_color = "#2fa572"

                ctk.CTkLabel(
                    info_col,
                    text=sub_text,
                    anchor="w",
                    font=("Segoe UI", 9),
                    text_color=sub_color,
                ).pack(fill=tk.X)

                btn_col = ctk.CTkFrame(card, fg_color="transparent")
                btn_col.pack(side=tk.RIGHT, padx=8, pady=6)

                btn_run = ctk.CTkButton(
                    btn_col, text="Run", width=56, height=26, fg_color="#1f6aa5", hover_color="#144870"
                )
                btn_run.pack(side=tk.LEFT, padx=2)
                btn_run.configure(
                    command=lambda tp=full_path, prt=plugin_root, nm=file_name, b=btn_run: handle_run_plugin(
                        tp, prt, nm, b
                    )
                )

                if is_py:
                    dep_label = "Install Deps" if missing else "Setup Env"
                    dep_fg = "#d97706" if missing else "#455a64"
                    dep_hover = "#b45309" if missing else "#37474f"
                    btn_deps = ctk.CTkButton(
                        btn_col, text=dep_label, width=82, height=26, fg_color=dep_fg, hover_color=dep_hover
                    )
                    btn_deps.pack(side=tk.LEFT, padx=2)
                    btn_deps.configure(
                        command=lambda prt=plugin_root, d=deps, nm=file_name: run_managed_env_setup(
                            prt, d, f"'{nm}'"
                        )
                    )

                btn_rm = ctk.CTkButton(
                    btn_col, text="Remove", width=62, height=26, fg_color="#5c2b2b", hover_color="#8c2f2f"
                )
                btn_rm.pack(side=tk.LEFT, padx=2)
                btn_rm.configure(command=lambda tp=full_path, nm=file_name: handle_remove_plugin(tp, nm))

        def refresh_list(status_override=None, force_rescan=False):
            os.makedirs(plugin_dir, exist_ok=True)

            # Fast path: render previously installed plugins immediately from disk cache (zero subprocesses!)
            if not force_rescan:
                entries, uncached, has_cache = pr.get_cached_custom_plugins(
                    plugin_dir,
                    skip_predicate=lambda p: ts.is_totalseg_plugin_path(p, plugin_dir=plugin_dir),
                )
                ts_cached = ts.get_cached_totalseg_status(plugin_dir)

                if ts_cached is not None and has_cache and not uncached:
                    populate_ui(entries, ts_cached, status_override)
                    return

                # Show everything already known right away so the user never stares at a blank "Scanning..." screen
                if ts_cached is not None or entries:
                    populate_ui(entries, ts_cached, status_override or "Checking newly added plugin(s)...")
                else:
                    if not status_override:
                        lbl_status.configure(text="Initial plugin check (cached for instant future opens)...", text_color="#1f6aa5")
                    for widget in scroll_frame.winfo_children():
                        widget.destroy()
                    ctk.CTkLabel(scroll_frame, text="Loading installed plugins...", text_color="gray").pack(pady=40)

                def _partial_probe_worker():
                    ts_st = ts_cached
                    if ts_st is None:
                        try:
                            ts_st = ts.get_totalseg_status(plugin_dir, use_cache=False)
                        except Exception as ts_err:
                            print(f"TotalSegmentator status check note: {ts_err}")
                    try:
                        if uncached:
                            host_py = get_interpreter_cached()
                            probe_cache = {}
                            for entry in uncached:
                                specs = entry["deps"].get("pip_specs", [])
                                if specs:
                                    interp = pr.get_plugin_interpreter(
                                        entry["full_path"], default_interpreter=host_py, plugin_dir=plugin_dir
                                    )
                                    cache_key = (interp, tuple(specs))
                                    if cache_key not in probe_cache:
                                        probe_cache[cache_key] = pr.check_missing_packages(interp, specs).get("missing", [])
                                    entry["missing"] = probe_cache[cache_key]
                        pr.save_custom_plugins_cache(plugin_dir, entries)
                    except Exception as e:
                        print(f"Plugin cache update note: {e}")
                    _ui(lambda: populate_ui(entries, ts_st, status_override))

                threading.Thread(target=_partial_probe_worker, daemon=True).start()
                return

            # Full rescan (explicit Refresh button or right after Install / Remove / Setup Env)
            if not status_override:
                lbl_status.configure(text="Refreshing plugins and checking environments...", text_color="#1f6aa5")

            def _scan_worker():
                entries = []
                ts_status = None
                try:
                    ts_status = ts.get_totalseg_status(plugin_dir, use_cache=False)
                except Exception as ts_err:
                    print(f"TotalSegmentator status check note: {ts_err}")
                try:
                    runnables = pr.scan_plugins(plugin_dir)
                    host_py = get_interpreter_cached()
                    probe_cache = {}
                    for file_name, full_path, rel_path in runnables:
                        if ts.is_totalseg_plugin_path(full_path, plugin_dir=plugin_dir):
                            continue
                        is_py = full_path.lower().endswith(".py")
                        plugin_root = pr.get_plugin_root_dir(full_path, plugin_dir=plugin_dir)
                        has_venv = pr.has_plugin_venv(full_path, plugin_dir=plugin_dir) if is_py else False
                        deps = pr.detect_plugin_dependencies(full_path, plugin_dir=plugin_dir) if is_py else {"pip_specs": []}
                        missing = []
                        if is_py and deps.get("pip_specs"):
                            interp = pr.get_plugin_interpreter(full_path, default_interpreter=host_py, plugin_dir=plugin_dir)
                            cache_key = (interp, tuple(deps["pip_specs"]))
                            if cache_key not in probe_cache:
                                probe_cache[cache_key] = pr.check_missing_packages(interp, deps["pip_specs"]).get("missing", [])
                            missing = probe_cache[cache_key]
                        entries.append(
                            {
                                "name": file_name,
                                "full_path": full_path,
                                "rel_path": rel_path,
                                "plugin_root": plugin_root,
                                "is_py": is_py,
                                "has_venv": has_venv,
                                "deps": deps,
                                "missing": missing,
                            }
                        )
                    pr.save_custom_plugins_cache(plugin_dir, entries)
                except Exception as e:
                    print(f"Plugin scan error: {e}")
                _ui(lambda: populate_ui(entries, ts_status, status_override))

            threading.Thread(target=_scan_worker, daemon=True).start()

        dialog._refresh_func = refresh_list

        def install_file():
            selected_file = filedialog.askopenfilename(
                title="Select Plugin File or Archive",
                filetypes=[
                    ("Plugin Files & Archives", "*.zip;*.py;*.exe;*.bat;*.cmd;*.tar.gz;*.tgz"),
                    ("Zip Archives (*.zip)", "*.zip"),
                    ("Python Scripts (*.py)", "*.py"),
                    ("Executables (*.exe;*.bat;*.cmd)", "*.exe;*.bat;*.cmd"),
                    ("All Files", "*.*"),
                ],
                parent=dialog,
            )
            if not selected_file:
                return

            selected_file = os.path.normpath(os.path.abspath(selected_file))
            base_name = os.path.basename(selected_file)
            lbl_status.configure(text=f"Installing '{base_name}' into isolated plugin folder...", text_color="#1f6aa5")

            def _worker():
                try:
                    info = pr.install_plugin(selected_file, plugin_dir)
                    installed_root = info["installed_root"]
                    deps = info["deps"]
                    _ui(
                        lambda: refresh_list(
                            status_override=f"✓ Installed '{base_name}' successfully!", force_rescan=True
                        )
                    )
                    if deps.get("pip_specs"):
                        prompt_auto_dependency_setup(installed_root, deps, f"'{base_name}'")
                except Exception as ex:
                    err_msg = str(ex)
                    set_status(f"Install error: {err_msg[:60]}", "#e74c3c")
                    _ui(lambda m=err_msg: messagebox.showerror("Install Error", m, parent=dialog))

            threading.Thread(target=_worker, daemon=True).start()

        def install_folder():
            selected_dir = filedialog.askdirectory(
                title="Select Plugin Folder (Contains Scripts, Models, Requirements, etc.)", parent=dialog
            )
            if not selected_dir:
                return

            selected_dir = os.path.normpath(os.path.abspath(selected_dir))
            folder_name = os.path.basename(selected_dir)
            lbl_status.configure(text=f"Installing folder '{folder_name}'...", text_color="#1f6aa5")

            def _worker():
                try:
                    info = pr.install_plugin_folder(selected_dir, plugin_dir)
                    installed_root = info["installed_root"]
                    deps = info["deps"]
                    _ui(
                        lambda: refresh_list(
                            status_override=f"✓ Installed folder '{folder_name}' successfully!", force_rescan=True
                        )
                    )
                    if deps.get("pip_specs"):
                        prompt_auto_dependency_setup(installed_root, deps, f"folder '{folder_name}'")
                except Exception as ex:
                    err_msg = str(ex)
                    set_status(f"Install error: {err_msg[:60]}", "#e74c3c")
                    _ui(lambda m=err_msg: messagebox.showerror("Install Error", m, parent=dialog))

            threading.Thread(target=_worker, daemon=True).start()

        def open_folder():
            try:
                os.makedirs(plugin_dir, exist_ok=True)
                if hasattr(os, "startfile"):
                    os.startfile(plugin_dir)
                elif os.name == "posix":
                    opener = "open" if os.uname().sysname == "Darwin" else "xdg-open"
                    subprocess.Popen([opener, plugin_dir])
            except Exception:
                pass

        def prompt_install_package():
            py_entries = [e for e in state["last_entries"] if e["is_py"]]
            target_options = {}
            for e in py_entries:
                folder_tag = os.path.basename(e["plugin_root"]) or e["name"]
                label_key = f"{e['name']} ({folder_tag})"
                target_options[label_key] = (e["plugin_root"], f"'{e['name']}'")
            shared_label = "Shared Isolated Plugin Env (_shared_env)"
            target_options[shared_label] = (os.path.join(plugin_dir, "_shared_env"), "Shared Plugin Env")

            sub = ctk.CTkToplevel(dialog)
            sub.title("Install Python Library")
            sub.geometry("460x220")
            sub.grab_set()
            self._bring_window_to_front(sub)

            ctk.CTkLabel(
                sub,
                text="Target Isolated Environment:",
                font=("Segoe UI", 11, "bold"),
                anchor="w",
            ).pack(fill=tk.X, padx=16, pady=(14, 2))

            option_keys = list(target_options.keys())
            target_var = tk.StringVar(value=option_keys[0])
            ctk.CTkOptionMenu(sub, values=option_keys, variable=target_var).pack(fill=tk.X, padx=16, pady=(0, 10))

            ctk.CTkLabel(
                sub,
                text="Package name(s) (e.g. monai einops) or path to requirements.txt:",
                font=("Segoe UI", 10),
                anchor="w",
            ).pack(fill=tk.X, padx=16, pady=(2, 2))

            entry_pkg = ctk.CTkEntry(sub, placeholder_text="e.g. monai, einops, nnunetv2")
            entry_pkg.pack(fill=tk.X, padx=16, pady=(0, 14))
            entry_pkg.focus_set()

            def _confirm(_event=None):
                pkg_str = entry_pkg.get().strip()
                if not pkg_str:
                    return
                chosen_root, chosen_label = target_options[target_var.get()]
                sub.destroy()
                is_req = os.path.isfile(pkg_str)
                specs = [] if is_req else [p.strip() for p in pkg_str.replace(",", " ").split() if p.strip()]
                deps_payload = {
                    "req_files": [pkg_str] if is_req else [],
                    "pip_specs": specs,
                    "pip_options": [],
                }
                run_managed_env_setup(chosen_root, deps_payload, chosen_label, use_isolated_venv=True)

            entry_pkg.bind("<Return>", _confirm)

            row_btns = ctk.CTkFrame(sub, fg_color="transparent")
            row_btns.pack(fill=tk.X, padx=16, pady=(0, 10))
            ctk.CTkButton(row_btns, text="Install", width=100, fg_color="#2e7d32", hover_color="#1b5e20", command=_confirm).pack(
                side=tk.RIGHT, padx=(6, 0)
            )
            ctk.CTkButton(row_btns, text="Cancel", width=80, fg_color="#3a3f45", hover_color="#2a2e32", command=sub.destroy).pack(
                side=tk.RIGHT
            )

        bottom_layout = ctk.CTkFrame(dialog, fg_color="transparent")
        bottom_layout.pack(fill=tk.X, pady=12, padx=12)

        ctk.CTkButton(bottom_layout, text="Install File / Zip", command=install_file, width=120, height=32).pack(
            side=tk.LEFT, padx=3, expand=True
        )
        ctk.CTkButton(bottom_layout, text="Install Folder", command=install_folder, width=105, height=32).pack(
            side=tk.LEFT, padx=3, expand=True
        )
        ctk.CTkButton(
            bottom_layout,
            text="Install Pip Library",
            command=prompt_install_package,
            width=125,
            height=32,
            fg_color="#2e7d32",
            hover_color="#1b5e20",
        ).pack(side=tk.LEFT, padx=3, expand=True)
        ctk.CTkButton(
            bottom_layout,
            text="Refresh",
            command=lambda: refresh_list(force_rescan=True),
            width=70,
            height=32,
            fg_color="#3a3f45",
            hover_color="#2a2e32",
        ).pack(side=tk.LEFT, padx=3, expand=True)
        ctk.CTkButton(
            bottom_layout,
            text="Open Folder",
            command=open_folder,
            width=95,
            height=32,
            fg_color="#3a3f45",
            hover_color="#2a2e32",
        ).pack(side=tk.LEFT, padx=3, expand=True)
        ctk.CTkButton(
            bottom_layout,
            text="Close",
            command=dialog.destroy,
            width=62,
            height=32,
            fg_color="#3a3f45",
            hover_color="#2a2e32",
        ).pack(side=tk.LEFT, padx=3, expand=True)

        refresh_list()
