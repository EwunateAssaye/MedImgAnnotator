"""
Unified single-panel dialog allowing selection of either a folder (batch) or a single image/mask file.
"""

from medimg_annotator.imports import ctk, ctypes, datetime, filedialog, os, sys, tk, ttk

from medimg_annotator.core import image_io as uio

class UniversalInputDialog(ctk.CTkToplevel):
    """
    Universal File & Folder Browser Dialog for MedImgAnnotator.
    Allows browsing both folders and files in a unified view:
      - Double-click on a folder: opens and navigates inside the folder.
      - Single-click on a folder: selects that folder (loads entire folder for batch processing on 'Select').
      - Double-click on a file: immediately selects and loads that single image.
      - Single-click on a file: selects that single image for processing.
      - If no item is selected, clicking 'Select' loads the currently opened folder for batch processing.
    """

    def __init__(self, parent, initial_dir=None, title="Select Input Folder or Image"):
        super().__init__(parent)
        self.title(title)
        self.geometry("820x560")
        self.minsize(680, 420)

        self.parent = parent
        self.result = None

        if initial_dir and os.path.exists(initial_dir):
            if os.path.isfile(initial_dir):
                self.current_dir = os.path.abspath(os.path.dirname(initial_dir))
            else:
                self.current_dir = os.path.abspath(initial_dir)
        else:
            self.current_dir = os.path.abspath(os.path.expanduser("~"))

        self.selected_target = None
        self.is_folder_selected = True
        self.is_mask_mode = "mask" in str(title).lower()
        self.supported_exts = tuple(uio.get_supported_extensions())

        self._init_ui()
        self._setup_style()
        self.navigate_to(self.current_dir)

        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.transient(parent)
        self.lift()
        self.attributes("-topmost", True)
        self.after(300, lambda: self.attributes("-topmost", False))
        self.grab_set()
        self.focus_force()

        self.update_idletasks()
        try:
            pw = parent.winfo_width()
            ph = parent.winfo_height()
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            w, h = 820, 560
            x = px + max(0, (pw - w) // 2)
            y = py + max(0, (ph - h) // 2)
            self.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            pass

        self.wait_window(self)

    def _setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "Custom.Treeview",
            background="#1e1e1e",
            foreground="#e0e0e0",
            fieldbackground="#1e1e1e",
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 10),
        )
        style.map(
            "Custom.Treeview",
            background=[("selected", "#1f6aa5")],
            foreground=[("selected", "#ffffff")],
        )
        style.configure(
            "Custom.Treeview.Heading",
            background="#2b2d30",
            foreground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
        )
        style.map("Custom.Treeview.Heading", background=[("active", "#3a3d40")])

    def _init_ui(self):
        top_frame = ctk.CTkFrame(self, fg_color="transparent")
        top_frame.pack(fill=tk.X, padx=10, pady=(10, 6))

        ctk.CTkButton(
            top_frame, text="▲ Up", width=60, command=self.go_up, fg_color="#3a3d40", hover_color="#4f5256"
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.entry_path = ctk.CTkEntry(top_frame, font=("Segoe UI", 11))
        self.entry_path.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.entry_path.bind("<Return>", lambda e: self.on_path_entered())

        ctk.CTkButton(
            top_frame, text="Go", width=45, command=self.on_path_entered, fg_color="#3a3d40", hover_color="#4f5256"
        ).pack(side=tk.LEFT, padx=(0, 6))

        ctk.CTkButton(
            top_frame,
            text="⟳",
            width=36,
            command=lambda: self.navigate_to(self.current_dir),
            fg_color="#3a3d40",
            hover_color="#4f5256",
        ).pack(side=tk.LEFT)

        mid_frame = ctk.CTkFrame(self, fg_color="transparent")
        mid_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        sidebar = ctk.CTkFrame(mid_frame, width=150, fg_color="#252526", corner_radius=6)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        sidebar.pack_propagate(False)

        ctk.CTkLabel(sidebar, text="Quick Access", font=("Segoe UI", 11, "bold"), text_color="#aaaaaa").pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        quick_places = [
            ("📁 Desktop", os.path.expanduser("~/Desktop")),
            ("📥 Downloads", os.path.expanduser("~/Downloads")),
            ("📄 Documents", os.path.expanduser("~/Documents")),
            ("🖼️ Pictures", os.path.expanduser("~/Pictures")),
        ]

        if sys.platform == "win32":
            from medimg_annotator.imports import string

            for drive in string.ascii_uppercase:
                dp = f"{drive}:\\"
                if os.path.exists(dp):
                    quick_places.append((f"💾 Drive ({drive}:)", dp))

        for label, path in quick_places:
            if os.path.exists(path):
                btn = ctk.CTkButton(
                    sidebar,
                    text=label,
                    anchor="w",
                    fg_color="transparent",
                    hover_color="#333333",
                    text_color="#dddddd",
                    height=28,
                    command=lambda p=path: self.navigate_to(p),
                )
                btn.pack(fill=tk.X, padx=4, pady=1)

        table_frame = ctk.CTkFrame(mid_frame, fg_color="#1e1e1e", corner_radius=6)
        table_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        columns = ("name", "type", "size", "date")
        self.tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", style="Custom.Treeview", selectmode="browse"
        )

        self.tree.heading("name", text="Name", anchor="w")
        self.tree.heading("type", text="Type", anchor="w")
        self.tree.heading("size", text="Size", anchor="e")
        self.tree.heading("date", text="Date Modified", anchor="w")

        self.tree.column("name", width=330, anchor="w")
        self.tree.column("type", width=120, anchor="w")
        self.tree.column("size", width=80, anchor="e")
        self.tree.column("date", width=130, anchor="w")

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0), pady=4)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 4), pady=4)

        self.tree.bind("<Double-Button-1>", self.on_double_click)
        self.tree.bind("<<TreeviewSelect>>", self.on_item_selected)

        bot_frame = ctk.CTkFrame(self, fg_color="transparent")
        bot_frame.pack(fill=tk.X, padx=10, pady=(6, 10))

        sel_row = ctk.CTkFrame(bot_frame, fg_color="transparent")
        sel_row.pack(fill=tk.X, pady=(0, 6))

        ctk.CTkLabel(sel_row, text="Selection:", font=("Segoe UI", 11, "bold"), width=70, anchor="w").pack(side=tk.LEFT)
        self.entry_selection = ctk.CTkEntry(sel_row, font=("Segoe UI", 11))
        self.entry_selection.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 8))
        self.entry_selection.bind("<Return>", lambda e: self.confirm_selection())

        self.lbl_status_hint = ctk.CTkLabel(
            bot_frame,
            text="Tip: Single-click folder to select entire folder; double-click folder to open inside.",
            font=("Segoe UI", 10),
            text_color="#00e5ff",
            anchor="w",
        )
        self.lbl_status_hint.pack(fill=tk.X, pady=(0, 6))

        btn_row = ctk.CTkFrame(bot_frame, fg_color="transparent")
        btn_row.pack(fill=tk.X)

        self.filter_var = tk.StringVar(value="All Supported Images & Volumes")
        ctk.CTkOptionMenu(
            btn_row,
            values=["All Supported Images & Volumes", "All Files (*.*)"],
            variable=self.filter_var,
            command=lambda v: self.refresh_items(),
            width=230,
            fg_color="#3a3d40",
        ).pack(side=tk.LEFT)

        ctk.CTkButton(
            btn_row, text="Cancel", width=80, command=self.cancel, fg_color="#444444", hover_color="#555555"
        ).pack(side=tk.RIGHT, padx=(6, 0))

        default_select_text = "Select Mask Folder" if self.is_mask_mode else "Select Folder"
        self.btn_select = ctk.CTkButton(
            btn_row,
            text=default_select_text,
            width=120,
            command=self.confirm_selection,
            fg_color="#1f6aa5",
            hover_color="#144870",
        )
        self.btn_select.pack(side=tk.RIGHT, padx=(6, 0))

        use_folder_txt = "📁 Use Current Mask Folder" if self.is_mask_mode else "📁 Use Current Folder (Batch)"
        self.btn_use_cur_dir = ctk.CTkButton(
            btn_row,
            text=use_folder_txt,
            width=190,
            command=self.confirm_current_folder,
            fg_color="#2b5b84",
            hover_color="#1d3f5d",
        )
        self.btn_use_cur_dir.pack(side=tk.RIGHT)

        self.bind("<Escape>", lambda e: self.cancel())

    def navigate_to(self, target_dir):
        """Change active directory and default current selection to that folder."""
        if not target_dir or not os.path.exists(target_dir):
            return
        if os.path.isfile(target_dir):
            target_dir = os.path.dirname(target_dir)

        self.current_dir = os.path.abspath(target_dir)
        self.entry_path.delete(0, tk.END)
        self.entry_path.insert(0, self.current_dir)

        self.selected_target = self.current_dir
        self.is_folder_selected = True
        self.entry_selection.delete(0, tk.END)
        self.entry_selection.insert(0, os.path.basename(self.current_dir) or self.current_dir)
        action_desc = "as Mask Folder" if self.is_mask_mode else "for Batch Processing"
        btn_action = "Select Mask Folder" if self.is_mask_mode else "Select Folder"
        self.btn_select.configure(text=btn_action)
        self.lbl_status_hint.configure(
            text=f"📁 Opened Folder: {os.path.basename(self.current_dir) or self.current_dir} (Click '{btn_action}' to use {action_desc})",
            text_color="#00e5ff",
        )

        self.refresh_items()

    def go_up(self):
        """Navigate to the parent directory."""
        parent_dir = os.path.dirname(self.current_dir)
        if parent_dir and parent_dir != self.current_dir and os.path.exists(parent_dir):
            self.navigate_to(parent_dir)

    def on_path_entered(self):
        """Navigate directly to an address bar path entered by the user."""
        entered = self.entry_path.get().strip()
        if os.path.exists(entered):
            self.navigate_to(entered)
        else:
            self.lbl_status_hint.configure(text=f"⚠️ Path not found: {entered}", text_color="#ff5555")

    def refresh_items(self):
        """Scan current_dir and populate the Treeview respecting active extension filter."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        show_all = self.filter_var.get() == "All Files (*.*)"
        folders = []
        files = []

        try:
            with os.scandir(self.current_dir) as entries:
                for entry in entries:
                    try:
                        name = entry.name
                        if name.startswith("$") or name.startswith("System Volume Information"):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stat = entry.stat()
                            mtime = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                            folders.append((name, entry.path, mtime))
                        elif entry.is_file(follow_symlinks=False):
                            lower_name = name.lower()
                            is_supp = any(lower_name.endswith(ext) for ext in self.supported_exts)
                            if show_all or is_supp:
                                stat = entry.stat()
                                size_str = self._format_size(stat.st_size)
                                mtime = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                                ftype = self._get_file_type(name)
                                files.append((name, entry.path, ftype, size_str, mtime))
                    except Exception:
                        continue
        except Exception as e:
            self.lbl_status_hint.configure(text=f"⚠️ Access error: {str(e)}", text_color="#ff5555")
            return

        folders.sort(key=lambda x: x[0].lower())
        files.sort(key=lambda x: x[0].lower())

        for name, fullpath, mtime in folders:
            item_id = self.tree.insert("", tk.END, values=(f"📁  {name}", "File folder", "", mtime))
            self.tree.item(item_id, tags=("folder", fullpath))

        for name, fullpath, ftype, size_str, mtime in files:
            icon = (
                "🖼️  "
                if any(ftype.startswith(k) for k in ("NIfTI", "PNG", "JPEG", "TIFF", "DICOM", "Bitmap", "WebP"))
                else "📄  "
            )
            item_id = self.tree.insert("", tk.END, values=(f"{icon}{name}", ftype, size_str, mtime))
            self.tree.item(item_id, tags=("file", fullpath))

    def _format_size(self, size_bytes):
        if size_bytes < 1024:
            return f"{size_bytes} B"
        if size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        if size_bytes < 1024 * 1024 * 1024:
            return f"{size_bytes / (1024 * 1024):.1f} MB"
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"

    def _get_file_type(self, filename):
        lower = filename.lower()
        for suffixes, label in (
            ((".nii.gz", ".nii"), "NIfTI Image"),
            ((".dcm",), "DICOM Image"),
            ((".png",), "PNG Image"),
            ((".jpg", ".jpeg"), "JPEG Image"),
            ((".tif", ".tiff"), "TIFF Image"),
            ((".bmp",), "Bitmap Image"),
            ((".webp",), "WebP Image"),
        ):
            if any(lower.endswith(s) for s in suffixes):
                return label
        ext = os.path.splitext(filename)[1].upper()
        return f"{ext[1:]} File" if ext else "File"

    def on_item_selected(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        tags = self.tree.item(sel[0], "tags")
        if not tags or len(tags) < 2:
            return

        item_type, full_path = tags[0], tags[1]
        self.selected_target = full_path
        base_name = os.path.basename(full_path)
        self.entry_selection.delete(0, tk.END)
        self.entry_selection.insert(0, base_name)

        if item_type == "folder":
            self.is_folder_selected = True
            action_desc = "as Mask Folder" if self.is_mask_mode else "for Batch Processing"
            self.lbl_status_hint.configure(
                text=f"📁 Selected Folder: {base_name} (Click 'Select' to use {action_desc}, or double-click to open)",
                text_color="#00ff66",
            )
            self.btn_select.configure(text="Select Folder")
        else:
            self.is_folder_selected = False
            item_desc = "this mask file" if self.is_mask_mode else "this single image"
            btn_txt = "Select Mask" if self.is_mask_mode else "Select Image"
            self.lbl_status_hint.configure(
                text=f"📄 Selected File: {base_name} (Click 'Select' or double-click to choose {item_desc})",
                text_color="#00e5ff",
            )
            self.btn_select.configure(text=btn_txt)

    def on_double_click(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        tags = self.tree.item(sel[0], "tags")
        if not tags or len(tags) < 2:
            return

        item_type, full_path = tags[0], tags[1]
        if item_type == "folder":
            self.navigate_to(full_path)
        else:
            self.selected_target = full_path
            self.is_folder_selected = False
            self.confirm_selection()

    def confirm_selection(self):
        user_text = self.entry_selection.get().strip()
        candidate = None

        if user_text:
            if user_text == self.current_dir or user_text == os.path.basename(self.current_dir):
                candidate = self.current_dir
            elif self.selected_target and user_text == os.path.basename(self.selected_target):
                candidate = self.selected_target
            elif os.path.exists(user_text):
                candidate = os.path.abspath(user_text)
            else:
                direct_candidate = os.path.join(self.current_dir, user_text)
                if os.path.exists(direct_candidate):
                    candidate = direct_candidate

        if candidate is None:
            candidate = self.selected_target or self.current_dir

        if not os.path.exists(candidate):
            self.lbl_status_hint.configure(text=f"⚠️ Selection does not exist: {candidate}", text_color="#ff5555")
            return

        self.result = {"path": os.path.abspath(candidate), "is_folder": os.path.isdir(candidate)}
        self._close_dialog()

    def confirm_current_folder(self):
        if self.current_dir and os.path.exists(self.current_dir) and os.path.isdir(self.current_dir):
            self.result = {"path": os.path.abspath(self.current_dir), "is_folder": True}
            self._close_dialog()

    def cancel(self):
        self.result = None
        self._close_dialog()

    def _close_dialog(self):
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()

    def get_result(self):
        """Return {'path': str, 'is_folder': bool} or None if cancelled."""
        return self.result


_CLSCTX_INPROC_SERVER = 1
_COINIT_APARTMENTTHREADED = 2
_SIGDN_FILESYSPATH = 0x80058000
_SFGAO_STREAM = 0x00400000
_SFGAO_FOLDER = 0x20000000
_FOS_FORCEFILESYSTEM = 0x00000040
_FOS_PATHMUSTEXIST = 0x00000800
_FOS_FILEMUSTEXIST = 0x00001000
_HR_CANCELLED = -2147023673       # HRESULT_FROM_WIN32(ERROR_CANCELLED) 0x800704C7
_HR_E_FAIL = -2147467259          # 0x80004005
_HR_E_NOINTERFACE = -2147467262   # 0x80004002
_HR_E_NOTIMPL = -2147467263       # 0x80004001


def _win32_make_guid(guid_str):
    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    ole32 = ctypes.windll.ole32
    ole32.IIDFromString.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
    ole32.IIDFromString.restype = ctypes.c_long
    guid = _GUID()
    hr = ole32.IIDFromString(guid_str, ctypes.byref(guid))
    if hr != 0:
        raise OSError(f"IIDFromString failed for {guid_str}: {hex(hr & 0xFFFFFFFF)}")
    return guid


def _com_vtable_fn(obj_ptr, index, restype, *argtypes):
    vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[index])


def _com_release(obj_ptr):
    if obj_ptr:
        _com_vtable_fn(obj_ptr, 2, ctypes.c_ulong)(obj_ptr)


def _shell_item_to_path(psi_ptr):
    if not psi_ptr:
        return None
    ole32 = ctypes.windll.ole32
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None
    ppsz = ctypes.c_void_p()
    hr = _com_vtable_fn(psi_ptr, 5, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(
        psi_ptr, _SIGDN_FILESYSPATH, ctypes.byref(ppsz)
    )
    if hr != 0 or not ppsz.value:
        return None
    try:
        return ctypes.wstring_at(ppsz.value)
    finally:
        ole32.CoTaskMemFree(ppsz.value)


def _shell_item_is_folder(psi_ptr):
    if not psi_ptr:
        return False
    # Windows 11 sets SFGAO_FOLDER | SFGAO_STREAM on .gz/.zip/.tar archives.
    # Always trust the filesystem path when available, and exclude SFGAO_STREAM otherwise.
    path = _shell_item_to_path(psi_ptr)
    if path:
        return os.path.isdir(path)
    attrs = ctypes.c_uint32(0)
    mask = _SFGAO_FOLDER | _SFGAO_STREAM
    hr = _com_vtable_fn(psi_ptr, 6, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))(
        psi_ptr, mask, ctypes.byref(attrs)
    )
    return hr >= 0 and bool(attrs.value & _SFGAO_FOLDER) and not bool(attrs.value & _SFGAO_STREAM)


class _Win32DialogEventSink:
    """COM event sink handling the native 'Select Folder' button and archive-file guards on IFileOpenDialog."""

    BTN_SELECT_FOLDER = 1001

    def __init__(self, pfd):
        self.pfd = pfd
        self.refcount = 1
        self.chosen_path = None

        qi_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        addref_t = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
        ev1_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)
        ev2_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        ev3_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        ctrl_item_t = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32
        )
        ctrl_btn_t = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
        ctrl_chk_t = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
        )

        self._cb_qi = qi_t(self._query_interface)
        self._cb_addref = addref_t(self._add_ref)
        self._cb_release = addref_t(self._release)
        self._cb_file_ok = ev1_t(lambda _t, _p: 0)
        self._cb_folder_changing = ev2_t(self._on_folder_changing)
        self._cb_folder_change = ev1_t(lambda _t, _p: 0)
        self._cb_selection_change = ev1_t(lambda _t, _p: 0)
        self._cb_share_violation = ev3_t(lambda _t, _p, _psi, _r: _HR_E_NOTIMPL)
        self._cb_type_change = ev1_t(lambda _t, _p: 0)
        self._cb_overwrite = ev3_t(lambda _t, _p, _psi, _r: _HR_E_NOTIMPL)

        self._cb_item_selected = ctrl_item_t(lambda _t, _c, _cid, _iid: 0)
        self._cb_button_clicked = ctrl_btn_t(self._on_button_clicked)
        self._cb_check_toggled = ctrl_chk_t(lambda _t, _c, _cid, _chk: 0)
        self._cb_ctrl_activating = ctrl_btn_t(lambda _t, _c, _cid: 0)

        self._events_vtbl = (ctypes.c_void_p * 10)(
            ctypes.cast(self._cb_qi, ctypes.c_void_p),
            ctypes.cast(self._cb_addref, ctypes.c_void_p),
            ctypes.cast(self._cb_release, ctypes.c_void_p),
            ctypes.cast(self._cb_file_ok, ctypes.c_void_p),
            ctypes.cast(self._cb_folder_changing, ctypes.c_void_p),
            ctypes.cast(self._cb_folder_change, ctypes.c_void_p),
            ctypes.cast(self._cb_selection_change, ctypes.c_void_p),
            ctypes.cast(self._cb_share_violation, ctypes.c_void_p),
            ctypes.cast(self._cb_type_change, ctypes.c_void_p),
            ctypes.cast(self._cb_overwrite, ctypes.c_void_p),
        )
        self._ctrl_vtbl = (ctypes.c_void_p * 7)(
            ctypes.cast(self._cb_qi, ctypes.c_void_p),
            ctypes.cast(self._cb_addref, ctypes.c_void_p),
            ctypes.cast(self._cb_release, ctypes.c_void_p),
            ctypes.cast(self._cb_item_selected, ctypes.c_void_p),
            ctypes.cast(self._cb_button_clicked, ctypes.c_void_p),
            ctypes.cast(self._cb_check_toggled, ctypes.c_void_p),
            ctypes.cast(self._cb_ctrl_activating, ctypes.c_void_p),
        )
        self._events_obj = ctypes.c_void_p(ctypes.addressof(self._events_vtbl))
        self._ctrl_obj = ctypes.c_void_p(ctypes.addressof(self._ctrl_vtbl))
        self.events_ptr = ctypes.addressof(self._events_obj)
        self.ctrl_ptr = ctypes.addressof(self._ctrl_obj)

        self._b_iunknown = bytes(_win32_make_guid("{00000000-0000-0000-C000-000000000046}"))
        self._b_events = bytes(_win32_make_guid("{973510db-7d7f-452b-8975-74a85828d354}"))
        self._b_ctrl = bytes(_win32_make_guid("{36116642-D713-4b97-9B83-7484A9D00433}"))

    def _query_interface(self, _this, riid_ptr, ppv_ptr):
        req = ctypes.string_at(riid_ptr, 16)
        out = ctypes.cast(ppv_ptr, ctypes.POINTER(ctypes.c_void_p))
        if req == self._b_iunknown or req == self._b_events:
            self.refcount += 1
            out[0] = self.events_ptr
            return 0
        if req == self._b_ctrl:
            self.refcount += 1
            out[0] = self.ctrl_ptr
            return 0
        out[0] = 0
        return _HR_E_NOINTERFACE

    def _add_ref(self, _this):
        self.refcount += 1
        return self.refcount

    def _release(self, _this):
        self.refcount -= 1
        return max(0, self.refcount)

    def _on_folder_changing(self, _this, _pfd, psi_folder):
        # On Windows 11, double-clicking or opening a .nii.gz archive may try to browse inside it.
        # Intercept real files and immediately select that single file instead of browsing inside.
        if psi_folder:
            path = _shell_item_to_path(psi_folder)
            if path and os.path.isfile(path) and not os.path.isdir(path):
                self.chosen_path = path
                _com_vtable_fn(self.pfd, 23, ctypes.c_long, ctypes.c_long)(self.pfd, _HR_CANCELLED)
                return _HR_E_FAIL
        return 0

    def _on_button_clicked(self, _this, _pfdc, dw_id):
        if dw_id != self.BTN_SELECT_FOLDER:
            return 0
        chosen = None
        psi_sel = ctypes.c_void_p()
        hr_sel = _com_vtable_fn(self.pfd, 14, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
            self.pfd, ctypes.byref(psi_sel)
        )
        if hr_sel == 0 and psi_sel.value:
            try:
                sel_path = _shell_item_to_path(psi_sel.value)
                if sel_path and os.path.exists(sel_path):
                    chosen = sel_path
            finally:
                _com_release(psi_sel.value)
        if not chosen:
            psi_dir = ctypes.c_void_p()
            hr_dir = _com_vtable_fn(self.pfd, 13, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                self.pfd, ctypes.byref(psi_dir)
            )
            if hr_dir == 0 and psi_dir.value:
                try:
                    dir_path = _shell_item_to_path(psi_dir.value)
                    if dir_path and os.path.exists(dir_path):
                        chosen = dir_path
                finally:
                    _com_release(psi_dir.value)
        if chosen:
            self.chosen_path = chosen
            _com_vtable_fn(self.pfd, 23, ctypes.c_long, ctypes.c_long)(self.pfd, _HR_CANCELLED)
        return 0


def _win32_pick_file_or_folder(parent=None, initial_dir=None, title="Select Folder or File", filetypes=None):
    """
    Open the native Windows Explorer IFileOpenDialog supporting both folder and single-file selection:
      - Navigate to or highlight a folder and click 'Select Folder' to choose the folder (batch).
      - Navigate into a folder and open/double-click a specific file to choose that single image/mask.
    """
    class _FILTERSPEC(ctypes.Structure):
        _fields_ = [("pszName", ctypes.c_wchar_p), ("pszSpec", ctypes.c_wchar_p)]

    ole32 = ctypes.windll.ole32
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    ole32.CoCreateInstance.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long

    shell32 = ctypes.windll.shell32
    shell32.SHCreateItemFromParsingName.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHCreateItemFromParsingName.restype = ctypes.c_long

    hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    pfd = ctypes.c_void_p()
    cookie = ctypes.c_uint32(0)
    sink = None
    try:
        clsid_open = _win32_make_guid("{DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7}")
        iid_open = _win32_make_guid("{d57c7288-d4ad-4768-be02-9d969532d960}")
        iid_customize = _win32_make_guid("{e6fdd21a-163f-4975-9c8c-a69f1ba37034}")
        iid_shell_item = _win32_make_guid("{43826d1e-e718-42ee-bc55-a1e261c37bfe}")

        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_open), None, _CLSCTX_INPROC_SERVER, ctypes.byref(iid_open), ctypes.byref(pfd)
        )
        if hr != 0 or not pfd.value:
            raise OSError(f"CoCreateInstance(FileOpenDialog) failed: {hex(hr & 0xFFFFFFFF)}")

        _com_vtable_fn(pfd.value, 17, ctypes.c_long, ctypes.c_wchar_p)(pfd.value, str(title))

        opts = ctypes.c_uint32(0)
        if _com_vtable_fn(pfd.value, 10, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32))(pfd.value, ctypes.byref(opts)) == 0:
            _com_vtable_fn(pfd.value, 9, ctypes.c_long, ctypes.c_uint32)(
                pfd.value, opts.value | _FOS_FORCEFILESYSTEM | _FOS_PATHMUSTEXIST | _FOS_FILEMUSTEXIST
            )

        if filetypes:
            spec_items = []
            for label, patterns in filetypes:
                if isinstance(patterns, (list, tuple)):
                    spec_str = ";".join(str(p).strip() for p in patterns if str(p).strip())
                else:
                    spec_str = ";".join(str(patterns).split())
                if spec_str:
                    spec_items.append(_FILTERSPEC(str(label), spec_str))
            if spec_items:
                specs = (_FILTERSPEC * len(spec_items))(*spec_items)
                _com_vtable_fn(pfd.value, 4, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(_FILTERSPEC))(
                    pfd.value, len(spec_items), specs
                )

        if initial_dir and os.path.exists(initial_dir):
            folder_path = os.path.abspath(os.path.dirname(initial_dir) if os.path.isfile(initial_dir) else initial_dir)
            psi_init = ctypes.c_void_p()
            hr_dir = shell32.SHCreateItemFromParsingName(
                folder_path, None, ctypes.byref(iid_shell_item), ctypes.byref(psi_init)
            )
            if hr_dir == 0 and psi_init.value:
                try:
                    _com_vtable_fn(pfd.value, 12, ctypes.c_long, ctypes.c_void_p)(pfd.value, psi_init.value)
                finally:
                    _com_release(psi_init.value)

        pfdc = ctypes.c_void_p()
        hr_cust = _com_vtable_fn(pfd.value, 0, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
            pfd.value, ctypes.byref(iid_customize), ctypes.byref(pfdc)
        )
        if hr_cust == 0 and pfdc.value:
            try:
                _com_vtable_fn(pfdc.value, 5, ctypes.c_long, ctypes.c_uint32, ctypes.c_wchar_p)(
                    pfdc.value, _Win32DialogEventSink.BTN_SELECT_FOLDER, "Select Folder"
                )
            finally:
                _com_release(pfdc.value)

        sink = _Win32DialogEventSink(pfd.value)
        _com_vtable_fn(pfd.value, 7, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))(
            pfd.value, sink.events_ptr, ctypes.byref(cookie)
        )

        hwnd = 0
        if parent is not None and isinstance(parent, tk.Misc):
            try:
                wid = int(parent.winfo_id())
                user32 = ctypes.windll.user32
                user32.GetParent.argtypes = [ctypes.c_void_p]
                user32.GetParent.restype = ctypes.c_void_p
                top = user32.GetParent(wid)
                hwnd = top if top else wid
            except Exception:
                hwnd = 0

        hr_show = _com_vtable_fn(pfd.value, 3, ctypes.c_long, ctypes.c_void_p)(pfd.value, hwnd)
        if sink.chosen_path:
            abs_path = os.path.abspath(sink.chosen_path)
            return {"path": abs_path, "is_folder": os.path.isdir(abs_path)}
        if hr_show == 0:
            psi_res = ctypes.c_void_p()
            hr_res = _com_vtable_fn(pfd.value, 20, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                pfd.value, ctypes.byref(psi_res)
            )
            if hr_res == 0 and psi_res.value:
                try:
                    path = _shell_item_to_path(psi_res.value)
                    if path:
                        return {"path": os.path.abspath(path), "is_folder": os.path.isdir(path)}
                finally:
                    _com_release(psi_res.value)
        if hr_show == _HR_CANCELLED:
            return None
        return None
    finally:
        if pfd.value and cookie.value:
            try:
                _com_vtable_fn(pfd.value, 8, ctypes.c_long, ctypes.c_uint32)(pfd.value, cookie.value)
            except Exception:
                pass
        if pfd.value:
            _com_release(pfd.value)
        if hr_init in (0, 1):
            ole32.CoUninitialize()


def pick_native_file_or_folder(parent=None, initial_dir=None, title="Select Folder or File", filetypes=None):
    """
    Open a single native OS dialog that lets the user choose either a folder or a single image/mask file.
    On Windows, uses the native Explorer IFileOpenDialog with a 'Select Folder' button alongside file opening.
    On non-Windows systems (or if COM fails), falls back to the native OS directory picker.
    """
    if sys.platform == "win32":
        try:
            return _win32_pick_file_or_folder(
                parent=parent, initial_dir=initial_dir, title=title, filetypes=filetypes
            )
        except Exception:
            pass

    chosen_dir = filedialog.askdirectory(
        parent=parent if isinstance(parent, tk.Misc) else None,
        title=title,
        initialdir=initial_dir if (initial_dir and os.path.exists(initial_dir)) else None,
    )
    if not chosen_dir:
        return None
    return {"path": os.path.abspath(chosen_dir), "is_folder": True}
