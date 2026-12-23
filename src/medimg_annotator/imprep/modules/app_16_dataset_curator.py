# imprep/modules/app_16_dataset_curator.py
from medimg_annotator.imports import (
    csv,
    ctk,
    DateTime as datetime,
    difflib,
    filedialog,
    messagebox,
    Path,
    re,
    shutil,
    threading,
    tk,
)

from medimg_annotator.imprep.base import BaseNiftiTool, natural_sort_key, ui_call
from medimg_annotator.imprep.config import COLORS, FONTS
from medimg_annotator.imprep.nifti_metadata import copy_or_move_sidecar

class DatasetCuratorFrame(BaseNiftiTool):
    def __init__(self, parent, title, controller):
        super().__init__(
            parent,
            title,
            controller,
            description="Smart fuzzy one-to-one pairing of images and masks, standardized continuous indexing, and Train/Test dataset split curation."
        )

        # Dataset curator focuses on batch curation rather than single 2D slice visualization
        self.slider_frame.pack_forget()
        self.vis_frame.grid_forget()
        self.grid_columnconfigure(0, weight=1)

    def add_custom_widgets(self, parent):
        info_card = ctk.CTkFrame(parent, fg_color="transparent")
        info_card.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(
            info_card,
            text="• Studies naming patterns across both folders before matching (prefixes, suffixes, IDs).\n• Multi-tiered exact, pattern-core, numeric-ID, and safe fuzzy 1-to-1 matching.\n• Prevents cross-ID mismatches and enforces strict 1-to-1 pairing.\n• Standardizes naming (img_0001 / msk_0001) into train or test subfolders with CSV audit log.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            justify="left"
        ).pack(anchor="w", pady=(0, 10))

        # Paths
        grp_paths = ctk.CTkFrame(parent, fg_color=COLORS["bg_card"], corner_radius=6)
        grp_paths.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(grp_paths, text="Source & Target Directory Configuration", font=FONTS["sub_header"]).pack(anchor="w", padx=10, pady=(6, 2))

        self.src_img = tk.StringVar()
        self.src_msk = tk.StringVar()
        self.dst_root = tk.StringVar()

        self._make_custom_row(grp_paths, "Input Images:", self.src_img)
        self._make_custom_row(grp_paths, "Input Masks:", self.src_msk)
        self._make_custom_row(grp_paths, "Dest Root:", self.dst_root)

        # Target Split
        grp_conf = ctk.CTkFrame(parent, fg_color=COLORS["bg_card"], corner_radius=6)
        grp_conf.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(grp_conf, text="Dataset Split Target:", font=FONTS["sub_header"]).pack(anchor="w", padx=10, pady=(6, 2))

        self.split_var = tk.StringVar(value="train")
        row_split = ctk.CTkFrame(grp_conf, fg_color="transparent")
        row_split.pack(fill="x", padx=10, pady=(0, 8))

        ctk.CTkRadioButton(row_split, text="Train Set (trainimg / trainmsk)", variable=self.split_var, value="train", font=FONTS["body"]).pack(side="left", padx=(0, 15))
        ctk.CTkRadioButton(row_split, text="Test Set (testimg / testmsk)", variable=self.split_var, value="test", font=FONTS["body"]).pack(side="left")

        # Progress
        grp_prog = ctk.CTkFrame(parent, fg_color=COLORS["bg_card"], corner_radius=6)
        grp_prog.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(grp_prog, text="Curation Execution Status", font=FONTS["sub_header"]).pack(anchor="w", padx=10, pady=(6, 2))

        self.status_var = tk.StringVar(value="Ready")
        self.lbl_status = ctk.CTkLabel(grp_prog, textvariable=self.status_var, font=FONTS["small"], text_color=COLORS["accent"], anchor="w")
        self.lbl_status.pack(fill="x", padx=10, pady=2)

        self.pbar = ctk.CTkProgressBar(grp_prog, progress_color=COLORS["accent"])
        self.pbar.pack(fill="x", padx=10, pady=(2, 10))
        self.pbar.set(0)

        # Re-configure main button text
        self.btn_run.configure(text="START SMART CURATION", command=self.run_curation)

    def _make_custom_row(self, parent, label, var):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row, text=label, width=100, anchor="w", font=FONTS["small"]).pack(side="left")
        ctk.CTkEntry(row, textvariable=var, font=FONTS["small"], height=28).pack(side="left", fill="x", expand=True, padx=4)
        def _browse():
            res = filedialog.askdirectory()
            if res:
                var.set(res)

        ctk.CTkButton(row, text="...", width=32, height=28, fg_color=COLORS["bg_panel"], hover_color=COLORS["accent"], command=_browse).pack(side="right")

    _ROLE_KEYWORDS = frozenset(
        {
            "volume",
            "volumes",
            "vol",
            "vols",
            "image",
            "images",
            "img",
            "imgs",
            "im",
            "mask",
            "masks",
            "msk",
            "msks",
            "segmentation",
            "segmentations",
            "seg",
            "segs",
            "label",
            "labels",
            "lbl",
            "lbls",
            "lb",
            "gt",
            "ground",
            "truth",
            "ann",
            "anno",
            "annotation",
            "roi",
        }
    )

    @staticmethod
    def _strip_nifti_stem(filename):
        name = filename.lower()
        name = re.sub(r"_mask_from_rater\d+", "", name)
        while True:
            if name.endswith(".nii.gz"):
                name = name[:-7]
            elif name.endswith(".nii"):
                name = name[:-4]
            elif name.endswith(".gz"):
                name = name[:-3]
            else:
                break
        return name.replace(".nii.gz", "").replace(".nii", "")

    @classmethod
    def _split_segments(cls, filename):
        stem = cls._strip_nifti_stem(filename)
        raw_segs = re.findall(r"[a-z0-9]+", stem)
        return tuple(re.sub(r"\d+", lambda m: str(int(m.group(0))), seg) for seg in raw_segs)

    @staticmethod
    def _natural_sort_key(path_obj):
        return natural_sort_key(path_obj)

    def _normalized_tokens(self, filename):
        stem = self._strip_nifti_stem(filename)
        raw_tokens = re.findall(r"[a-z]+|\d+", stem)
        cleaned = []
        for tok in raw_tokens:
            if tok in self._ROLE_KEYWORDS:
                continue
            cleaned.append(str(int(tok)) if tok.isdigit() else tok)
        return cleaned

    def get_numbers(self, filename):
        stem = self._strip_nifti_stem(filename)
        return tuple(int(n) for n in re.findall(r"\d+", stem))

    def clean_filename(self, filename):
        return "_".join(self._normalized_tokens(filename))

    def get_tokens(self, filename):
        return set(self._normalized_tokens(filename))

    @staticmethod
    def _dominant_threshold(count):
        return max(2, (count * 4 + 4) // 5)

    @classmethod
    def _varying_segments(cls, seg_lists):
        n = len(seg_lists)
        if n < 2:
            return set()
        threshold = cls._dominant_threshold(n)
        freq = {}
        for segs in seg_lists:
            for seg in set(segs):
                freq[seg] = freq.get(seg, 0) + 1
        return {seg for seg, cnt in freq.items() if cnt < threshold}

    @classmethod
    def _strip_folder_segment_affixes(cls, seg_lists, other_varying):
        """Learn and trim dominant folder-constant prefix/suffix segments safely."""
        n = len(seg_lists)
        if n < 2:
            return [tuple(s) for s in seg_lists]

        threshold = cls._dominant_threshold(n)

        # Learn dominant leading constant segments (without removing tokens that vary in the other folder)
        prefix = []
        active = list(seg_lists)
        pos = 0
        while True:
            counts = {}
            for segs in active:
                if len(segs) > pos + 1:
                    seg = segs[pos]
                    counts[seg] = counts.get(seg, 0) + 1
            if not counts:
                break
            best_seg, best_cnt = max(counts.items(), key=lambda kv: kv[1])
            if best_cnt < threshold or best_seg in other_varying:
                break
            prefix.append(best_seg)
            active = [segs for segs in active if len(segs) > pos + 1 and segs[pos] == best_seg]
            pos += 1

        trimmed = []
        p_len = len(prefix)
        p_tuple = tuple(prefix)
        for segs in seg_lists:
            if p_len and len(segs) > p_len and segs[:p_len] == p_tuple:
                trimmed.append(segs[p_len:])
            else:
                trimmed.append(segs)

        # Learn dominant trailing constant segments on the prefix-trimmed sequences
        suffix = []
        active = list(trimmed)
        pos = 0
        while True:
            counts = {}
            for segs in active:
                if len(segs) > pos + 1:
                    seg = segs[-1 - pos]
                    counts[seg] = counts.get(seg, 0) + 1
            if not counts:
                break
            best_seg, best_cnt = max(counts.items(), key=lambda kv: kv[1])
            if best_cnt < threshold or best_seg in other_varying:
                break
            suffix.append(best_seg)
            active = [segs for segs in active if len(segs) > pos + 1 and segs[-1 - pos] == best_seg]
            pos += 1

        suffix.reverse()
        s_len = len(suffix)
        s_tuple = tuple(suffix)
        final_trimmed = []
        for segs in trimmed:
            if s_len and len(segs) > s_len and segs[-s_len:] == s_tuple:
                final_trimmed.append(segs[:-s_len])
            else:
                final_trimmed.append(segs)
        return final_trimmed

    @classmethod
    def _dominant_fused_alpha(cls, seg_lists, side="prefix"):
        """Detect a dominant alphabetic prefix/suffix fused directly onto digits (e.g., im0/lb0, foo1/bar1)."""
        n = len(seg_lists)
        if n < 2:
            return None
        threshold = cls._dominant_threshold(n)
        counts = {}
        for segs in seg_lists:
            if not segs:
                continue
            target = segs[0] if side == "prefix" else segs[-1]
            m = re.match(r"^([a-z]+)(\d.*)$", target) if side == "prefix" else re.match(r"^(.*\d)([a-z]+)$", target)
            if m:
                alpha = m.group(1) if side == "prefix" else m.group(2)
                counts[alpha] = counts.get(alpha, 0) + 1
        if not counts:
            return None
        best_alpha, best_cnt = max(counts.items(), key=lambda kv: kv[1])
        return best_alpha if best_cnt >= threshold else None

    @classmethod
    def _apply_fused_alpha_strip(cls, seg_lists, alpha, side="prefix"):
        if not alpha:
            return seg_lists
        out = []
        a_len = len(alpha)
        for segs in seg_lists:
            if not segs:
                out.append(segs)
                continue
            lst = list(segs)
            idx = 0 if side == "prefix" else -1
            target = lst[idx]
            if side == "prefix" and target.startswith(alpha) and len(target) > a_len and target[a_len].isdigit():
                lst[idx] = target[a_len:]
            elif side == "suffix" and target.endswith(alpha) and len(target) > a_len and target[-a_len - 1].isdigit():
                lst[idx] = target[:-a_len]
            out.append(tuple(lst))
        return out

    @classmethod
    def _core_tokens_from_segments(cls, segs):
        """Convert pattern-trimmed segments into normalized tokens, stripping role keywords if content remains."""
        tokens = []
        for seg in segs:
            for tok in re.findall(r"[a-z]+|\d+", seg):
                tokens.append(str(int(tok)) if tok.isdigit() else tok)
        filtered = [t for t in tokens if t not in cls._ROLE_KEYWORDS]
        return tuple(filtered) if filtered else tuple(tokens)

    def _build_folder_profiles(self, images, masks):
        """Study naming patterns across both folders and extract per-file normalized cores."""
        img_segs = [self._split_segments(p.name) for p in images]
        msk_segs = [self._split_segments(p.name) for p in masks]

        img_varying = self._varying_segments(img_segs)
        msk_varying = self._varying_segments(msk_segs)

        img_trimmed = self._strip_folder_segment_affixes(img_segs, msk_varying)
        msk_trimmed = self._strip_folder_segment_affixes(msk_segs, img_varying)

        # Strip fused alphabetic prefixes/suffixes (e.g., im0/lb0, foo01/bar01, 0raw/0gt) when folders differ or use role words
        img_fp = self._dominant_fused_alpha(img_trimmed, side="prefix")
        msk_fp = self._dominant_fused_alpha(msk_trimmed, side="prefix")
        if img_fp and img_fp not in msk_varying and (img_fp != msk_fp or img_fp in self._ROLE_KEYWORDS):
            img_trimmed = self._apply_fused_alpha_strip(img_trimmed, img_fp, side="prefix")
        if msk_fp and msk_fp not in img_varying and (msk_fp != img_fp or msk_fp in self._ROLE_KEYWORDS):
            msk_trimmed = self._apply_fused_alpha_strip(msk_trimmed, msk_fp, side="prefix")

        img_fs = self._dominant_fused_alpha(img_trimmed, side="suffix")
        msk_fs = self._dominant_fused_alpha(msk_trimmed, side="suffix")
        if img_fs and img_fs not in msk_varying and (img_fs != msk_fs or img_fs in self._ROLE_KEYWORDS):
            img_trimmed = self._apply_fused_alpha_strip(img_trimmed, img_fs, side="suffix")
        if msk_fs and msk_fs not in img_varying and (msk_fs != img_fs or msk_fs in self._ROLE_KEYWORDS):
            msk_trimmed = self._apply_fused_alpha_strip(msk_trimmed, msk_fs, side="suffix")

        def _make_profile(path_obj, trimmed_segs):
            stem = self._strip_nifti_stem(path_obj.name)
            core = self._core_tokens_from_segments(trimmed_segs)
            core_nums = tuple(int(t) for t in core if t.isdigit())
            return {
                "path": path_obj,
                "stem": stem,
                "core": core,
                "core_str": "_".join(core),
                "core_set": set(core),
                "core_nums": core_nums,
                "clean": self.clean_filename(path_obj.name),
                "nums": self.get_numbers(path_obj.name),
            }

        img_profiles = [_make_profile(p, segs) for p, segs in zip(images, img_trimmed)]
        msk_profiles = [_make_profile(p, segs) for p, segs in zip(masks, msk_trimmed)]
        return img_profiles, msk_profiles

    @staticmethod
    def _match_unique_key(img_profiles, msk_profiles, used_imgs, used_msks, key_fn, final_pairs, global_unique=False):
        """Perform strict 1-to-1 matching whenever a key uniquely identifies one image and one mask."""
        if global_unique:
            total_img_counts = {}
            for prof in img_profiles:
                k = key_fn(prof)
                if k:
                    total_img_counts[k] = total_img_counts.get(k, 0) + 1
            total_msk_counts = {}
            for prof in msk_profiles:
                k = key_fn(prof)
                if k:
                    total_msk_counts[k] = total_msk_counts.get(k, 0) + 1

        img_buckets = {}
        for i, prof in enumerate(img_profiles):
            if i in used_imgs:
                continue
            key = key_fn(prof)
            if key:
                img_buckets.setdefault(key, []).append(i)

        msk_buckets = {}
        for j, prof in enumerate(msk_profiles):
            if j in used_msks:
                continue
            key = key_fn(prof)
            if key:
                msk_buckets.setdefault(key, []).append(j)

        for key, i_list in img_buckets.items():
            j_list = msk_buckets.get(key)
            if not j_list or len(i_list) != 1 or len(j_list) != 1:
                continue
            if global_unique and (total_img_counts.get(key, 0) != 1 or total_msk_counts.get(key, 0) != 1):
                continue
            i, j = i_list[0], j_list[0]
            final_pairs.append((img_profiles[i]["path"], msk_profiles[j]["path"]))
            used_imgs.add(i)
            used_msks.add(j)

    def match_image_mask_pairs(self, images, masks, progress_cb=None):
        """
        Robust folder-pattern-aware 5-tier strict 1-to-1 image/mask matcher:
          Tier 1: Exact NIfTI stem match (ignoring .nii vs .nii.gz and case).
          Tier 2: Exact folder-learned template core match (strips folder-constant prefixes/suffixes safely).
          Tier 3: Exact role-cleaned identifier match (handles single-file folders and mixed outliers).
          Tier 4: Folder-wide unique exact numeric-ID sequence match (core numbers, then full numbers).
          Tier 5: Safe token Jaccard + SequenceMatcher fuzzy match (>= 0.60) with hard numeric conflict & tie guards.
        """
        if not images or not masks:
            return []

        img_profiles, msk_profiles = self._build_folder_profiles(images, masks)
        final_pairs = []
        used_imgs = set()
        used_msks = set()

        # Tier 1: Exact stem match
        self._match_unique_key(img_profiles, msk_profiles, used_imgs, used_msks, lambda p: p["stem"], final_pairs)
        if progress_cb:
            progress_cb(0.25)

        # Tier 2: Exact folder-learned pattern core match
        self._match_unique_key(img_profiles, msk_profiles, used_imgs, used_msks, lambda p: p["core"], final_pairs)
        if progress_cb:
            progress_cb(0.50)

        # Tier 3: Exact role-cleaned filename match
        self._match_unique_key(img_profiles, msk_profiles, used_imgs, used_msks, lambda p: p["clean"], final_pairs)
        if progress_cb:
            progress_cb(0.65)

        # Tier 4: Folder-wide unique exact numeric-ID sequence match (prevents multi-modality cross-matches)
        self._match_unique_key(
            img_profiles, msk_profiles, used_imgs, used_msks, lambda p: p["core_nums"], final_pairs, global_unique=True
        )
        self._match_unique_key(
            img_profiles, msk_profiles, used_imgs, used_msks, lambda p: p["nums"], final_pairs, global_unique=True
        )
        if progress_cb:
            progress_cb(0.80)

        # Tier 5: Safe fuzzy + token similarity for remaining unmatched items (zero numeric-conflict tolerance)
        rem_imgs = [i for i in range(len(img_profiles)) if i not in used_imgs]
        rem_msks = [j for j in range(len(msk_profiles)) if j not in used_msks]
        candidates = []
        for idx_pos, i in enumerate(rem_imgs):
            pi = img_profiles[i]
            n1 = pi["core_nums"] or pi["nums"]
            for j in rem_msks:
                pj = msk_profiles[j]
                n2 = pj["core_nums"] or pj["nums"]
                # Hard numeric conflict guard: never pair two files with differing numeric IDs
                if n1 and n2 and n1 != n2:
                    continue
                t1, t2 = pi["core_set"], pj["core_set"]
                union_len = len(t1 | t2)
                jaccard = (len(t1 & t2) / union_len) if union_len else 0.0
                s1 = pi["core_str"] or pi["clean"] or pi["stem"]
                s2 = pj["core_str"] or pj["clean"] or pj["stem"]
                seq_ratio = difflib.SequenceMatcher(None, s1, s2).ratio() if (s1 and s2) else 0.0
                score = max(jaccard, seq_ratio)
                if score >= 0.60:
                    candidates.append((round(score, 6), i, j))
            if progress_cb and rem_imgs:
                progress_cb(0.80 + 0.20 * ((idx_pos + 1) / len(rem_imgs)))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for score, i, j in candidates:
            if i in used_imgs or j in used_msks:
                continue
            # Ambiguity guard: skip if another unmatched candidate achieves the exact same top score
            tied_for_i = [
                c for c in candidates if c[1] == i and c[2] not in used_msks and c[0] == score
            ]
            tied_for_j = [
                c for c in candidates if c[2] == j and c[1] not in used_imgs and c[0] == score
            ]
            if len(tied_for_i) > 1 or len(tied_for_j) > 1:
                continue
            final_pairs.append((img_profiles[i]["path"], msk_profiles[j]["path"]))
            used_imgs.add(i)
            used_msks.add(j)

        if progress_cb:
            progress_cb(1.0)

        final_pairs.sort(key=lambda pair: self._natural_sort_key(pair[0]))
        return final_pairs

    def calculate_similarity(self, str1, str2):
        s1 = self._strip_nifti_stem(str1)
        s2 = self._strip_nifti_stem(str2)
        if s1 == s2 and s1 != "":
            return 1.0

        c1 = self.clean_filename(str1)
        c2 = self.clean_filename(str2)
        if c1 == c2 and c1 != "":
            return 1.0

        nums1 = self.get_numbers(str1)
        nums2 = self.get_numbers(str2)
        if nums1 and nums2 and nums1 != nums2:
            return 0.0

        t1 = self.get_tokens(str1)
        t2 = self.get_tokens(str2)
        jaccard = 0.0
        if t1 and t2:
            union = len(t1 | t2)
            jaccard = len(t1 & t2) / union if union > 0 else 0.0

        fuzzy = difflib.SequenceMatcher(None, c1 or s1, c2 or s2).ratio()
        final_score = max(jaccard, fuzzy)
        return max(0.0, min(final_score, 1.0))

    def zero_name(self, prefix, idx, ext, digits=4):
        return f"{prefix}_{idx:0{digits}d}{ext}"

    def get_next_index(self, folder: Path, prefix: str):
        pattern = re.compile(rf"^{prefix}_(\d+)", re.IGNORECASE)
        max_num = 0
        if folder.exists():
            for f in folder.iterdir():
                match = pattern.match(f.stem)
                if match:
                    try:
                        num = int(match.group(1))
                        if num > max_num:
                            max_num = num
                    except Exception:
                        pass
        return max_num + 1

    def run_curation(self):
        img_dir = self.src_img.get().strip()
        msk_dir = self.src_msk.get().strip()
        out_dir = self.dst_root.get().strip()
        split_mode = self.split_var.get()

        if not (img_dir and msk_dir and out_dir):
            messagebox.showerror("Missing Paths", "Please select Input Images, Input Masks, and Destination Root folders.")
            return

        self.btn_run.configure(state="disabled", text="CURATING DATASET...")
        threading.Thread(target=self._worker_curation, args=(img_dir, msk_dir, out_dir, split_mode), daemon=True).start()

    def _worker_curation(self, img_dir_str, msk_dir_str, out_dir_str, split_mode=None):
        try:
            img_dir = Path(img_dir_str)
            msk_dir = Path(msk_dir_str)
            out_root = Path(out_dir_str)
            if split_mode is None:
                split_mode = self.split_var.get()

            ui_call(self, lambda: self.status_var.set("Scanning folders..."))
            images = sorted(
                (p for p in img_dir.iterdir() if p.is_file() and (p.suffix.lower() == ".nii" or p.name.lower().endswith(".nii.gz"))),
                key=natural_sort_key,
            )
            masks = sorted(
                (p for p in msk_dir.iterdir() if p.is_file() and (p.suffix.lower() == ".nii" or p.name.lower().endswith(".nii.gz"))),
                key=natural_sort_key,
            )

            if not images or not masks:
                ui_call(self, lambda: messagebox.showerror("Empty Folders", "Input folder(s) contain no valid NIfTI files."))
                return

            ui_call(self, lambda: self.status_var.set("Analyzing folder naming patterns & matching pairs..."))
            final_pairs = self.match_image_mask_pairs(
                images, masks, progress_cb=lambda v: ui_call(self, lambda val=v: self.pbar.set(val))
            )

            if not final_pairs:
                ui_call(self, lambda: self.status_var.set("No matching pairs found."))
                ui_call(
                    self,
                    lambda: messagebox.showwarning("No Matches", "No reliable image-mask pairs were found between the two folders."),
                )
                return

            sub_img = "trainimg" if split_mode == "train" else "testimg"
            sub_msk = "trainmsk" if split_mode == "train" else "testmsk"
            dst_img_dir = out_root / sub_img
            dst_msk_dir = out_root / sub_msk
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_msk_dir.mkdir(parents=True, exist_ok=True)

            current_idx = self.get_next_index(dst_img_dir, "img")
            success_count = 0
            log_rows = []
            total_pairs = len(final_pairs)

            for k, (img_path, mask_path) in enumerate(final_pairs):
                msg = f"Pairing ({k + 1}/{total_pairs}): {img_path.name}"
                prog = (k + 1) / total_pairs
                ui_call(self, lambda m=msg, p=prog: (self.status_var.set(m), self.pbar.set(p)))

                ext_img = ".nii.gz" if img_path.name.lower().endswith(".nii.gz") else ".nii"
                ext_msk = ".nii.gz" if mask_path.name.lower().endswith(".nii.gz") else ".nii"

                new_img_name = self.zero_name("img", current_idx, ext_img)
                new_msk_name = self.zero_name("msk", current_idx, ext_msk)

                try:
                    dst_img_file = dst_img_dir / new_img_name
                    dst_msk_file = dst_msk_dir / new_msk_name
                    shutil.copy2(img_path, dst_img_file)
                    shutil.copy2(mask_path, dst_msk_file)
                    copy_or_move_sidecar(str(img_path), str(dst_img_file), move=False)
                    copy_or_move_sidecar(str(mask_path), str(dst_msk_file), move=False)
                    log_rows.append([img_path.name, mask_path.name, new_img_name, new_msk_name])
                    success_count += 1
                    current_idx += 1
                except Exception as e:
                    print(f"Error copying pair: {e}")
                    log_rows.append([img_path.name, mask_path.name, "ERROR", str(e)])

            log_file = out_root / f"curation_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            with open(log_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Original_Image", "Matched_Mask", "New_Image_Name", "New_Mask_Name"])
                writer.writerows(log_rows)

            skipped_img = len(images) - success_count
            skipped_msk = len(masks) - success_count
            ui_call(self, lambda: self.status_var.set("Curation complete."))
            ui_call(
                self,
                lambda sc=success_count, si=skipped_img, sm=skipped_msk, lf=log_file: messagebox.showinfo(
                    "Curation Complete",
                    f"Successfully matched and curated: {sc} pairs.\nUnmatched Images: {si}\nUnmatched Masks: {sm}\n\nLog saved to:\n{lf}",
                ),
            )
        except Exception as e:
            err_msg = str(e)
            ui_call(self, lambda m=err_msg: self.status_var.set(f"Error: {m}"))
            ui_call(self, lambda m=err_msg: messagebox.showerror("Curation Error", m))
        finally:
            ui_call(self, lambda: self.btn_run.configure(state="normal", text="START SMART CURATION"))
