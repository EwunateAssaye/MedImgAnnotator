"""
Interactive 2D/3D segmentation algorithms:
Smart Brush, Multi-Mode Fill, MITK-style auto-closing Draw (Paint/Erase) with
GrabCut + IFT edge-snapping (Auto), and merged Region Growing (RG) combining
bounded Wand with MITK interactive drag cutoff & Ctrl-cutline leak control.
"""

from medimg_annotator import imports as _imp
from medimg_annotator.imports import functools, messagebox, np

from medimg_annotator.core.geometry import chaikins_smooth


def _flood_connected_4(valid_bool, seed_row, seed_col):
    """Return the exact 4-connected boolean component of `valid_bool` containing `(seed_row, seed_col)`."""
    h, w = valid_bool.shape
    if not (0 <= seed_row < h and 0 <= seed_col < w) or not valid_bool[seed_row, seed_col]:
        return None
    cv2 = _imp.cv2
    src = valid_bool.view(np.uint8) if valid_bool.flags["C_CONTIGUOUS"] else np.ascontiguousarray(valid_bool, dtype=np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(src, ff_mask, (int(seed_col), int(seed_row)), 0, 0, 0, flags=flags)
    return ff_mask[1:-1, 1:-1] != 0


def _clean_snap_candidate(cand, fg_core, sub_mask):
    """Keep the main organ component(s) overlapping fg_core and fill tiny speckle holes."""
    if cand is None or not np.any(cand):
        return None
    scipy_ndimage = _imp.scipy_ndimage
    lbl, n_comp = scipy_ndimage.label(cand)
    if n_comp > 1:
        core_lbls = np.unique(lbl[fg_core]) if np.any(fg_core) else np.array([], dtype=np.int32)
        core_lbls = core_lbls[core_lbls > 0]
        if core_lbls.size > 0:
            # Prefer the single dominant component intersecting the homogeneous organ core
            best_lbl = max(core_lbls.tolist(), key=lambda c_id: int(np.sum((lbl == c_id) & fg_core)))
            cand = lbl == best_lbl
        else:
            overlap_lbls = np.unique(lbl[sub_mask])
            overlap_lbls = overlap_lbls[overlap_lbls > 0]
            if overlap_lbls.size > 0:
                best_lbl = max(overlap_lbls.tolist(), key=lambda c_id: int(np.sum((lbl == c_id) & sub_mask)))
                cand = lbl == best_lbl
            else:
                comp_sizes = np.bincount(lbl.ravel())[1:]
                cand = lbl == (int(np.argmax(comp_sizes)) + 1)

    # Fill tiny 1-3% noise speckles inside solid organs while preserving large real anatomical cavities
    comp_area = int(np.sum(cand))
    if comp_area >= 16:
        filled = scipy_ndimage.binary_fill_holes(cand)
        holes = filled & (~cand)
        if np.any(holes):
            h_lbl, n_h = scipy_ndimage.label(holes)
            max_speck = max(6, int(0.03 * comp_area))
            for hid in range(1, n_h + 1):
                h_mask = h_lbl == hid
                if int(np.sum(h_mask)) <= max_speck:
                    cand = cand | h_mask
    return cand


def _score_edge_candidate(cand, sub_mask, sub_img, grad_norm, span, mu_organ, sigma_organ):
    """
    Score a candidate mask by:
      1. Boundary continuity & strength (median + 30th-percentile gradient along the 1-px contour)
      2. Interior intensity homogeneity & consistency with the dominant homogeneous organ core
      3. Organ-vs-immediate-surround contrast across the boundary (measured on unblurred intensities)
      4. Nearest-boundary proximity prior to the user's drawn contour (IoU)
    """
    area = int(np.sum(cand))
    if area < 4:
        return -1e9

    scipy_ndimage = _imp.scipy_ndimage
    eroded = scipy_ndimage.binary_erosion(cand, iterations=1)
    boundary = cand & (~eroded)
    if not np.any(boundary):
        boundary = cand
    dilated = scipy_ndimage.binary_dilation(cand, iterations=1)
    ext_ring = dilated & (~cand)
    if not np.any(ext_ring):
        ext_ring = ~cand

    # 1. Solid continuous boundary score (p30 penalizes broken/weak edges)
    b_grads = grad_norm[boundary]
    edge_continuity = 0.55 * float(np.percentile(b_grads, 50)) + 0.45 * float(np.percentile(b_grads, 30))

    # 2. Homogeneous solid organ intensity profile score (on unblurred sub_img to avoid 1-px blur drift)
    in_vals = sub_img[cand]
    in_med = float(np.median(in_vals))
    in_mad = float(np.median(np.abs(in_vals - in_med)))
    # Penalize including background rim pixels whose raw intensity deviates sharply from organ core
    rim_vals = sub_img[boundary]
    rim_err = float(np.median(np.abs(rim_vals - mu_organ)))
    homogeneity = float(np.exp(-2.6 * ((in_mad + 0.5 * rim_err) / max(span, 1e-6))))
    organ_match = float(np.exp(-0.5 * ((in_med - mu_organ) / max(sigma_organ * 2.5, span * 0.12)) ** 2))

    # 3. Sharp foreground vs immediate 1-px exterior contrast (on unblurred sub_img)
    out_med = float(np.median(sub_img[ext_ring]))
    contrast = min(1.0, abs(in_med - out_med) / max(span * 0.40, 1e-6))

    # 4. Nearest-boundary proximity prior (prevents jumping to distant unrelated edges)
    inter = int(np.sum(cand & sub_mask))
    union = int(np.sum(cand | sub_mask))
    iou = inter / float(max(1, union))

    return (
        0.34 * edge_continuity
        + 0.30 * (homogeneity * organ_match)
        + 0.24 * contrast
        + 0.12 * iou
    )


def _ift_watershed_snap(sub_mask, outer_band, fg_core, cost_u8):
    """Bidirectional IFT seeded watershed bounded inside outer_band around fg_core."""
    scipy_ndimage = _imp.scipy_ndimage
    markers = np.zeros(sub_mask.shape, dtype=np.int16)
    markers[fg_core] = 1
    markers[~outer_band] = 2
    if not np.any(markers == 1) or not np.any(markers == 2):
        return None
    labels = scipy_ndimage.watershed_ift(cost_u8, markers)
    snapped = (labels == 1) & outer_band
    return snapped if np.any(snapped) else None


def snap_mask_to_edges(mask_2d, image_2d, max_iters=5):
    """
    Smart bidirectional automatic edge snapping for `Draw (Auto)`.

    Can BOTH shrink loose contours AND expand slightly undercut contours within a local
    adaptive band around `mask_2d`. Evaluates multiple candidates (3-channel medical-feature
    GrabCut, homogeneity-weighted bidirectional IFT watershed, and connected homogeneous organ
    growth) and selects the candidate with the strongest, most continuous nearest boundary
    encompassing the dominant homogeneous organ core.
    """
    if not np.any(mask_2d) or np.all(mask_2d):
        return mask_2d

    cv2 = _imp.cv2
    scipy_ndimage = _imp.scipy_ndimage
    ys, xs = np.where(mask_2d)
    h, w = mask_2d.shape
    area = int(np.sum(mask_2d))
    equiv_r = float(np.sqrt(max(1.0, float(area)) / np.pi))

    # Controlled local expansion reach allows recovering missed outer organ pixels without runaway leaks
    expand_px = max(6, min(22, int(round(equiv_r * 0.38))))
    pad = expand_px + max(8, max_iters + 4)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    sub_mask = mask_2d[y0:y1, x0:x1]
    sub_img = image_2d[y0:y1, x0:x1].astype(np.float32)

    p1, p99 = np.percentile(sub_img, [1, 99])
    span = float(p99 - p1)
    if span <= 1e-6:
        return mask_2d

    img_smooth = scipy_ndimage.gaussian_filter(sub_img, sigma=0.8)
    grad = scipy_ndimage.gaussian_gradient_magnitude(sub_img, sigma=0.8)
    grad_p99 = float(np.percentile(grad, 99.5))
    grad_max = max(grad_p99, float(np.max(grad)), 1e-6)
    grad_norm = np.clip(grad / grad_max, 0.0, 1.0)

    # Local homogeneity (low 5x5 local std = solid uniform tissue)
    mean_i = scipy_ndimage.uniform_filter(img_smooth, size=5)
    mean_i2 = scipy_ndimage.uniform_filter(img_smooth * img_smooth, size=5)
    local_std = np.sqrt(np.maximum(0.0, mean_i2 - mean_i * mean_i))

    # Identify dominant homogeneous organ core inside user's drawn contour
    dist_in = scipy_ndimage.distance_transform_edt(sub_mask)
    max_dist = float(np.max(dist_in))
    interior = sub_mask & (dist_in >= max(1.0, max_dist * 0.25))
    if int(np.sum(interior)) < 6:
        interior = sub_mask

    int_stds = local_std[interior]
    homog_cut = float(np.percentile(int_stds, 50))
    homog_interior = interior & (local_std <= max(homog_cut, span * 0.015))
    if int(np.sum(homog_interior)) < 4:
        homog_interior = interior

    # True isotropic Euclidean expansion band (faster than iterative dilation & preserves diagonal corners)
    dist_out = scipy_ndimage.distance_transform_edt(~sub_mask)
    outer_band = dist_out <= float(expand_px)
    bg_ring = (dist_out > float(expand_px)) & (dist_out <= float(expand_px + 5))
    if not np.any(bg_ring):
        bg_ring = ~sub_mask
    bg_med = float(np.median(sub_img[bg_ring])) if np.any(bg_ring) else float(np.median(sub_img))

    h_vals = sub_img[homog_interior]
    far_from_bg = homog_interior & (np.abs(sub_img - bg_med) >= span * 0.12)
    if int(np.sum(far_from_bg)) >= max(4, int(0.15 * np.sum(homog_interior))):
        core_ref_vals = sub_img[far_from_bg]
    else:
        core_ref_vals = h_vals

    mu_organ = float(np.median(core_ref_vals))
    mad_organ = float(np.median(np.abs(core_ref_vals - mu_organ)))
    sigma_organ = max(1.4826 * mad_organ, span * 0.045)

    # Definite foreground core: interior pixels matching the homogeneous organ intensity profile
    fg_core = interior & (np.abs(sub_img - mu_organ) <= max(1.7 * sigma_organ, span * 0.08))
    if int(np.sum(fg_core)) < 4:
        fg_core = sub_mask & (dist_in >= max_dist * 0.65)
    if not np.any(fg_core):
        fg_core = sub_mask

    # Candidate 1: Connected homogeneous organ growth inside outer_band (stops cleanly at gradient walls)
    edge_wall = grad_norm >= max(0.32, float(np.percentile(grad_norm[outer_band], 84)))
    homog_allowed = (
        outer_band
        & (np.abs(sub_img - mu_organ) <= max(2.2 * sigma_organ, span * 0.12))
        & (~edge_wall | fg_core)
    )
    h_lbl, _ = scipy_ndimage.label(homog_allowed | fg_core)
    core_ids = np.unique(h_lbl[fg_core])
    core_ids = core_ids[core_ids > 0]
    cand_homog = np.isin(h_lbl, core_ids) if core_ids.size > 0 else None
    if cand_homog is not None:
        # Include only 1-px boundary pixels whose raw intensity truly belongs to the homogeneous organ
        rim_fit = scipy_ndimage.binary_dilation(cand_homog, iterations=1) & outer_band & (
            np.abs(sub_img - mu_organ) <= max(2.2 * sigma_organ, span * 0.12)
        )
        cand_homog = cand_homog | rim_fit

    candidates = []
    if cand_homog is not None and np.any(cand_homog):
        cleaned = _clean_snap_candidate(cand_homog, fg_core, sub_mask)
        if cleaned is not None:
            candidates.append(cleaned)

    # Candidate 2: Bidirectional 3-channel medical-feature GrabCut (raw + smoothed + gradient)
    if area >= 20 and np.any(~outer_band):
        try:
            ch_raw = np.clip((sub_img - float(p1)) * (255.0 / span), 0, 255).astype(np.uint8)
            ch_sm = np.clip((img_smooth - float(p1)) * (255.0 / span), 0, 255).astype(np.uint8)
            ch_gr = np.clip(grad_norm * 255.0, 0, 255).astype(np.uint8)
            feat_img = np.stack([ch_raw, ch_sm, ch_gr], axis=-1)

            gc_mask = np.full(sub_mask.shape, cv2.GC_BGD, dtype=np.uint8)
            gc_mask[outer_band & (~sub_mask)] = cv2.GC_PR_BGD
            if cand_homog is not None:
                gc_mask[cand_homog & outer_band] = cv2.GC_PR_FGD
            gc_mask[sub_mask] = cv2.GC_PR_FGD
            rim_non_organ = (
                sub_mask
                & (dist_in <= max(3.0, max_dist * 0.40))
                & (np.abs(sub_img - mu_organ) > max(2.2 * sigma_organ, span * 0.12))
            )
            gc_mask[rim_non_organ] = cv2.GC_PR_BGD
            gc_mask[fg_core] = cv2.GC_FGD

            if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
                bgd_model = np.zeros((1, 65), np.float64)
                fgd_model = np.zeros((1, 65), np.float64)
                cv2.grabCut(feat_img, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
                fg_gc = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & outer_band
                cleaned_gc = _clean_snap_candidate(fg_gc, fg_core, sub_mask)
                if cleaned_gc is not None:
                    candidates.append(cleaned_gc)
        except Exception:
            pass

    # Candidate 3: Bidirectional homogeneity-weighted IFT watershed
    try:
        intensity_dev = np.clip(np.abs(sub_img - mu_organ) / max(3.0 * sigma_organ, span * 0.18), 0.0, 1.0)
        combined_cost = np.clip((0.72 * grad_norm + 0.28 * intensity_dev) * 255.0, 0, 255).astype(np.uint8)
        fg_ift = _ift_watershed_snap(sub_mask, outer_band, fg_core, combined_cost)
        cleaned_ift = _clean_snap_candidate(fg_ift, fg_core, sub_mask)
        if cleaned_ift is not None:
            candidates.append(cleaned_ift)
    except Exception:
        pass

    # Filter degenerate candidates and pick the highest-scoring continuous homogeneous nearest boundary
    min_ok_area = max(4, int(0.05 * area))
    max_ok_area = int(np.sum(outer_band))
    best_mask = sub_mask
    best_score = _score_edge_candidate(sub_mask, sub_mask, sub_img, grad_norm, span, mu_organ, sigma_organ)

    for cand in candidates:
        c_area = int(np.sum(cand))
        if c_area < min_ok_area or c_area > max_ok_area:
            continue
        score = _score_edge_candidate(cand, sub_mask, sub_img, grad_norm, span, mu_organ, sigma_organ)
        if score > best_score:
            best_score = score
            best_mask = cand

    out_mask = np.zeros_like(mask_2d, dtype=bool)
    out_mask[y0:y1, x0:x1] = best_mask
    return out_mask


def _slice_pair_and_uv(img_vol, mask_vol, axis_index, cx, cy, cz):
    """Return `(img_slice_2d, mask_slice_2d, u, v)` matching active plane orientation."""
    if axis_index == 2:
        return (img_vol[:, :, cz] if img_vol is not None else None), mask_vol[:, :, cz], cx, cy
    if axis_index == 1:
        return (img_vol[:, cy, :] if img_vol is not None else None), mask_vol[:, cy, :], cx, cz
    return (img_vol[cx, :, :] if img_vol is not None else None), mask_vol[cx, :, :], cy, cz


def _screen_points_to_slice_coords(screen_points, canvas_widget, rx, ry, rw, rh):
    """Convert raw screen canvas (x, y) points into clamped 2D slice (u, v) pixel coordinates."""
    pix_w, pix_h = canvas_widget.current_image.size
    scale_x = pix_w / float(rw)
    scale_y = pix_h / float(rh)
    pts_2d = []
    for pt in screen_points:
        vis_x = int(round((pt[0] - rx) * scale_x))
        vis_y = int(round((pt[1] - ry) * scale_y))
        pts_2d.append((max(0, min(vis_x, pix_w - 1)), max(0, min(vis_y, pix_h - 1))))
    return pts_2d


def _polygon_to_slice_coords(canvas_widget, rx, ry, rw, rh):
    """Map smoothed canvas polygon control points into 2D image slice coordinates."""
    smooth_pts = chaikins_smooth(canvas_widget.control_points, iterations=4)
    smooth_pts.append(smooth_pts[0])
    return _screen_points_to_slice_coords(smooth_pts, canvas_widget, rx, ry, rw, rh)


class SegmentationMixin:
    """Mixin implementing 2D/3D Brush, Fill, MITK-style Draw (Paint/Erase + Auto), and RG (Region Growing)."""

    def get_paint_value(self):
        """Return integer paint value (0 for eraser, or active label ID)."""
        if self.is_eraser:
            return 0
        if self.multilabel_var.get():
            try:
                return max(1, int(self.combo_value.get()))
            except ValueError:
                return 1
        return 1

    def _get_active_label_value(self):
        """Return active positive label ID regardless of global eraser toggle."""
        if self.multilabel_var.get():
            try:
                return max(1, int(self.combo_value.get()))
            except ValueError:
                return 1
        return 1

    def get_3d_coords_from_screen(self, pos, canvas_widget):
        """Convert screen canvas (x, y) pixel coordinates into 3D volume (x, y, z) indices."""
        rx, ry, rw, rh = canvas_widget.get_draw_rect()
        if rw == 0 or rh == 0:
            return None, None, None

        pos_x, pos_y = pos
        if not (rx <= pos_x <= rx + rw and ry <= pos_y <= ry + rh):
            return None, None, None

        pix_w, pix_h = canvas_widget.current_image.size
        vis_x = max(0, min(int((pos_x - rx) * (pix_w / rw)), pix_w - 1))
        vis_y = max(0, min(int((pos_y - ry) * (pix_h / rh)), pix_h - 1))

        if self.axis_index == 2:
            return vis_x, vis_y, self.current_slice
        if self.axis_index == 1:
            return vis_x, self.current_slice, vis_y
        return self.current_slice, vis_x, vis_y

    def snap_to_edges(self, mask_2d, image_2d, max_iters=5):
        """Snap a 2D region mask to anatomical boundaries using GrabCut + IFT edge snapping."""
        return snap_mask_to_edges(mask_2d, image_2d, max_iters=max_iters)

    @functools.lru_cache(maxsize=32)
    def _get_brush_kernel_2d(self, r):
        ir = int(round(r))
        ky, kx = np.ogrid[-ir : ir + 1, -ir : ir + 1]
        return ir, (kx * kx + ky * ky) <= (r * r)

    @functools.lru_cache(maxsize=16)
    def _get_brush_kernel_3d(self, r):
        ir = int(round(r))
        kz, ky, kx = np.ogrid[-ir : ir + 1, -ir : ir + 1, -ir : ir + 1]
        return ir, (kx * kx + ky * ky + kz * kz) <= (r * r)

    def _apply_brush_core(self, cx, cy, cz):
        r = float(self.brush_size)
        val = self.get_paint_value()

        if self.scope_var.get() == "2D":
            ir, kernel = self._get_brush_kernel_2d(r)
            _, slice_view, u, v = _slice_pair_and_uv(None, self.mask_data, self.axis_index, cx, cy, cz)
            max_u, max_v = slice_view.shape
            u_min, u_max = max(0, u - ir), min(max_u, u + ir + 1)
            v_min, v_max = max(0, v - ir), min(max_v, v + ir + 1)
            if u_min < u_max and v_min < v_max:
                ku_min = u_min - (u - ir)
                kv_min = v_min - (v - ir)
                sub_k = kernel[ku_min : ku_min + (u_max - u_min), kv_min : kv_min + (v_max - v_min)]
                slice_view[u_min:u_max, v_min:v_max][sub_k] = val
        else:
            ir, kernel = self._get_brush_kernel_3d(r)
            max_x, max_y, max_z = self.mask_data.shape
            x_min, x_max = max(0, cx - ir), min(max_x, cx + ir + 1)
            y_min, y_max = max(0, cy - ir), min(max_y, cy + ir + 1)
            z_min, z_max = max(0, cz - ir), min(max_z, cz + ir + 1)
            if x_min < x_max and y_min < y_max and z_min < z_max:
                kx_min = x_min - (cx - ir)
                ky_min = y_min - (cy - ir)
                kz_min = z_min - (cz - ir)
                sub_k = kernel[
                    kx_min : kx_min + (x_max - x_min),
                    ky_min : ky_min + (y_max - y_min),
                    kz_min : kz_min + (z_max - z_min),
                ]
                self.mask_data[x_min:x_max, y_min:y_max, z_min:z_max][sub_k] = val

    def apply_brush(self, cx, cy, cz):
        """Stamp the 2D or 3D brush kernel at (cx, cy, cz)."""
        self._apply_brush_core(cx, cy, cz)
        self.update_views_event()

    def apply_brush_line(self, x0, y0, z0, x1, y1, z1):
        """Interpolate continuous brush stamps along a drag stroke to eliminate gaps."""
        dist = max(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))
        if dist == 0:
            self._apply_brush_core(x1, y1, z1)
            self.update_views_event()
            return

        r = float(self.brush_size)
        step_dist = max(1.0, r * 0.45)
        steps = max(1, int(np.ceil(dist / step_dist)))

        xs = np.linspace(x0, x1, steps + 1)
        ys = np.linspace(y0, y1, steps + 1)
        zs = np.linspace(z0, z1, steps + 1)

        for x, y, z in zip(xs, ys, zs):
            self._apply_brush_core(int(round(x)), int(round(y)), int(round(z)))

        self.update_views_event()

    # ------------------------------------------------------------------
    # MITK-style auto-closing Draw tool (Paint / Erase + Auto edge snap)
    # ------------------------------------------------------------------
    def apply_draw_polygon(self, screen_points, canvas_widget, action_override=None):
        """
        Auto-close a freehand drawn contour and immediately paint or erase its interior
        (matching MITK Add/Subtract). When `(Auto)` is enabled, automatically snaps the
        enclosed shape onto the true intensity/gradient boundary of the encircled object.
        """
        if self.mask_data is None or self.img_data_raw is None or len(screen_points) < 3:
            return False
        if canvas_widget is None or canvas_widget.current_image is None:
            return False
        rx, ry, rw, rh = canvas_widget.get_draw_rect()
        if rw <= 0 or rh <= 0:
            return False

        poly_2d = _screen_points_to_slice_coords(screen_points, canvas_widget, rx, ry, rw, rh)
        if len(poly_2d) < 3:
            return False

        if self.axis_index == 2:
            slice_img = self.img_data_raw[:, :, self.current_slice]
            slice_mask = self.mask_data[:, :, self.current_slice]
        elif self.axis_index == 1:
            slice_img = self.img_data_raw[:, self.current_slice, :]
            slice_mask = self.mask_data[:, self.current_slice, :]
        else:
            slice_img = self.img_data_raw[self.current_slice, :, :]
            slice_mask = self.mask_data[self.current_slice, :, :]

        h, w = slice_mask.shape
        cv2 = _imp.cv2
        pts_cv = np.array([[p[1], p[0]] for p in poly_2d], dtype=np.int32)
        poly_canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_canvas, [pts_cv], 1)
        mask_poly = poly_canvas > 0
        if not np.any(mask_poly):
            return False

        draw_action = action_override
        if draw_action is None:
            var = getattr(self, "draw_action_var", None)
            draw_action = var.get() if var is not None and hasattr(var, "get") else "Paint"
        is_erase = (str(draw_action).lower() == "erase") or bool(self.is_eraser)

        poly_auto = getattr(self, "poly_auto_var", None)
        use_auto = bool(poly_auto is not None and hasattr(poly_auto, "get") and poly_auto.get())
        if use_auto:
            mask_poly = self.snap_to_edges(mask_poly, slice_img, max_iters=6)
            if not np.any(mask_poly):
                return False

        if hasattr(self, "push_undo"):
            self.push_undo()

        fill_val = 0 if is_erase else self._get_active_label_value()
        slice_mask[mask_poly] = fill_val
        self.update_views_event()
        self.update_volume_stats()
        return True

    def _try_fill_active_polygon(self, cx, cy, cz, paint_val):
        """Fill or erase inside a closed polygon overlay if present. Returns True if handled."""
        if not (self.lbl_overlay.control_points and self.lbl_overlay.current_image is not None):
            return False
        rx, ry, rw, rh = self.lbl_overlay.get_draw_rect()
        if rw <= 0 or rh <= 0:
            return False

        poly_2d = _polygon_to_slice_coords(self.lbl_overlay, rx, ry, rw, rh)
        cv2 = _imp.cv2
        slice_img, slice_mask, seed_u, seed_v = _slice_pair_and_uv(
            self.img_data_raw, self.mask_data, self.axis_index, cx, cy, cz
        )
        poly_arr = np.array(poly_2d, dtype=np.float32)
        if cv2.pointPolygonTest(poly_arr, (float(seed_u), float(seed_v)), False) < 0:
            return False

        h, w = slice_mask.shape
        pts_cv = np.array([[p[1], p[0]] for p in poly_2d], dtype=np.int32)
        poly_canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_canvas, [pts_cv], 1)
        mask_poly = poly_canvas > 0

        if self.poly_auto_var.get() and not self.is_eraser:
            mask_poly = self.snap_to_edges(mask_poly, slice_img, max_iters=8)

        fill_val = 0 if self.is_eraser else paint_val
        slice_mask[mask_poly] = fill_val
        self.update_views_event()
        self.update_volume_stats()
        return True

    # ------------------------------------------------------------------
    # Fill tool (formerly Bucket)
    # ------------------------------------------------------------------
    def apply_fill(self, cx, cy, cz):
        """Apply 2D/3D flood-fill, polygon fill, or localized connected-component erase."""
        is_3d_op = self.scope_var.get() == "3D"
        paint_val = self.get_paint_value()

        if self._try_fill_active_polygon(cx, cy, cz, paint_val):
            return

        self.config(cursor="watch")
        self.update()
        try:
            scipy_ndimage = _imp.scipy_ndimage
            if not self.is_eraser:
                if is_3d_op:
                    val_at_seed = self.mask_data[cx, cy, cz]
                    if val_at_seed == paint_val:
                        return
                    if val_at_seed != 0:
                        # Restrict 3D relabeling to tight bounding box of target label (saves ~200 MB RAM)
                        match = self.mask_data == val_at_seed
                        nz_z = np.flatnonzero(np.any(match, axis=(0, 1)))
                        if nz_z.size == 0:
                            return
                        bz0, bz1 = int(nz_z[0]), int(nz_z[-1]) + 1
                        sub_z = match[:, :, bz0:bz1]
                        nz_x = np.flatnonzero(np.any(sub_z, axis=(1, 2)))
                        nz_y = np.flatnonzero(np.any(sub_z, axis=(0, 2)))
                        bx0, bx1 = int(nz_x[0]), int(nz_x[-1]) + 1
                        by0, by1 = int(nz_y[0]), int(nz_y[-1]) + 1
                        labeled_roi, _ = scipy_ndimage.label(match[bx0:bx1, by0:by1, bz0:bz1])
                        target_id = int(labeled_roi[cx - bx0, cy - by0, cz - bz0])
                        if target_id > 0:
                            self.mask_data[bx0:bx1, by0:by1, bz0:bz1][labeled_roi == target_id] = paint_val
                    else:
                        labeled_volume, _ = scipy_ndimage.label(self.mask_data == 0)
                        target_id = labeled_volume[cx, cy, cz]
                        corner_labels = {
                            labeled_volume[0, 0, 0],
                            labeled_volume[-1, 0, 0],
                            labeled_volume[0, -1, 0],
                            labeled_volume[0, 0, -1],
                            labeled_volume[-1, -1, -1],
                        }
                        if target_id in corner_labels:
                            messagebox.showwarning(
                                "Safety Guard",
                                "3D Fill is disabled on the open exterior background to prevent accidental volume overwrites.",
                            )
                            return
                        if target_id > 0:
                            self.mask_data[labeled_volume == target_id] = paint_val
                else:
                    _, slice_2d, seed_u, seed_v = _slice_pair_and_uv(
                        None, self.mask_data, self.axis_index, cx, cy, cz
                    )
                    val_at_seed = slice_2d[seed_u, seed_v]
                    if val_at_seed == paint_val:
                        return
                    comp = _flood_connected_4(slice_2d == val_at_seed, seed_u, seed_v)
                    if comp is not None:
                        slice_2d[comp] = paint_val
            else:
                r = float(self.brush_size)
                if is_3d_op:
                    x_min, x_max = max(0, int(cx - r)), min(self.mask_data.shape[0], int(cx + r + 1))
                    y_min, y_max = max(0, int(cy - r)), min(self.mask_data.shape[1], int(cy + r + 1))
                    z_min, z_max = max(0, int(cz - r)), min(self.mask_data.shape[2], int(cz + r + 1))
                    local_mask = self.mask_data[x_min:x_max, y_min:y_max, z_min:z_max] > 0
                    if not np.any(local_mask):
                        return
                    gx, gy, gz = np.ogrid[x_min:x_max, y_min:y_max, z_min:z_max]
                    sphere_hit = (gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2 <= r * r
                    if not np.any(local_mask & sphere_hit):
                        return

                    nz_z = np.flatnonzero(np.any(self.mask_data, axis=(0, 1)))
                    if nz_z.size == 0:
                        return
                    bz0, bz1 = int(nz_z[0]), int(nz_z[-1]) + 1
                    sub_z = self.mask_data[:, :, bz0:bz1]
                    nz_x = np.flatnonzero(np.any(sub_z, axis=(1, 2)))
                    nz_y = np.flatnonzero(np.any(sub_z, axis=(0, 2)))
                    bx0, bx1 = int(nz_x[0]), int(nz_x[-1]) + 1
                    by0, by1 = int(nz_y[0]), int(nz_y[-1]) + 1

                    roi = self.mask_data[bx0:bx1, by0:by1, bz0:bz1]
                    labeled_roi, num_features = scipy_ndimage.label(roi > 0)
                    if num_features == 0:
                        return

                    lx0, lx1 = max(bx0, x_min) - bx0, min(bx1, x_max) - bx0
                    ly0, ly1 = max(by0, y_min) - by0, min(by1, y_max) - by0
                    lz0, lz1 = max(bz0, z_min) - bz0, min(bz1, z_max) - bz0
                    if lx0 >= lx1 or ly0 >= ly1 or lz0 >= lz1:
                        return
                    sx0, sx1 = (lx0 + bx0) - x_min, (lx1 + bx0) - x_min
                    sy0, sy1 = (ly0 + by0) - y_min, (ly1 + by0) - y_min
                    sz0, sz1 = (lz0 + bz0) - z_min, (lz1 + bz0) - z_min

                    local_labels = labeled_roi[lx0:lx1, ly0:ly1, lz0:lz1]
                    hit_labels = local_labels[sphere_hit[sx0:sx1, sy0:sy1, sz0:sz1]]
                    labels_list = np.unique(hit_labels[hit_labels != 0])
                    if labels_list.size > 0:
                        roi[np.isin(labeled_roi, labels_list)] = 0
                else:
                    _, slice_2d, u, v = _slice_pair_and_uv(None, self.mask_data, self.axis_index, cx, cy, cz)
                    u_min, u_max = max(0, int(u - r)), min(slice_2d.shape[0], int(u + r + 1))
                    v_min, v_max = max(0, int(v - r)), min(slice_2d.shape[1], int(v + r + 1))
                    local_mask = slice_2d[u_min:u_max, v_min:v_max] > 0
                    if not np.any(local_mask):
                        return
                    gu, gv = np.ogrid[u_min:u_max, v_min:v_max]
                    circle_hit = (gu - u) ** 2 + (gv - v) ** 2 <= r * r
                    if not np.any(local_mask & circle_hit):
                        return

                    nz_u = np.flatnonzero(np.any(slice_2d, axis=1))
                    nz_v = np.flatnonzero(np.any(slice_2d, axis=0))
                    if nz_u.size == 0 or nz_v.size == 0:
                        return
                    bu0, bu1 = int(nz_u[0]), int(nz_u[-1]) + 1
                    bv0, bv1 = int(nz_v[0]), int(nz_v[-1]) + 1

                    roi_2d = slice_2d[bu0:bu1, bv0:bv1]
                    labeled_roi, num_features = scipy_ndimage.label(roi_2d > 0)
                    if num_features == 0:
                        return

                    lu0, lu1 = max(bu0, u_min) - bu0, min(bu1, u_max) - bu0
                    lv0, lv1 = max(bv0, v_min) - bv0, min(bv1, v_max) - bv0
                    if lu0 >= lu1 or lv0 >= lv1:
                        return
                    su0, su1 = (lu0 + bu0) - u_min, (lu1 + bu0) - u_min
                    sv0, sv1 = (lv0 + bv0) - v_min, (lv1 + bv0) - v_min

                    local_labels = labeled_roi[lu0:lu1, lv0:lv1]
                    hit_labels = local_labels[circle_hit[su0:su1, sv0:sv1]]
                    labels_list = np.unique(hit_labels[hit_labels != 0])
                    if labels_list.size > 0:
                        roi_2d[np.isin(labeled_roi, labels_list)] = 0

            self.update_views_event()
        except Exception:
            pass
        finally:
            self.config(cursor="")
            self.update_volume_stats()

    # Backwards-compatible alias for any external scripts
    apply_bucket = apply_fill

    # ------------------------------------------------------------------
    # Merged RG (Region Growing = Bounded Wand + MITK Interactive Drag + Cutlines)
    # ------------------------------------------------------------------
    def clear_rg_cutlines(self):
        """Clear all active Region Growing cutline barriers and last-region tracking."""
        self._rg_cutlines = {}
        self._rg_last_state = None
        if hasattr(self, "lbl_overlay") and hasattr(self.lbl_overlay, "clear_rg_preview"):
            self.lbl_overlay.clear_rg_preview()

    def get_active_rg_cutlines(self):
        """Return list of slice-coordinate cutline polylines active on the current plane/slice."""
        store = getattr(self, "_rg_cutlines", None)
        if not store:
            return []
        return list(store.get((self.axis_index, self.current_slice), []))

    @staticmethod
    def _build_rg_barrier_mask(u_min, u_max, v_min, v_max, cutlines):
        """Rasterize slice-space cutline polylines into a local boolean barrier mask."""
        if not cutlines:
            return None
        h = u_max - u_min
        w = v_max - v_min
        if h <= 0 or w <= 0:
            return None
        barrier = np.zeros((h, w), dtype=np.uint8)
        cv2 = _imp.cv2
        for line in cutlines:
            if len(line) < 2:
                continue
            pts_cv = np.array([[p[1] - v_min, p[0] - u_min] for p in line], dtype=np.int32)
            cv2.polylines(barrier, [pts_cv], isClosed=False, color=1, thickness=2)
        return barrier > 0

    def compute_rg_drag_tolerance(self, seed_3d, cur_3d):
        """
        Compute live interactive Region Growing cutoff tolerance from drag distance
        relative to the active slice's robust dynamic range (MITK-style click-and-drag).
        """
        sx, sy, sz = seed_3d
        cx, cy, cz = cur_3d
        slice_img, _, u0, v0 = _slice_pair_and_uv(self.img_data_raw, self.mask_data, self.axis_index, sx, sy, sz)
        _, _, u1, v1 = _slice_pair_and_uv(None, self.mask_data, self.axis_index, cx, cy, cz)

        cache_key = (id(self.img_data_raw), self.axis_index, self.current_slice)
        if getattr(self, "_rg_dyn_cache_key", None) != cache_key:
            p2, p98 = np.percentile(slice_img, [2, 98])
            self._rg_dyn_cache_val = max(1.0, float(p98 - p2))
            self._rg_dyn_cache_key = cache_key
        dyn = self._rg_dyn_cache_val

        h, w = slice_img.shape
        drag_dist = float(np.hypot(u1 - u0, v1 - v0))
        ref_span = max(20.0, min(h, w) * 0.40)
        tol = max(0.5, (drag_dist / ref_span) * dyn * 0.45)
        return round(tol, 1) if tol < 20.0 else float(round(tol))

    def compute_rg_2d(self, cx, cy, cz, tolerance=None, bound=None):
        """
        Compute bounded 2D connected-component Region Growing around (cx, cy, cz),
        respecting intensity cutoff `tolerance`, spatial radius `bound`, and active Ctrl cutlines.
        Returns `(u_min, u_max, v_min, v_max, mask_bool)` or None if invalid.
        """
        if self.img_data_raw is None or self.mask_data is None:
            return None
        tol = float(self.wand_tolerance if tolerance is None else tolerance)
        lim = int(max(1, self.wand_limit if bound is None else bound))

        slice_img, _, u, v = _slice_pair_and_uv(
            self.img_data_raw, self.mask_data, self.axis_index, cx, cy, cz
        )
        max_u, max_v = slice_img.shape
        if not (0 <= u < max_u and 0 <= v < max_v):
            return None

        seed_intensity = float(slice_img[u, v])
        u_min, u_max = max(0, u - lim), min(max_u, u + lim + 1)
        v_min, v_max = max(0, v - lim), min(max_v, v + lim + 1)

        sub_img = slice_img[u_min:u_max, v_min:v_max].astype(np.float32)
        valid_mask = np.abs(sub_img - seed_intensity) <= tol

        cutlines = self.get_active_rg_cutlines()
        barrier = self._build_rg_barrier_mask(u_min, u_max, v_min, v_max, cutlines)
        if barrier is not None:
            valid_mask = valid_mask & (~barrier)
            # Ensure seed stays reachable unless user clicked directly on a barrier
            if barrier[u - u_min, v - v_min]:
                return None

        comp = _flood_connected_4(valid_mask, u - u_min, v - v_min)
        if comp is None:
            return None
        return u_min, u_max, v_min, v_max, comp

    def apply_rg_cutline(self, screen_points, canvas_widget):
        """
        Record a Ctrl+Drag cutline barrier on the active slice. If a Region Growing
        segmentation was just applied on this slice, immediately slice off any leak lobe(s)
        disconnected from the original seed point (MITK leak-cutoff behavior).
        """
        if self.mask_data is None or len(screen_points) < 2:
            return False
        if canvas_widget is None or canvas_widget.current_image is None:
            return False
        rx, ry, rw, rh = canvas_widget.get_draw_rect()
        if rw <= 0 or rh <= 0:
            return False

        line_2d = _screen_points_to_slice_coords(screen_points, canvas_widget, rx, ry, rw, rh)
        if len(line_2d) < 2:
            return False

        key = (self.axis_index, self.current_slice)
        if not hasattr(self, "_rg_cutlines") or self._rg_cutlines is None:
            self._rg_cutlines = {}
        self._rg_cutlines.setdefault(key, []).append(line_2d)

        # Immediately cut off leaks from the most recent RG segmentation on this slice
        last = getattr(self, "_rg_last_state", None)
        if last is not None and last.get("axis") == self.axis_index and last.get("slice") == self.current_slice:
            u_min, u_max, v_min, v_max = last["bbox"]
            seed_u, seed_v = last["seed_uv"]
            region_mask = last["mask"]
            prev_vals = last["prev_vals"]

            barrier = self._build_rg_barrier_mask(u_min, u_max, v_min, v_max, self._rg_cutlines[key])
            if barrier is not None and np.any(region_mask & barrier):
                remaining = region_mask & (~barrier)
                su, sv = seed_u - u_min, seed_v - v_min
                if 0 <= su < remaining.shape[0] and 0 <= sv < remaining.shape[1]:
                    kept = _flood_connected_4(remaining, su, sv)
                    if kept is None:
                        kept = np.zeros_like(region_mask)
                    removed = region_mask & (~kept)
                    if np.any(removed):
                        if hasattr(self, "push_undo"):
                            self.push_undo()
                        if self.axis_index == 2:
                            slice_mask = self.mask_data[:, :, self.current_slice]
                        elif self.axis_index == 1:
                            slice_mask = self.mask_data[:, self.current_slice, :]
                        else:
                            slice_mask = self.mask_data[self.current_slice, :, :]
                        sub_view = slice_mask[u_min:u_max, v_min:v_max]
                        sub_view[removed] = prev_vals[removed]
                        last["mask"] = kept
                        self.update_views_event()
                        self.update_volume_stats()

        if hasattr(canvas_widget, "update_overlays_only"):
            canvas_widget.update_overlays_only()
        return True

    def apply_rg(self, cx, cy, cz, tolerance=None, push_history=False):
        """Apply merged Region Growing (RG) in 2D or 3D with intensity cutoff, spatial limit, and cutline barriers."""
        is_3d_op = self.scope_var.get() == "3D"
        paint_val = self.get_paint_value()
        tol = float(self.wand_tolerance if tolerance is None else tolerance)
        bound = int(max(1, self.wand_limit))

        self.config(cursor="watch")
        self.update()
        try:
            seed_intensity = float(self.img_data_raw[cx, cy, cz])

            if is_3d_op:
                max_x, max_y, max_z = self.img_data_raw.shape
                x_min, x_max = max(0, cx - bound), min(max_x, cx + bound + 1)
                y_min, y_max = max(0, cy - bound), min(max_y, cy + bound + 1)
                z_min, z_max = max(0, cz - bound), min(max_z, cz + bound + 1)

                sub_img = self.img_data_raw[x_min:x_max, y_min:y_max, z_min:z_max]
                valid_mask = np.abs(sub_img.astype(np.float32) - seed_intensity) <= tol

                # Apply active 2D cutline barriers on the seed slice even in 3D RG mode
                cutlines = self.get_active_rg_cutlines()
                if cutlines:
                    if self.axis_index == 2:
                        bar = self._build_rg_barrier_mask(x_min, x_max, y_min, y_max, cutlines)
                        if bar is not None:
                            valid_mask[:, :, cz - z_min] &= ~bar
                    elif self.axis_index == 1:
                        bar = self._build_rg_barrier_mask(x_min, x_max, z_min, z_max, cutlines)
                        if bar is not None:
                            valid_mask[:, cy - y_min, :] &= ~bar
                    else:
                        bar = self._build_rg_barrier_mask(y_min, y_max, z_min, z_max, cutlines)
                        if bar is not None:
                            valid_mask[cx - x_min, :, :] &= ~bar

                labels, _ = _imp.scipy_ndimage.label(valid_mask)
                target_id = int(labels[cx - x_min, cy - y_min, cz - z_min])

                if target_id > 0:
                    if push_history and hasattr(self, "push_undo"):
                        self.push_undo()
                    mask_update = labels == target_id
                    sub_mask = self.mask_data[x_min:x_max, y_min:y_max, z_min:z_max]
                    sub_mask[mask_update] = 0 if self.is_eraser else paint_val
            else:
                res = self.compute_rg_2d(cx, cy, cz, tolerance=tol, bound=bound)
                if res is None:
                    return
                u_min, u_max, v_min, v_max, mask_update = res
                _, slice_mask, u, v = _slice_pair_and_uv(
                    None, self.mask_data, self.axis_index, cx, cy, cz
                )
                if push_history and hasattr(self, "push_undo"):
                    self.push_undo()
                sub_mask_view = slice_mask[u_min:u_max, v_min:v_max]
                prev_vals = sub_mask_view.copy()
                fill_val = 0 if self.is_eraser else paint_val
                sub_mask_view[mask_update] = fill_val
                self._rg_last_state = {
                    "axis": self.axis_index,
                    "slice": self.current_slice,
                    "seed_uv": (u, v),
                    "bbox": (u_min, u_max, v_min, v_max),
                    "mask": mask_update.copy(),
                    "prev_vals": prev_vals,
                    "paint_val": fill_val,
                }
        except Exception as e:
            print(e)
        finally:
            self.config(cursor="")
            self.update_views_event()
            self.update_volume_stats()

    # Backwards-compatible alias for any external scripts
    apply_wand = apply_rg
