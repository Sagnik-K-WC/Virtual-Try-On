"""Local perception-driven Virtual Try-On garment imposition.

Combines SCHP 20-class human parsing, YOLO person/pose estimation, Lab-space
background removal with hanger stripping and edge color-bleeding, pose-aligned
torso/sleeve warping, skin restoration on exposed neck/forearms, and shading
transfer to impose garments locally without any external API.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from perception.pose.inference import detect_person_box, estimate_pose_keypoints
from perception.segmentation.inference import LIP_LABELS, predict_parsing_mask

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

UPPER_CLASSES = {LIP_LABELS["upper_clothes"], LIP_LABELS["coat"]}
LOWER_CLASSES = {LIP_LABELS["pants"], LIP_LABELS["skirt"]}
DRESS_CLASSES = {LIP_LABELS["dress"], LIP_LABELS["jumpsuits"]}
ARM_CLASSES = {LIP_LABELS["left_arm"], LIP_LABELS["right_arm"]}
FRONT_OCCLUDERS = {
    LIP_LABELS["hat"],
    LIP_LABELS["hair"],
    LIP_LABELS["glove"],
    LIP_LABELS["sunglasses"],
    LIP_LABELS["face"],
}


def _class_mask(parsing_mask: np.ndarray, class_ids: set[int]) -> np.ndarray:
    return np.isin(parsing_mask, list(class_ids)).astype(np.uint8)


def _keep_significant_components(binary: np.ndarray, min_ratio: float = 0.08) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    if max_area == 0:
        return binary
    kept = np.zeros_like(binary)
    for idx, area in enumerate(areas, start=1):
        if area >= max_area * min_ratio:
            kept[labels == idx] = 1
    return kept


def _bleed_rgb_into_background(rgb: np.ndarray, fg_mask: np.ndarray, radius: int = 8) -> np.ndarray:
    """Propagate foreground garment colors outward so linear interpolation never samples backdrop."""
    fg = (fg_mask > 0).astype(np.uint8)
    if np.all(fg) or not np.any(fg):
        return rgb
    out = rgb.copy()
    current = fg.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(radius):
        dilated = cv2.dilate(current, kernel)
        ring = (dilated > 0) & (current == 0)
        if not np.any(ring):
            break
        blurred = cv2.boxFilter(out.astype(np.float32), -1, (3, 3), normalize=True)
        # Weight only foreground neighbors to prevent background color contamination.
        cnt = cv2.boxFilter(current.astype(np.float32), -1, (3, 3), normalize=True)
        fg_sum = cv2.boxFilter((out * current[:, :, None]).astype(np.float32), -1, (3, 3), normalize=True)
        safe = ring & (cnt > 1e-4)
        out[safe] = np.clip(fg_sum[safe] / cnt[safe, None], 0, 255).astype(np.uint8)
        still = ring & ~safe
        if np.any(still):
            out[still] = np.clip(blurred[still], 0, 255).astype(np.uint8)
        current = dilated
    return out


def _strip_hanger(rgb: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Remove top hanger hooks and collar-cavity wooden/plastic bars from flat/hanging tops."""
    h, w = fg_mask.shape
    ys, xs = np.where(fg_mask > 0)
    if len(ys) == 0:
        return fg_mask

    y0, y1 = int(ys.min()), int(ys.max())
    gh = y1 - y0 + 1
    if gh < 40:
        return fg_mask

    # Measure garment shoulder width in upper-mid region (22%..48% of garment height).
    row_widths = np.zeros(gh, dtype=np.float32)
    for idx, y in enumerate(range(y0, y1 + 1)):
        row_xs = np.where(fg_mask[y] > 0)[0]
        if len(row_xs) > 0:
            row_widths[idx] = float(row_xs[-1] - row_xs[0] + 1)
    shoulder_band = row_widths[int(gh * 0.20):int(gh * 0.50)]
    if len(shoulder_band) == 0:
        return fg_mask
    shoulder_w = float(np.max(shoulder_band))
    if shoulder_w < 20:
        return fg_mask

    cleaned = fg_mask.copy()

    # 1. Strip narrow hook/neck protruding above shoulder-width ramp.
    for idx in range(int(gh * 0.25)):
        y = y0 + idx
        if row_widths[idx] < 0.34 * shoulder_w:
            cleaned[y, :] = 0
        else:
            break

    # Recompute tight vertical bounds after hook removal so collar zone sits on the garment neck.
    ys_clean, xs_clean = np.where(cleaned > 0)
    if len(ys_clean) == 0:
        return fg_mask
    y0, y1 = int(ys_clean.min()), int(ys_clean.max())
    gh = y1 - y0 + 1

    # 2. Sample garment base fabric color from upper/side fabric bands (avoiding center graphic prints)
    # and inpaint hanger bar pixels in the top 22% collar zone.
    band_top = y0 + int(gh * 0.18)
    band_bot = y0 + int(gh * 0.34)
    sample_mask = np.zeros_like(cleaned, dtype=bool)
    xl_f = int(xs_clean.min() + (xs_clean.max() - xs_clean.min()) * 0.12)
    xr_f = int(xs_clean.min() + (xs_clean.max() - xs_clean.min()) * 0.88)
    sample_mask[band_top:band_bot, xl_f:xr_f] = (cleaned[band_top:band_bot, xl_f:xr_f] > 0)
    if int(sample_mask.sum()) < 20:
        sample_mask = cleaned > 0
    if np.any(sample_mask):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        fabric_lab = np.median(lab[sample_mask], axis=0)
        top_end = y0 + int(gh * 0.22)
        col_l = int(xs_clean.min() + (xs_clean.max() - xs_clean.min()) * 0.26)
        col_r = int(xs_clean.min() + (xs_clean.max() - xs_clean.min()) * 0.74)
        collar_roi = lab[y0:top_end, col_l:col_r]
        dist_fabric = np.linalg.norm(collar_roi - fabric_lab, axis=2)
        hanger_like = (
            (dist_fabric > 22.0)
            & ((collar_roi[:, :, 0] > fabric_lab[0] + 15.0) | (collar_roi[:, :, 2] > fabric_lab[2] + 14.0))
            & (cleaned[y0:top_end, col_l:col_r] > 0)
        )
        if np.any(hanger_like):
            inpaint_mask = cv2.dilate(hanger_like.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
            rgb[y0:top_end, col_l:col_r] = cv2.inpaint(rgb[y0:top_end, col_l:col_r], inpaint_mask, 4, cv2.INPAINT_TELEA)

    cleaned = _keep_significant_components(cleaned, min_ratio=0.15)
    return cleaned


def _extract_garment_via_grabcut(rgb: np.ndarray, category: str) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    scale = min(1.0, 420.0 / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    small_lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample background from 4 inset corner strips (avoids thin UI/screenshot frames on outer edges).
    m = max(4, int(min(sh, sw) * 0.04))
    d = max(6, int(min(sh, sw) * 0.10))
    corner_pixels = np.concatenate([
        small_lab[m:d, m:d].reshape(-1, 3),
        small_lab[m:d, sw - d:sw - m].reshape(-1, 3),
        small_lab[sh - d:sh - m, m:d].reshape(-1, 3),
        small_lab[sh - d:sh - m, sw - d:sw - m].reshape(-1, 3),
    ], axis=0)
    bg_lab = np.median(corner_pixels, axis=0)
    dist_lab = np.linalg.norm(small_lab - bg_lab, axis=2)

    # Flood-fill connected background from inset corner points + top-center collar cavity.
    bg_candidate = (dist_lab < 32.0).astype(np.uint8)
    ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
    seeds = [
        (m, m), (sw - 1 - m, m), (m, sh - 1 - m), (sw - 1 - m, sh - 1 - m),
        (sw // 2, m), (sw // 2, min(sh - 1, int(sh * 0.14))),
    ]
    for sx, sy in seeds:
        if bg_candidate[sy, sx] == 1 and ff_mask[sy + 1, sx + 1] == 0:
            cv2.floodFill(bg_candidate, ff_mask, (sx, sy), 2)
    connected_bg = (bg_candidate == 2)

    gc_mask = np.full((sh, sw), cv2.GC_PR_FGD, dtype=np.uint8)
    gc_mask[dist_lab < 32.0] = cv2.GC_PR_BGD
    gc_mask[connected_bg] = cv2.GC_BGD
    gc_mask[:m, :] = cv2.GC_BGD
    gc_mask[-m:, :] = cv2.GC_BGD
    gc_mask[:, :m] = cv2.GC_BGD
    gc_mask[:, -m:] = cv2.GC_BGD

    cy0, cy1 = int(sh * 0.28), int(sh * 0.78)
    cx0, cx1 = int(sw * 0.28), int(sw * 0.72)
    center_fg = (dist_lab > 36.0) & ~connected_bg
    center_fg[:cy0, :] = False
    center_fg[cy1:, :] = False
    center_fg[:, :cx0] = False
    center_fg[:, cx1:] = False
    gc_mask[center_fg] = cv2.GC_FGD

    fg = np.zeros((sh, sw), dtype=np.uint8)
    if np.any(gc_mask == cv2.GC_BGD) and (np.any(gc_mask == cv2.GC_FGD) or np.any(gc_mask == cv2.GC_PR_FGD)):
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
            fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except Exception:
            fg = (~connected_bg & (dist_lab > 26.0)).astype(np.uint8)
    else:
        fg = (~connected_bg & (dist_lab > 26.0)).astype(np.uint8)

    # Guard against inverted mask: foreground must dominate center, not corners.
    center_cov = float(fg[cy0:cy1, cx0:cx1].mean())
    corner_cov = float(connected_bg[m:d, m:d].mean())
    if center_cov < 0.25 and corner_cov > 0.5:
        fg = (~connected_bg & (dist_lab > 24.0)).astype(np.uint8)

    # Remove any lingering background-colored edge pixels or drop-shadow rim.
    fg[connected_bg] = 0
    edge_band = cv2.dilate(1 - fg, np.ones((5, 5), np.uint8)) & fg
    fg[(edge_band > 0) & (dist_lab < 36.0)] = 0

    fg_ratio = float(fg.mean())
    if fg_ratio < 0.02 or fg_ratio > 0.98:
        fg = (~connected_bg & (dist_lab > 24.0)).astype(np.uint8)
    if float(fg.mean()) < 0.02:
        fg[:] = 1

    fg = _keep_significant_components(fg, min_ratio=0.12)
    if category == "Upper-body":
        fg = _strip_hanger(small, fg)

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Resize back to full resolution; apply hanger inpainting on full-res rgb too if upper/dress.
    small_rgb_clean = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_full = cv2.resize(fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    fg_bin = (fg_full > 0.5).astype(np.uint8)
    if category == "Upper-body":
        # Blend only the inpainted collar strip from small_rgb_clean where rgb changed significantly.
        diff_inpaint = np.linalg.norm(rgb.astype(np.float32) - small_rgb_clean.astype(np.float32), axis=2)
        ys_fg = np.where(fg_bin > 0)[0]
        if len(ys_fg) > 0:
            y_top_fg = int(ys_fg.min())
            y_band = y_top_fg + int((ys_fg.max() - y_top_fg) * 0.20)
            rep = (diff_inpaint > 22.0)
            rep[y_band:, :] = False
            rep[:y_top_fg, :] = False
            if np.any(rep):
                rgb = rgb.copy()
                rgb[rep] = small_rgb_clean[rep]
    # Erode slightly before bleeding color outward so anti-aliased backdrop fringe is discarded.
    fg_core = cv2.erode(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if not np.any(fg_core):
        fg_core = fg_bin
    clean_rgb = _bleed_rgb_into_background(rgb, fg_core, radius=12)
    alpha_full = cv2.GaussianBlur(fg_core.astype(np.float32), (3, 3), 0)
    return clean_rgb, np.clip(alpha_full, 0.0, 1.0)


def _crop_garment(rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(alpha > 0.15)
    if len(xs) == 0:
        return rgb, np.ones(rgb.shape[:2], dtype=np.float32)
    h, w = rgb.shape[:2]
    y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
    return rgb[y0:y1, x0:x1], alpha[y0:y1, x0:x1]


def _extract_garment(garment_path: str, category: str) -> tuple[np.ndarray, np.ndarray]:
    """Return tightly cropped (garment_rgb uint8, garment_alpha float32 [0..1]) with clean edges."""
    raw = Image.open(garment_path)
    if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
        rgba = np.asarray(raw.convert("RGBA"))
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0
        if float((alpha < 0.94).mean()) >= 0.03:
            clean_rgb = _bleed_rgb_into_background(rgba[:, :, :3], (alpha > 0.5).astype(np.uint8), radius=8)
            return _crop_garment(clean_rgb, alpha)

    rgb = np.asarray(raw.convert("RGB"))
    if detect_person_box(garment_path) is not None:
        try:
            _, g_mask = predict_parsing_mask(garment_path)
            if category == "Lower-body":
                target_ids = LOWER_CLASSES
            elif category == "Dress":
                target_ids = DRESS_CLASSES | UPPER_CLASSES | LOWER_CLASSES
            else:
                target_ids = UPPER_CLASSES | DRESS_CLASSES
            seg = _class_mask(g_mask, target_ids)
            if float(seg.mean()) >= 0.02:
                seg = _keep_significant_components(seg, min_ratio=0.12)
                seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                clean_rgb = _bleed_rgb_into_background(rgb, seg, radius=8)
                alpha = cv2.GaussianBlur(seg.astype(np.float32), (3, 3), 0)
                return _crop_garment(clean_rgb, np.clip(alpha, 0.0, 1.0))
        except Exception:
            pass

    clean_rgb, alpha = _extract_garment_via_grabcut(rgb, category)
    return _crop_garment(clean_rgb, alpha)


def _sample_skin_color(person_rgb: np.ndarray, parsing_mask: np.ndarray) -> np.ndarray:
    """Estimate wearer's skin tone in RGB from visible arms or face."""
    arm_mask = _class_mask(parsing_mask, ARM_CLASSES) > 0
    if int(arm_mask.sum()) >= 120:
        pixels = person_rgb[arm_mask].astype(np.float32)
        lum = pixels.mean(axis=1)
        lit = pixels[lum >= np.percentile(lum, 45)]
        return np.median(lit if len(lit) >= 40 else pixels, axis=0).astype(np.float32)
    face_mask = (parsing_mask == LIP_LABELS["face"])
    if int(face_mask.sum()) >= 120:
        ys, xs = np.where(face_mask)
        fy0 = int(ys.min() + (ys.max() - ys.min()) * 0.45)
        sub = face_mask.copy()
        sub[:fy0, :] = False
        if int(sub.sum()) >= 40:
            return (np.median(person_rgb[sub], axis=0) * 0.96).astype(np.float32)
        return (np.median(person_rgb[face_mask], axis=0) * 0.96).astype(np.float32)
    return np.array([205.0, 165.0, 138.0], dtype=np.float32)


def _split_garment_torso_and_sleeves(garment_alpha: np.ndarray) -> tuple[int, int, int, bool]:
    """Find (torso_x0, torso_x1, sleeve_bottom_y, is_long_sleeve) on cropped garment."""
    gh, gw = garment_alpha.shape
    active = (garment_alpha > 0.35).astype(np.uint8)

    widths = []
    centers = []
    for y in range(int(gh * 0.48), int(gh * 0.85)):
        xs = np.where(active[y] > 0)[0]
        if len(xs) > 0:
            widths.append(int(xs[-1] - xs[0] + 1))
            centers.append(0.5 * (xs[0] + xs[-1]))

    if not widths:
        return int(gw * 0.2), int(gw * 0.8), int(gh * 0.45), False

    torso_w = float(np.percentile(widths, 55))
    cx = float(np.median(centers))
    tx0 = int(max(0, round(cx - torso_w * 0.5)))
    tx1 = int(min(gw, round(cx + torso_w * 0.5)))

    # Determine where sleeves end vertically outside the torso columns.
    left_sleeve_ys = np.where(active[:, :max(1, tx0 - 2)] > 0)[0]
    right_sleeve_ys = np.where(active[:, min(gw - 1, tx1 + 2):] > 0)[0]
    sleeve_ys = np.concatenate([left_sleeve_ys, right_sleeve_ys])
    if len(sleeve_ys) == 0:
        return tx0, tx1, int(gh * 0.38), False

    sleeve_bottom = int(np.percentile(sleeve_ys, 96))
    is_long = sleeve_bottom > int(gh * 0.65)
    return tx0, tx1, sleeve_bottom, is_long


def _warp_patch_to_quad(
    src_rgb: np.ndarray,
    src_alpha: np.ndarray,
    src_quad: np.ndarray,
    dst_quad: np.ndarray,
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    mat = cv2.getPerspectiveTransform(src_quad.astype(np.float32), dst_quad.astype(np.float32))
    w_rgb = cv2.warpPerspective(
        src_rgb,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    w_alpha = cv2.warpPerspective(
        src_alpha,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return w_rgb, np.clip(w_alpha, 0.0, 1.0)


def _impose_upper_body_with_pose(
    person_rgb: np.ndarray,
    parsing_mask: np.ndarray,
    garment_rgb: np.ndarray,
    garment_alpha: np.ndarray,
    keypoints: np.ndarray,
) -> np.ndarray | None:
    """Pose-aligned torso + sleeve imposition with exposed collar/forearm skin restoration."""
    ls, rs = keypoints[5], keypoints[6]
    le, re = keypoints[7], keypoints[8]
    lh, rh = keypoints[11], keypoints[12]
    if min(ls[2], rs[2]) < 0.25:
        return None

    ph, pw = person_rgb.shape[:2]
    # Ensure viewer-left = right shoulder (rs_pt), viewer-right = left shoulder (ls_pt)
    p_l = np.array([rs[0], rs[1]], dtype=np.float32)
    p_r = np.array([ls[0], ls[1]], dtype=np.float32)
    if p_l[0] > p_r[0]:
        p_l, p_r = p_r, p_l
        el_l = np.array([le[0], le[1]], dtype=np.float32) if le[2] > 0.25 else None
        el_r = np.array([re[0], re[1]], dtype=np.float32) if re[2] > 0.25 else None
    else:
        el_l = np.array([re[0], re[1]], dtype=np.float32) if re[2] > 0.25 else None
        el_r = np.array([le[0], le[1]], dtype=np.float32) if le[2] > 0.25 else None

    sh_vec = p_r - p_l
    sh_w = float(np.linalg.norm(sh_vec))
    if sh_w < 24.0:
        return None
    sh_dir = sh_vec / sh_w
    down_dir = np.array([-sh_dir[1], sh_dir[0]], dtype=np.float32)
    if down_dir[1] < 0:
        down_dir = -down_dir

    old_upper = _class_mask(parsing_mask, UPPER_CLASSES)
    upper_ys = np.where(old_upper > 0)[0]
    hem_y = float(upper_ys.max()) if len(upper_ys) > 0 else float(min(ph - 1, max(p_l[1], p_r[1]) + 1.45 * sh_w))

    if min(lh[2], rh[2]) > 0.25:
        hip_l = np.array([rh[0], rh[1]], dtype=np.float32)
        hip_r = np.array([lh[0], lh[1]], dtype=np.float32)
        if hip_l[0] > hip_r[0]:
            hip_l, hip_r = hip_r, hip_l
        # Extend slightly to shirt hem if old_upper goes lower (e.g. untucked shirt).
        hip_mid_y = 0.5 * (hip_l[1] + hip_r[1])
        if hem_y > hip_mid_y:
            ext = min(0.28 * sh_w, hem_y - hip_mid_y)
            hip_l = hip_l + down_dir * ext
            hip_r = hip_r + down_dir * ext
    else:
        torso_len = max(1.15 * sh_w, hem_y - 0.5 * (p_l[1] + p_r[1]))
        hip_mid = 0.5 * (p_l + p_r) + down_dir * torso_len
        hip_l = hip_mid - sh_dir * (0.46 * sh_w)
        hip_r = hip_mid + sh_dir * (0.46 * sh_w)

    # Align the garment's outer shoulder seam (top of torso edges) with the person's shoulder line.
    sh_mid = 0.5 * (p_l + p_r)
    gh, gw = garment_rgb.shape[:2]
    tx0, tx1, sleeve_bottom, is_long = _split_garment_torso_and_sleeves(garment_alpha)
    torso_rgb = garment_rgb[:, tx0:tx1]
    torso_alpha = garment_alpha[:, tx0:tx1]
    tw = max(2, tx1 - tx0)

    # Find how far down the garment's outer torso edges start (shoulder slope offset).
    edge_band_l = np.where(torso_alpha[:, :max(2, int(tw * 0.12))] > 0.35)[0]
    edge_band_r = np.where(torso_alpha[:, min(tw - 2, int(tw * 0.88)):] > 0.35)[0]
    sh_drop_frac = 0.12
    if len(edge_band_l) > 0 and len(edge_band_r) > 0:
        sh_drop_frac = float(np.clip(0.5 * (edge_band_l.min() + edge_band_r.min()) / max(1, gh), 0.05, 0.24))

    torso_len_px = float(np.linalg.norm(0.5 * (hip_l + hip_r) - sh_mid))
    up_shift = float(np.clip(0.14 * sh_w + sh_drop_frac * torso_len_px, 0.20 * sh_w, 0.42 * sh_w))

    dst_tl = p_l - sh_dir * (0.16 * sh_w) - down_dir * up_shift
    dst_tr = p_r + sh_dir * (0.16 * sh_w) - down_dir * up_shift
    dst_bl = hip_l - sh_dir * (0.24 * sh_w)
    dst_br = hip_r + sh_dir * (0.24 * sh_w)

    src_quad = np.array([[0, 0], [tw - 1, 0], [tw - 1, gh - 1], [0, gh - 1]], dtype=np.float32)
    dst_quad = np.array([dst_tl, dst_tr, dst_br, dst_bl], dtype=np.float32)
    w_torso_rgb, w_torso_alpha = _warp_patch_to_quad(torso_rgb, torso_alpha, src_quad, dst_quad, pw, ph)

    # Snap top garment shoulder contour up to old_upper shoulder edges (outside central neck V-zone)
    # so the previous shirt's shoulders never peek above sloped flat-lay garment shoulders.
    neck_cx = int(sh_mid[0])
    neck_half = max(10, int(0.18 * sh_w))
    sh_max_y = int(0.5 * (p_l[1] + p_r[1]) + 0.12 * sh_w)
    x_start = max(0, int(min(dst_tl[0], p_l[0] - 0.18 * sh_w)))
    x_end = min(pw - 1, int(max(dst_tr[0], p_r[0] + 0.18 * sh_w)))
    for x in range(x_start, x_end + 1):
        if abs(x - neck_cx) < neck_half:
            continue
        old_ys = np.where(old_upper[:sh_max_y, x] > 0)[0]
        g_ys = np.where(w_torso_alpha[:sh_max_y + int(0.18 * sh_w), x] > 0.35)[0]
        if len(old_ys) > 0 and len(g_ys) > 0:
            y_target = int(old_ys[0])
            y_src = int(g_ys[0])
            if y_target < y_src:
                # Fill upward cleanly from the garment shoulder edge to the wearer's shoulder contour.
                fill_color = w_torso_rgb[min(ph - 1, y_src + 2), x]
                w_torso_rgb[y_target:y_src + 1, x] = fill_color
                w_torso_alpha[y_target:y_src + 1, x] = np.maximum(w_torso_alpha[y_target:y_src + 1, x], 1.0)

    # Clip warped torso to closed upper-body silhouette so waist hugs cleanly without bottom hem notches.
    person_fg = (parsing_mask > 0).astype(np.uint8)
    upper_body_fg = np.maximum(old_upper, _class_mask(parsing_mask, ARM_CLASSES))
    if np.any(upper_body_fg):
        closed_upper = cv2.morphologyEx(upper_body_fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        clip_mask = cv2.dilate(closed_upper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) & person_fg
    else:
        clip_mask = cv2.dilate(person_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    w_torso_alpha = w_torso_alpha * cv2.GaussianBlur(clip_mask.astype(np.float32), (5, 5), 0)

    # Compose sleeves along each upper arm (Shoulder -> Elbow).
    combined_rgb = np.zeros((ph, pw, 3), dtype=np.float32)
    combined_alpha = np.zeros((ph, pw), dtype=np.float32)

    sleeve_specs = [
        (0, tx0 + max(2, int(tw * 0.12)), p_l, el_l, dst_tl + down_dir * (sh_drop_frac * torso_len_px * 0.65), -sh_dir),
        (max(0, tx1 - max(2, int(tw * 0.12))), gw, p_r, el_r, dst_tr + down_dir * (sh_drop_frac * torso_len_px * 0.65), sh_dir),
    ]
    sleeve_len_ratio = 0.92 if is_long else 0.64

    for sx0, sx1, sh_pt, el_pt, corner_top, out_dir in sleeve_specs:
        if sx1 - sx0 < 8:
            continue
        s_rgb = garment_rgb[:min(gh, sleeve_bottom + 4), sx0:sx1]
        s_alpha = garment_alpha[:min(gh, sleeve_bottom + 4), sx0:sx1]
        if float((s_alpha > 0.25).mean()) < 0.05:
            continue
        s_rgb, s_alpha = _crop_garment(s_rgb, s_alpha)
        sh_s, sw_s = s_rgb.shape[:2]
        if sh_s < 8 or sw_s < 8:
            continue

        if el_pt is not None and np.linalg.norm(el_pt - sh_pt) > 15.0:
            arm_vec = el_pt - sh_pt
            arm_len = float(np.linalg.norm(arm_vec))
            arm_dir = arm_vec / arm_len
        else:
            arm_dir = (down_dir * 0.88 + out_dir * 0.47)
            arm_dir /= np.linalg.norm(arm_dir)
            arm_len = sh_w * 0.85

        perp = np.array([-arm_dir[1], arm_dir[0]], dtype=np.float32)
        if np.dot(perp, out_dir) < 0:
            perp = -perp

        target_len = arm_len * sleeve_len_ratio
        arm_half_w = max(16.0, sh_w * 0.26)

        inner_top = sh_pt - arm_dir * (0.18 * sh_w) - perp * (0.65 * arm_half_w)
        outer_top = corner_top - arm_dir * (0.08 * sh_w) + perp * (0.12 * arm_half_w)
        inner_bot = inner_top + arm_dir * target_len
        outer_bot = outer_top + arm_dir * target_len

        if out_dir[0] < 0:
            s_src = np.array([[0, 0], [sw_s - 1, 0], [sw_s - 1, sh_s - 1], [0, sh_s - 1]], dtype=np.float32)
            s_dst = np.array([outer_top, inner_top, inner_bot, outer_bot], dtype=np.float32)
        else:
            s_src = np.array([[0, 0], [sw_s - 1, 0], [sw_s - 1, sh_s - 1], [0, sh_s - 1]], dtype=np.float32)
            s_dst = np.array([inner_top, outer_top, outer_bot, inner_bot], dtype=np.float32)

        ws_rgb, ws_alpha = _warp_patch_to_quad(s_rgb, s_alpha, s_src, s_dst, pw, ph)
        arm_region = _class_mask(parsing_mask, UPPER_CLASSES | ARM_CLASSES)
        arm_region_soft = cv2.dilate(arm_region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
        ws_alpha = ws_alpha * arm_region_soft

        take = ws_alpha > combined_alpha
        combined_rgb[take] = ws_rgb[take].astype(np.float32)
        combined_alpha = np.maximum(combined_alpha, ws_alpha)

    # Layer torso cleanly over sleeve joins.
    t_a = w_torso_alpha[:, :, None]
    garment_layer_rgb = t_a * w_torso_rgb.astype(np.float32) + (1.0 - t_a) * combined_rgb
    garment_layer_alpha = np.clip(w_torso_alpha + combined_alpha * (1.0 - w_torso_alpha), 0.0, 1.0)

    # Restore smooth skin ONLY along exposed arm skeleton corridors and central neck V-zone.
    base_rgb = person_rgb.copy().astype(np.float32)
    arm_corridor = np.zeros((ph, pw), dtype=np.uint8)
    arm_r = max(14, int(0.28 * sh_w))
    wr_l = keypoints[9] if len(keypoints) > 9 else None
    wr_r = keypoints[10] if len(keypoints) > 10 else None
    # Match left/right wrists in viewer coordinates (same order as p_l/p_r).
    if rs[0] <= ls[0]:
        w_l_pt, w_r_pt = keypoints[10], keypoints[9]
    else:
        w_l_pt, w_r_pt = keypoints[9], keypoints[10]
    for sh_pt, el_pt, wr_pt in ((p_l, el_l, w_l_pt), (p_r, el_r, w_r_pt)):
        if el_pt is not None:
            cv2.line(arm_corridor, (int(sh_pt[0]), int(sh_pt[1])), (int(el_pt[0]), int(el_pt[1])), 1, thickness=arm_r * 2)
            if wr_pt is not None and wr_pt[2] > 0.25:
                cv2.line(arm_corridor, (int(el_pt[0]), int(el_pt[1])), (int(wr_pt[0]), int(wr_pt[1])), 1, thickness=arm_r * 2)

    uncovered_old = (old_upper > 0) & (garment_layer_alpha < 0.25)
    uncovered_old &= (parsing_mask != LIP_LABELS["face"]) & (parsing_mask != LIP_LABELS["hair"])

    shoulder_line_y = int(0.5 * (p_l[1] + p_r[1]))
    in_neck_x = np.zeros((ph, pw), dtype=bool)
    in_neck_x[:, max(0, neck_cx - neck_half):min(pw, neck_cx + neck_half)] = True
    is_neck_patch = (np.arange(ph)[:, None] < shoulder_line_y + int(0.08 * sh_w)) & in_neck_x
    is_arm_sleeve = (arm_corridor > 0) & (np.arange(ph)[:, None] >= shoulder_line_y + int(0.16 * sh_w))
    uncovered_old &= (is_neck_patch | is_arm_sleeve)

    if np.any(uncovered_old):
        skin_rgb = _sample_skin_color(person_rgb, parsing_mask)
        skin_lab = cv2.cvtColor(np.uint8([[skin_rgb]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        person_lab = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Narrower horizontal blur preserves cylindrical arm shading while broad vertical blur suppresses cuff creases.
        kx = max(15, (int(sh_w * 0.16) | 1))
        ky = max(45, (int(sh_w * 0.55) | 1))
        l_smooth = cv2.GaussianBlur(person_lab[:, :, 0], (kx, ky), 0)
        mean_old_l = max(30.0, float(l_smooth[old_upper > 0].mean())) if np.any(old_upper > 0) else 128.0
        rel_l = np.clip(l_smooth / mean_old_l, 0.86, 1.14)

        skin_canvas = np.zeros_like(person_lab)
        skin_canvas[:, :, 0] = np.clip(skin_lab[0] * rel_l, 0.0, 255.0)
        skin_canvas[:, :, 1] = skin_lab[1]
        skin_canvas[:, :, 2] = skin_lab[2]
        skin_rgb_img = cv2.cvtColor(skin_canvas.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        skin_alpha_raw = cv2.dilate(uncovered_old.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        skin_alpha_raw *= (garment_layer_alpha < 0.25) & (parsing_mask != LIP_LABELS["face"]) & (parsing_mask != LIP_LABELS["hair"])
        skin_alpha = cv2.GaussianBlur(skin_alpha_raw, (7, 7), 0)[:, :, None]
        base_rgb = skin_alpha * skin_rgb_img + (1.0 - skin_alpha) * base_rgb

    # Protect foreground face, hair, sunglasses, hats, gloves, and lower-body pants/skirts.
    occluders = _class_mask(parsing_mask, FRONT_OCCLUDERS | LOWER_CLASSES)
    keep_visible = cv2.GaussianBlur(1.0 - occluders.astype(np.float32), (5, 5), 0)
    final_alpha = np.clip(garment_layer_alpha * keep_visible, 0.0, 1.0)

    garment_u8 = np.clip(garment_layer_rgb, 0, 255).astype(np.uint8)
    shaded = _apply_body_shading(person_rgb, garment_u8, final_alpha).astype(np.float32)

    a3 = final_alpha[:, :, None]
    return np.clip(a3 * shaded + (1.0 - a3) * base_rgb, 0, 255).astype(np.uint8)


def _fallback_target_box(
    parsing_mask: np.ndarray,
    category: str,
    keypoints: np.ndarray | None,
    person_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
    h, w = parsing_mask.shape
    fallback = np.zeros((h, w), dtype=np.uint8)

    if keypoints is not None and len(keypoints) >= 13:
        ls, rs, lh, rh = keypoints[5], keypoints[6], keypoints[11], keypoints[12]
        if min(ls[2], rs[2], lh[2], rh[2]) > 0.25:
            sh_w = max(20.0, abs(ls[0] - rs[0]))
            x0 = int(max(0, min(ls[0], rs[0], lh[0], rh[0]) - 0.35 * sh_w))
            x1 = int(min(w, max(ls[0], rs[0], lh[0], rh[0]) + 0.35 * sh_w))
            top_y = int(max(0, min(ls[1], rs[1]) - 0.1 * sh_w))
            hip_y = int(min(h, max(lh[1], rh[1])))
            if category == "Upper-body":
                fallback[top_y:max(top_y + 20, hip_y), x0:max(x0 + 20, x1)] = 1
                return fallback
            if category == "Lower-body":
                bottom_y = h
                if len(keypoints) >= 17 and max(keypoints[15][2], keypoints[16][2]) > 0.25:
                    bottom_y = int(min(h, max(keypoints[15][1], keypoints[16][1])))
                fallback[hip_y:max(hip_y + 20, bottom_y), x0:max(x0 + 20, x1)] = 1
                return fallback
            bottom_y = int(min(h, hip_y + int((hip_y - top_y) * 0.75)))
            fallback[top_y:max(top_y + 20, bottom_y), x0:max(x0 + 20, x1)] = 1
            return fallback

    if person_box is not None:
        bx1, by1, bx2, by2 = person_box
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
    else:
        ys, xs = np.where(parsing_mask > 0)
        if len(xs) == 0:
            bx1, by1, bx2, by2 = int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.9)
        else:
            bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    bw, bh = max(20, bx2 - bx1), max(40, by2 - by1)
    pad_x = int(bw * 0.12)
    x0, x1 = min(w - 1, bx1 + pad_x), max(1, bx2 - pad_x)
    if category == "Upper-body":
        y0, y1 = by1 + int(bh * 0.18), by1 + int(bh * 0.56)
    elif category == "Lower-body":
        y0, y1 = by1 + int(bh * 0.48), by1 + int(bh * 0.92)
    else:
        y0, y1 = by1 + int(bh * 0.18), by1 + int(bh * 0.82)
    fallback[max(0, y0):min(h, max(y0 + 10, y1)), max(0, x0):min(w, max(x0 + 10, x1))] = 1
    return fallback


def _build_target_mask(
    parsing_mask: np.ndarray,
    category: str,
    keypoints: np.ndarray | None,
    person_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
    h, w = parsing_mask.shape
    min_pixels = max(250, int(h * w * 0.005))

    if category == "Lower-body":
        mask = _class_mask(parsing_mask, LOWER_CLASSES)
        if mask.sum() < min_pixels:
            dress = _class_mask(parsing_mask, DRESS_CLASSES)
            if dress.sum() >= min_pixels:
                ys = np.where(dress > 0)[0]
                mid_y = int((ys.min() + ys.max()) * 0.5)
                dress[:mid_y, :] = 0
                mask = dress
            else:
                legs = _class_mask(parsing_mask, {LIP_LABELS["left_leg"], LIP_LABELS["right_leg"]})
                if legs.sum() >= min_pixels:
                    mask = cv2.dilate(legs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    elif category == "Dress":
        mask = _class_mask(parsing_mask, DRESS_CLASSES)
        if mask.sum() < min_pixels:
            mask = _class_mask(parsing_mask, UPPER_CLASSES | LOWER_CLASSES)
    else:
        mask = _class_mask(parsing_mask, UPPER_CLASSES)
        if mask.sum() < min_pixels:
            dress = _class_mask(parsing_mask, DRESS_CLASSES)
            if dress.sum() >= min_pixels:
                ys = np.where(dress > 0)[0]
                mid_y = int(ys.min() + (ys.max() - ys.min()) * 0.55)
                dress[mid_y:, :] = 0
                mask = dress

    if mask.sum() < min_pixels:
        mask = _fallback_target_box(parsing_mask, category, keypoints, person_box)

    mask = _keep_significant_components(mask, min_ratio=0.08)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return (mask > 0).astype(np.uint8)


def _row_spans(mask: np.ndarray, y0: int, y1: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute smoothed (left_x, right_x) spans for rows y0..y1 inclusive."""
    count = y1 - y0 + 1
    lefts = np.full(count, np.nan, dtype=np.float32)
    rights = np.full(count, np.nan, dtype=np.float32)
    for idx, y in enumerate(range(y0, y1 + 1)):
        xs = np.where(mask[y] > 0)[0]
        if len(xs) > 0:
            lefts[idx] = float(xs[0])
            rights[idx] = float(xs[-1])

    valid = np.where(~np.isnan(lefts))[0]
    if len(valid) == 0:
        w = mask.shape[1]
        return np.zeros(count, dtype=np.float32), np.full(count, float(w - 1), dtype=np.float32)

    indices = np.arange(count)
    lefts = np.interp(indices, valid, lefts[valid]).astype(np.float32)
    rights = np.interp(indices, valid, rights[valid]).astype(np.float32)

    k = max(5, min(15, (count // 16) | 1))
    kernel = np.ones(k, dtype=np.float32) / k
    pad = k // 2
    lefts = np.convolve(np.pad(lefts, pad, mode="edge"), kernel, mode="valid")
    rights = np.convolve(np.pad(rights, pad, mode="edge"), kernel, mode="valid")
    rights = np.maximum(rights, lefts + 2.0)
    return lefts, rights


def _warp_garment_to_silhouette(
    garment_rgb: np.ndarray,
    garment_alpha: np.ndarray,
    target_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ph, pw = target_mask.shape
    gh, gw = garment_rgb.shape[:2]

    ys = np.where(target_mask > 0)[0]
    if len(ys) == 0:
        return np.zeros((ph, pw, 3), dtype=np.uint8), np.zeros((ph, pw), dtype=np.float32)
    ty0, ty1 = int(ys.min()), int(ys.max())
    if ty1 <= ty0:
        return np.zeros((ph, pw, 3), dtype=np.uint8), np.zeros((ph, pw), dtype=np.float32)

    tx_left, tx_right = _row_spans(target_mask, ty0, ty1)
    g_active = (garment_alpha > 0.35).astype(np.uint8)
    gx_left, gx_right = _row_spans(g_active, 0, gh - 1)

    map_x = np.full((ph, pw), -1.0, dtype=np.float32)
    map_y = np.full((ph, pw), -1.0, dtype=np.float32)

    target_span = max(1, ty1 - ty0)
    for idx, y in enumerate(range(ty0, ty1 + 1)):
        xl = int(max(0, np.floor(tx_left[idx])))
        xr = int(min(pw - 1, np.ceil(tx_right[idx])))
        if xr <= xl:
            continue
        v = idx / target_span
        gy = v * (gh - 1)
        gy_idx = int(np.clip(round(gy), 0, gh - 1))
        gxl, gxr = gx_left[gy_idx], gx_right[gy_idx]

        xs = np.arange(xl, xr + 1, dtype=np.float32)
        u = np.clip((xs - tx_left[idx]) / max(1.0, tx_right[idx] - tx_left[idx]), 0.0, 1.0)
        map_x[y, xl:xr + 1] = gxl + u * (gxr - gxl)
        map_y[y, xl:xr + 1] = gy

    warped_rgb = cv2.remap(
        garment_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_alpha = cv2.remap(
        garment_alpha,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return warped_rgb, np.clip(warped_alpha, 0.0, 1.0)


def _apply_body_shading(
    person_rgb: np.ndarray,
    warped_rgb: np.ndarray,
    blend_mask: np.ndarray,
) -> np.ndarray:
    active = blend_mask > 0.15
    if not np.any(active):
        return warped_rgb

    person_lab = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    garment_lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    ys, xs = np.where(active)
    span = max(24, int(max(ys.max() - ys.min(), xs.max() - xs.min())))
    k = max(25, (int(span * 0.18) | 1))
    l_smooth = cv2.GaussianBlur(person_lab[:, :, 0], (k, k), 0)
    mean_l = max(25.0, float(l_smooth[active].mean()))
    shading_ratio = np.clip(l_smooth / mean_l, 0.86, 1.14)

    l_g = garment_lab[:, :, 0]
    garment_lab[:, :, 0] = np.clip(0.84 * l_g + 0.16 * (l_g * shading_ratio), 0.0, 255.0)
    return cv2.cvtColor(garment_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _fallback_parsing_mask(
    person_rgb: np.ndarray,
    person_box: tuple[int, int, int, int] | None,
    keypoints: np.ndarray | None,
) -> np.ndarray:
    """Estimate a coarse LIP-style mask via YOLO box + GrabCut if SCHP is unavailable."""
    h, w = person_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if person_box is None:
        bx1, by1, bx2, by2 = int(w * 0.15), int(h * 0.05), int(w * 0.85), int(h * 0.96)
    else:
        bx1, by1, bx2, by2 = person_box
        bx1, by1 = max(1, bx1), max(1, by1)
        bx2, by2 = min(w - 2, bx2), min(h - 2, by2)
    bw, bh = max(20, bx2 - bx1), max(40, by2 - by1)

    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(person_rgb, gc_mask, (bx1, by1, bw, bh), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except Exception:
        fg = np.zeros((h, w), dtype=np.uint8)
        fg[by1:by2, bx1:bx2] = 1
    if float(fg.mean()) < 0.02:
        fg[by1:by2, bx1:bx2] = 1

    head_bottom = by1 + int(bh * 0.18)
    waist_y = by1 + int(bh * 0.54)
    ankle_y = by1 + int(bh * 0.92)
    if keypoints is not None and len(keypoints) >= 13:
        if min(keypoints[5][2], keypoints[6][2]) > 0.25:
            head_bottom = int(max(by1, min(keypoints[5][1], keypoints[6][1]) - 0.03 * bh))
        if min(keypoints[11][2], keypoints[12][2]) > 0.25:
            waist_y = int(max(head_bottom + 20, max(keypoints[11][1], keypoints[12][1])))

    fg_u8 = fg > 0
    mask[fg_u8] = LIP_LABELS["upper_clothes"]
    head_zone = fg_u8.copy()
    head_zone[head_bottom:, :] = False
    mask[head_zone] = LIP_LABELS["face"]
    lower_zone = fg_u8.copy()
    lower_zone[:waist_y, :] = False
    lower_zone[ankle_y:, :] = False
    mask[lower_zone] = LIP_LABELS["pants"]
    return mask


def generate_legacy_tryon(person_path: str, garment_path: str, category: str) -> str:
    """Impose the uploaded garment onto the person photo using local perception models."""
    for label, file_path in (("person", person_path), ("garment", garment_path)):
        if not file_path or not Path(file_path).is_file():
            raise FileNotFoundError(f"The uploaded {label} image is missing or unavailable.")

    person_box = detect_person_box(person_path)
    keypoints = estimate_pose_keypoints(person_path)
    try:
        person_pil, parsing_mask = predict_parsing_mask(person_path)
        person_rgb = np.asarray(person_pil)
    except Exception:
        person_rgb = np.asarray(Image.open(person_path).convert("RGB"))
        parsing_mask = _fallback_parsing_mask(person_rgb, person_box, keypoints)

    garment_rgb, garment_alpha = _extract_garment(garment_path, category)

    composited: np.ndarray | None = None
    if category == "Upper-body" and keypoints is not None:
        composited = _impose_upper_body_with_pose(person_rgb, parsing_mask, garment_rgb, garment_alpha, keypoints)

    if composited is None:
        target_mask = _build_target_mask(parsing_mask, category, keypoints, person_box)
        warped_rgb, warped_alpha = _warp_garment_to_silhouette(garment_rgb, garment_alpha, target_mask)
        occluders = _class_mask(parsing_mask, FRONT_OCCLUDERS)
        if category == "Lower-body":
            occluders = np.maximum(
                occluders,
                _class_mask(parsing_mask, {LIP_LABELS["left_shoe"], LIP_LABELS["right_shoe"]}),
            )
        keep_visible = cv2.GaussianBlur(1.0 - occluders.astype(np.float32), (5, 5), 0)
        target_soft = cv2.GaussianBlur(target_mask.astype(np.float32), (5, 5), 0)
        blend_alpha = np.clip(warped_alpha * target_soft * keep_visible, 0.0, 1.0)
        shaded_garment = _apply_body_shading(person_rgb, warped_rgb, blend_alpha)
        alpha_3 = blend_alpha[:, :, None]
        composited = (
            alpha_3 * shaded_garment.astype(np.float32)
            + (1.0 - alpha_3) * person_rgb.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"tryon_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
    Image.fromarray(composited).save(out_path)
    return str(out_path.resolve())


def generate_tryon(person_path: str, garment_path: str, category: str) -> str:
    from vton.catvton_backend import generate
    result, _mask = generate(person_path, garment_path, category)
    return result
