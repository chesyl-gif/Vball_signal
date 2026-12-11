import os
import re
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pillow_heif
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Register HEIC opener for Apple iPhone images
pillow_heif.register_heif_opener()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "gesture_images")
POSE_MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

# Balanced sampling: 2 representative still keyframes per motion clip (x2 orig+mirrored = 4 base views, matching 4 static photos/class)
KEYFRAMES_PER_MOTION_CLIP = 2
SEQ_LEN = 16
STATIC_AUG_COPIES = 10
MOTION_KEYFRAME_AUG_COPIES = 8
MEDIA_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".heic"}
STATIC_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}

ARM_JOINTS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

# Official volleyball calls that use penalty cards (FIVB rules)
CARD_CALLS = {
    "Delay_Warning": {
        "card": "YELLOW CARD",
        "description": "Delay Warning (Yellow card at wrist)",
    },
    "Delay_Penalty": {
        "card": "RED CARD",
        "description": "Delay Penalty (Red card at wrist)",
    },
    "Misconduct_Warning": {
        "card": "YELLOW CARD",
        "description": "Misconduct Warning (Yellow card raised)",
    },
    "Misconduct_Penalty": {
        "card": "RED CARD",
        "description": "Misconduct Penalty (Red card raised)",
    },
    "Expulsion": {
        "card": "RED & YELLOW (SAME HAND)",
        "description": "Expulsion (Both cards held together in one hand)",
    },
    "Disqualification": {
        "card": "RED & YELLOW (SEPARATE HANDS)",
        "description": "Disqualification (Cards held separately in both hands)",
    },
}

# Calibrated HSV ranges: rejects beige walls (S<112, V<170) and dark maroon shirts (V<175 on upper red hue)
COLOR_RANGES = {
    "YELLOW CARD": {
        "ranges": [((19, 112, 170), (36, 255, 255))],
        "box_color": (0, 230, 255),
        "min_ratio": 0.012,
        "min_mean_sat": 115.0,
        "min_mean_val": 175.0,
    },
    "RED CARD": {
        "ranges": [((0, 120, 162), (9, 255, 255)), ((170, 125, 175), (180, 255, 255))],
        "box_color": (0, 0, 255),
        "min_ratio": 0.010,
        "min_mean_sat": 120.0,
        "min_mean_val": 170.0,
    },
}


def build_feature_columns():
    """Preserve the exact 258 landmark columns plus 11 card/spatial relationship columns (269 total)."""
    cols = []
    for i in range(33):
        cols.extend([f"pose_{i}_x", f"pose_{i}_y", f"pose_{i}_z", f"pose_{i}_visibility"])
    for i in range(21):
        cols.extend([f"left_hand_{i}_x", f"left_hand_{i}_y", f"left_hand_{i}_z"])
    for i in range(21):
        cols.extend([f"right_hand_{i}_x", f"right_hand_{i}_y", f"right_hand_{i}_z"])
    cols.extend([
        "card_has_yellow",
        "card_has_red",
        "card_yellow_conf",
        "card_red_conf",
        "card_same_hand",
        "card_opposite_hands",
        "wrist_dist_norm",
        "raised_hands_ratio",
        "card_at_opp_wrist",
        "card_above_shoulder",
        "card_pair_dist_norm",
    ])
    return cols


FEATURE_COLUMNS = build_feature_columns()
LANDMARK_DIM = 258
TOTAL_FEATURE_DIM = len(FEATURE_COLUMNS)  # 266


def apply_landmark_focus(X):
    """
    Zero noisy face (pose 1..10 -> cols 4..44) and lower-body/leg (pose 23..32 -> cols 92..132)
    dimensions inside the preserved 258-landmark schema to eliminate camera-crop variance.
    """
    X_out = np.array(X, dtype=np.float32, copy=True)
    if X_out.ndim == 1:
        X_out[4:44] = 0.0
        X_out[92:132] = 0.0
    else:
        X_out[:, 4:44] = 0.0
        X_out[:, 92:132] = 0.0
    return X_out


class StaticEnsembleClassifier:
    """Drop-in scikit-learn compatible wrapper combining RF, Regularized MLP, and fast L2 LogisticRegression."""

    def __init__(self, rf_model, mlp_model, classes, feature_columns=None, mode="fast_neural", lr_model=None):
        self.rf_model = rf_model
        self.mlp_model = mlp_model
        self.lr_model = lr_model
        self.classes_ = np.array(classes)
        self.feature_columns = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
        self.mode = mode

    def predict_fast_proba(self, X):
        """Sub-millisecond (~0.7ms) deterministic neural+linear inference for real-time webcam frames."""
        X_arr = apply_landmark_focus(X)
        mlp_p = self.mlp_model.predict_proba(X_arr)
        lr_m = getattr(self, "lr_model", None)
        if lr_m is not None:
            return 0.70 * mlp_p + 0.30 * lr_m.predict_proba(X_arr)
        return mlp_p

    def predict_proba(self, X):
        X_arr = apply_landmark_focus(X)
        if self.mode == "fast_neural" and getattr(self, "lr_model", None) is not None:
            return 0.70 * self.mlp_model.predict_proba(X_arr) + 0.30 * self.lr_model.predict_proba(X_arr)
        if self.mode == "rf":
            return self.rf_model.predict_proba(X_arr)
        if self.mode == "mlp":
            return self.mlp_model.predict_proba(X_arr)
        return 0.5 * self.rf_model.predict_proba(X_arr) + 0.5 * self.mlp_model.predict_proba(X_arr)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def parse_label_from_filename(filename):
    """Extract canonical signal class name from dataset filenames."""
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"\s*\(\d+\)$", "", stem).strip()

    lower_stem = stem.lower()
    if lower_stem in ["end_of_set", "end_of_set_or_match"]:
        return "End_Of_Set_Or_Match"

    stem = stem.replace("-", "_").replace(" ", "_")
    stem = re.sub(r"_+", "_", stem).strip("_")
    parts = [p.capitalize() for p in stem.split("_") if p]
    return "_".join(parts)


def _downscale_rgb(rgb_frame, max_dim=960):
    """Resize large images/frames down to max_dim on the longest side to save RAM and speed up MediaPipe."""
    h, w = rgb_frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return rgb_frame
    scale = max_dim / float(longest)
    return cv2.resize(rgb_frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _get_shoulder_frame(pose_lms, aspect=1.0):
    """Return isotropic shoulder midpoint (x*aspect, y, z*aspect) and shoulder width scale."""
    if pose_lms is None:
        return np.array([0.5 * aspect, 0.5, 0.0], dtype=np.float32), 0.25 * aspect
    ls = np.array([pose_lms[11].x * aspect, pose_lms[11].y, pose_lms[11].z * aspect], dtype=np.float32)
    rs = np.array([pose_lms[12].x * aspect, pose_lms[12].y, pose_lms[12].z * aspect], dtype=np.float32)
    mid = (ls + rs) * 0.5
    width = float(np.linalg.norm(ls[:2] - rs[:2]))
    if width < 1e-4:
        width = 0.25 * aspect
    return mid, width


def normalize_single_hand_3d(hand_lms, aspect=1.0):
    """Normalize 21 3D hand landmarks in isotropic pixel aspect relative to wrist (63 features)."""
    pts = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in hand_lms], dtype=np.float32)
    pts = pts - pts[0]
    span = float(np.max(np.abs(pts[:, :2])))
    if span < 1e-5:
        span = 1.0
    pts = pts / span
    return pts.flatten().tolist()


def match_hands_3d(hand_landmarks, pose_lms, aspect=1.0):
    """Assign detected hands to Left vs Right wrist using isotropic distance to pose wrists (63 + 63 features)."""
    left_feats = [0.0] * 63
    right_feats = [0.0] * 63
    side_map = {}  # index in hand_landmarks -> "left" or "right"

    if not hand_landmarks:
        return left_feats, right_feats, side_map

    if pose_lms is not None:
        lw = np.array([pose_lms[15].x * aspect, pose_lms[15].y])
        rw = np.array([pose_lms[16].x * aspect, pose_lms[16].y])

        if len(hand_landmarks) == 1:
            hw = np.array([hand_landmarks[0][0].x * aspect, hand_landmarks[0][0].y])
            if np.linalg.norm(hw - lw) <= np.linalg.norm(hw - rw):
                left_feats = normalize_single_hand_3d(hand_landmarks[0], aspect=aspect)
                side_map[0] = "left"
            else:
                right_feats = normalize_single_hand_3d(hand_landmarks[0], aspect=aspect)
                side_map[0] = "right"
        else:
            hw0 = np.array([hand_landmarks[0][0].x * aspect, hand_landmarks[0][0].y])
            hw1 = np.array([hand_landmarks[1][0].x * aspect, hand_landmarks[1][0].y])
            cost_direct = np.linalg.norm(hw0 - lw) + np.linalg.norm(hw1 - rw)
            cost_swapped = np.linalg.norm(hw0 - rw) + np.linalg.norm(hw1 - lw)
            if cost_direct <= cost_swapped:
                left_feats = normalize_single_hand_3d(hand_landmarks[0], aspect=aspect)
                right_feats = normalize_single_hand_3d(hand_landmarks[1], aspect=aspect)
                side_map[0], side_map[1] = "left", "right"
            else:
                left_feats = normalize_single_hand_3d(hand_landmarks[1], aspect=aspect)
                right_feats = normalize_single_hand_3d(hand_landmarks[0], aspect=aspect)
                side_map[0], side_map[1] = "right", "left"
    else:
        sorted_idx = sorted(range(len(hand_landmarks)), key=lambda idx: hand_landmarks[idx][0].x)
        if len(sorted_idx) >= 2:
            left_feats = normalize_single_hand_3d(hand_landmarks[sorted_idx[0]], aspect=aspect)
            right_feats = normalize_single_hand_3d(hand_landmarks[sorted_idx[1]], aspect=aspect)
            side_map[sorted_idx[0]] = "left"
            side_map[sorted_idx[1]] = "right"
        else:
            idx0 = sorted_idx[0]
            feats = normalize_single_hand_3d(hand_landmarks[idx0], aspect=aspect)
            if hand_landmarks[idx0][0].x < 0.5:
                left_feats = feats
                side_map[idx0] = "left"
            else:
                right_feats = feats
                side_map[idx0] = "right"

    return left_feats, right_feats, side_map


def extract_258_normalized_landmarks(pose_lms, hand_lms, aspect=1.0):
    """
    Preserve the 258-landmark schema (33*4 pose + 21*3 left hand + 21*3 right hand)
    using isotropic aspect-corrected shoulder centering/scaling for cross-camera invariance.
    """
    pose_vec = [0.0] * 132
    if pose_lms is not None:
        mid, sw = _get_shoulder_frame(pose_lms, aspect=aspect)
        for i, lm in enumerate(pose_lms):
            vis = float(getattr(lm, "visibility", 1.0))
            pose_vec[i * 4 : i * 4 + 4] = [
                float(((lm.x * aspect) - mid[0]) / sw),
                float((lm.y - mid[1]) / sw),
                float(((lm.z * aspect) - mid[2]) / sw),
                vis,
            ]

    left_feats, right_feats, side_map = match_hands_3d(hand_lms, pose_lms, aspect=aspect)
    return pose_vec + left_feats + right_feats, side_map


def _get_active_hand_flags(pose_lms, aspect=1.0):
    """Determine which side ('left', 'right') is raised or held in the torso/chest signaling zone."""
    if pose_lms is None:
        return True, True, 0.0, 0.0

    mid, sw = _get_shoulder_frame(pose_lms, aspect=aspect)
    lw = np.array([pose_lms[15].x * aspect, pose_lms[15].y])
    rw = np.array([pose_lms[16].x * aspect, pose_lms[16].y])
    le = np.array([pose_lms[13].x * aspect, pose_lms[13].y])
    re = np.array([pose_lms[14].x * aspect, pose_lms[14].y])

    wrist_dist_norm = min(4.0, float(np.linalg.norm(lw - rw)) / sw)

    # Relaxed torso/shoulder signaling zone so chest-height cards (e.g. Disqualification) are never dropped
    l_raised = (lw[1] <= mid[1] + 0.90 * sw) or (lw[1] < le[1] - 0.05 * sw)
    r_raised = (rw[1] <= mid[1] + 0.90 * sw) or (rw[1] < re[1] - 0.05 * sw)

    near_each_other = wrist_dist_norm <= 1.25
    l_active = bool(l_raised or (r_raised and near_each_other))
    r_active = bool(r_raised or (l_raised and near_each_other))

    # Preserve exact 0.35*sw wrist-height ratio for non-card gestures (card_above_shoulder handles card height separately)
    raised_ratio = (int(lw[1] <= mid[1] + 0.35 * sw) + int(rw[1] <= mid[1] + 0.35 * sw)) / 2.0
    return l_active, r_active, wrist_dist_norm, raised_ratio


def _infer_card_side(cx_n, cy_n, pose_lms, hand_lms, side_map, aspect):
    """Assign a detected card center to 'left' or 'right' using closest pose/hand wrist."""
    pt = np.array([cx_n * aspect, cy_n], dtype=np.float32)
    candidates = []
    if pose_lms is not None:
        candidates.append(("left", np.array([pose_lms[15].x * aspect, pose_lms[15].y], dtype=np.float32)))
        candidates.append(("right", np.array([pose_lms[16].x * aspect, pose_lms[16].y], dtype=np.float32)))
    if hand_lms:
        for i, h_pts in enumerate(hand_lms):
            side = (side_map or {}).get(i, "left" if h_pts[0].x < 0.5 else "right")
            candidates.append((side, np.array([h_pts[0].x * aspect, h_pts[0].y], dtype=np.float32)))
    if candidates:
        return min(candidates, key=lambda item: float(np.linalg.norm(pt - item[1])))[0]
    return "left" if cx_n < 0.5 else "right"


def _box_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(a1 + a2 - inter)


def _scan_roi_for_colors(
    frame_bgr,
    x1,
    y1,
    x2,
    y2,
    loc_name,
    default_side,
    pose_lms,
    hand_lms,
    side_map,
    target_colors=None,
    is_fallback=False,
):
    """Run independent Yellow and Red HSV segmentation + geometric validation on one ROI."""
    h, w = frame_bgr.shape[:2]
    aspect = w / float(h)
    roi_w, roi_h = (x2 - x1), (y2 - y1)
    if roi_w <= 0 or roi_h <= 0:
        return []

    crop_bgr = frame_bgr[y1:y2, x1:x2]
    inv_scale = 1.0
    if is_fallback and max(roi_w, roi_h) > 360:
        # Downscale wide upper-body fallback crop by 2x (4x fewer pixels -> ~1ms vs ~4ms)
        crop_bgr = cv2.resize(crop_bgr, (max(1, roi_w // 2), max(1, roi_h // 2)), interpolation=cv2.INTER_AREA)
        inv_scale = 2.0

    ch, cw = crop_bgr.shape[:2]
    area = cw * ch
    roi_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    found = []
    min_contour_area = (
        max(24, int((w * h) * 0.00085 / (inv_scale * inv_scale)))
        if is_fallback
        else max(28, int((w * h) * 0.00028))
    )
    min_extent = 0.45 if is_fallback else 0.35

    for color_name, cfg in COLOR_RANGES.items():
        if target_colors is not None and color_name not in target_colors:
            continue

        combined_mask = np.zeros((ch, cw), dtype=np.uint8)
        for lower, upper in cfg["ranges"]:
            m = cv2.inRange(roi_hsv, np.array(lower), np.array(upper))
            combined_mask = cv2.bitwise_or(combined_mask, m)

        k_sz = 3 if (min(w, h) < 500 or inv_scale > 1.0) else 5
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
        clean_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        # Close tiny splits caused by fingers crossing a card
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

        pts_count = cv2.countNonZero(clean_mask)
        ratio = pts_count / float(area)
        min_ratio = (0.0025 if is_fallback else cfg["min_ratio"])
        if ratio < min_ratio:
            continue

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Sort largest contours first (check up to 3 so split/overlapping cards are captured)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        min_px_dim = 4 if inv_scale > 1.0 else 6
        for c in contours:
            c_area = cv2.contourArea(c)
            if c_area < min_contour_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(c)
            if bw < min_px_dim or bh < min_px_dim:
                continue
            ar = max(bw, bh) / float(max(1, min(bw, bh)))
            extent = c_area / float(bw * bh)
            if ar > 4.2 or extent < min_extent:
                continue

            # Reject pale walls / warm skin / dark shirts by checking mean saturation & brightness inside contour mask
            sub_mask = clean_mask[by : by + bh, bx : bx + bw]
            mean_sat = float(cv2.mean(roi_hsv[by : by + bh, bx : bx + bw, 1], mask=sub_mask)[0])
            mean_val = float(cv2.mean(roi_hsv[by : by + bh, bx : bx + bw, 2], mask=sub_mask)[0])
            req_sat = cfg["min_mean_sat"] + (10.0 if is_fallback else 0.0)
            req_val = cfg["min_mean_val"] + (10.0 if is_fallback else 0.0)
            if mean_sat < req_sat or mean_val < req_val:
                continue

            card_box = (
                x1 + int(bx * inv_scale),
                y1 + int(by * inv_scale),
                min(w, x1 + int((bx + bw) * inv_scale)),
                min(h, y1 + int((by + bh) * inv_scale)),
            )
            cx_n = (card_box[0] + card_box[2]) / (2.0 * w)
            cy_n = (card_box[1] + card_box[3]) / (2.0 * h)
            side = (
                default_side
                if default_side is not None
                else _infer_card_side(cx_n, cy_n, pose_lms, hand_lms, side_map, aspect)
            )
            # Confidence scales cleanly with contour pixel coverage relative to frame/ROI
            area_norm = (c_area * inv_scale * inv_scale) / float(max(1, w * h))
            conf = min(99.0, max(ratio * 350.0, area_norm * 4500.0))

            found.append({
                "color": color_name,
                "location": loc_name,
                "side": side,
                "confidence": conf,
                "box": card_box,
                "center_norm": (cx_n, cy_n),
                "box_color": cfg["box_color"],
            })

    return found


def detect_cards(frame_bgr, pose_lms, hand_lms, side_map=None):
    """
    Multi-stage simultaneous RED and YELLOW card detector:
      1) Expanded ROIs around all detected MediaPipe hands and active pose wrists/fingertips.
      2) Upper-body fallback scan if fewer than 2 distinct card colors are found in Pass 1.
      3) Independent per-color deduplication so Yellow + Red are never mutually suppressed.
    """
    h, w = frame_bgr.shape[:2]
    aspect = w / float(h)
    raw_detections = []

    if side_map is None and hand_lms:
        _, _, side_map = match_hands_3d(hand_lms, pose_lms, aspect=aspect)

    l_active, r_active, _, _ = _get_active_hand_flags(pose_lms, aspect=aspect)

    rois = []
    if pose_lms is not None:
        sw_px = float(np.linalg.norm([
            (pose_lms[11].x - pose_lms[12].x) * w,
            (pose_lms[11].y - pose_lms[12].y) * h,
        ]))
        sw_px = max(min(w, h) * 0.12, min(min(w, h) * 0.40, sw_px))
        box_r = max(48, min(int(min(w, h) * 0.24), int(sw_px * 0.80)))
    else:
        box_r = int(min(w, h) * 0.18)

    # Always scan every detected MediaPipe hand (shifted slightly toward fingertips + upward for upright cards)
    if hand_lms is not None:
        for i, h_pts in enumerate(hand_lms):
            side = side_map.get(i, "left" if h_pts[0].x < 0.5 else "right")
            palm_x = int(((h_pts[0].x + 2.0 * h_pts[9].x + h_pts[12].x) * 0.25) * w)
            palm_y = int(((h_pts[0].y + 2.0 * h_pts[9].y + h_pts[12].y) * 0.25) * h - box_r * 0.12)
            rois.append((f"Hand {i+1}", side, palm_x, palm_y))

    # Add Pose wrist-to-index ROIs for active arms (covers hands occluded by cards where hand_landmarker misses)
    if pose_lms is not None:
        if l_active:
            lx = int((0.35 * pose_lms[15].x + 0.65 * pose_lms[19].x) * w)
            ly = int((0.35 * pose_lms[15].y + 0.65 * pose_lms[19].y) * h - box_r * 0.10)
            rois.append(("Left Hand", "left", lx, ly))
        if r_active:
            rx = int((0.35 * pose_lms[16].x + 0.65 * pose_lms[20].x) * w)
            ry = int((0.35 * pose_lms[16].y + 0.65 * pose_lms[20].y) * h - box_r * 0.10)
            rois.append(("Right Hand", "right", rx, ry))

    for loc_name, side, cx, cy in rois:
        x1, y1 = max(0, cx - box_r), max(0, cy - box_r)
        x2, y2 = min(w, cx + box_r), min(h, cy + box_r)
        raw_detections.extend(
            _scan_roi_for_colors(
                frame_bgr, x1, y1, x2, y2, loc_name, side, pose_lms, hand_lms, side_map, is_fallback=False
            )
        )

    # Pass 2: Upper-body fallback scan for any missing card color (catches lowered/cropped/occluded cards)
    found_colors = {d["color"] for d in raw_detections}
    missing_colors = set(COLOR_RANGES.keys()) - found_colors
    if missing_colors:
        if pose_lms is not None:
            mid_x = 0.5 * (pose_lms[11].x + pose_lms[12].x)
            fb_half_w = max(0.32, abs(pose_lms[11].x - pose_lms[12].x) * 2.4)
            fx1 = max(0, int((mid_x - fb_half_w) * w))
            fx2 = min(w, int((mid_x + fb_half_w) * w))
            fy1 = 0
            fy2 = min(h, int(max(pose_lms[11].y, pose_lms[12].y, 0.55) * h + 0.35 * h))
        else:
            fx1, fy1, fx2, fy2 = int(0.08 * w), 0, int(0.92 * w), int(0.85 * h)

        raw_detections.extend(
            _scan_roi_for_colors(
                frame_bgr,
                fx1,
                fy1,
                fx2,
                fy2,
                "Upper Body",
                None,
                pose_lms,
                hand_lms,
                side_map,
                target_colors=missing_colors,
                is_fallback=True,
            )
        )

    # Deduplicate independently per color (keep highest confidence box; never let Yellow suppress Red)
    detections = []
    min_sep = max(24, int(min(w, h) * 0.09))
    for d in sorted(raw_detections, key=lambda item: -item["confidence"]):
        duplicate = any(
            kept["color"] == d["color"]
            and (
                _box_iou(kept["box"], d["box"]) > 0.15
                or (
                    abs((kept["box"][0] + kept["box"][2]) - (d["box"][0] + d["box"][2])) * 0.5 < min_sep
                    and abs((kept["box"][1] + kept["box"][3]) - (d["box"][1] + d["box"][3])) * 0.5 < min_sep
                )
            )
            for kept in detections
        )
        if not duplicate:
            detections.append(d)

    return detections


def extract_card_spatial_features(frame_bgr, pose_lms, hand_lms, color_dets=None, side_map=None, aspect=1.0):
    """
    Compute 11 card & relative spatial features that separate all 6 card signals from each other and non-card calls:
      [has_yellow, has_red, yellow_conf, red_conf, same_hand, opposite_hands,
       wrist_dist_norm, raised_hands_ratio, card_at_opp_wrist, card_above_shoulder, card_pair_dist_norm]
    """
    if frame_bgr is not None:
        h_f, w_f = frame_bgr.shape[:2]
        aspect = w_f / float(h_f)

    if color_dets is None:
        if frame_bgr is not None and (pose_lms is not None or hand_lms is not None):
            color_dets = detect_cards(frame_bgr, pose_lms, hand_lms, side_map=side_map)
        else:
            color_dets = []

    mid, sw = _get_shoulder_frame(pose_lms, aspect=aspect)
    _, _, wrist_dist_norm, raised_ratio = _get_active_hand_flags(pose_lms, aspect=aspect)

    y_dets = [d for d in color_dets if "YELLOW" in d["color"]]
    r_dets = [d for d in color_dets if "RED" in d["color"]]

    yellow_conf = max((d["confidence"] / 100.0 for d in y_dets), default=0.0)
    red_conf = max((d["confidence"] / 100.0 for d in r_dets), default=0.0)
    has_yellow = 1.0 if y_dets else 0.0
    has_red = 1.0 if r_dets else 0.0

    same_hand = 0.0
    opposite_hands = 0.0
    card_pair_dist_norm = 0.0
    if y_dets and r_dets:
        best_y = max(y_dets, key=lambda d: d["confidence"])
        best_r = max(r_dets, key=lambda d: d["confidence"])
        yc = np.array([best_y["center_norm"][0] * aspect, best_y["center_norm"][1]])
        rc = np.array([best_r["center_norm"][0] * aspect, best_r["center_norm"][1]])
        card_pair_dist_norm = min(4.0, float(np.linalg.norm(yc - rc)) / sw)

        if card_pair_dist_norm < 0.52:
            same_hand = 1.0
        else:
            opposite_hands = 1.0

    # New spatial features separating Delay (covering opposite wrist) vs Misconduct (raised high)
    card_at_opp_wrist = 0.0
    card_above_shoulder = 0.0
    if color_dets and pose_lms is not None:
        lw = np.array([pose_lms[15].x * aspect, pose_lms[15].y], dtype=np.float32)
        rw = np.array([pose_lms[16].x * aspect, pose_lms[16].y], dtype=np.float32)
        best_card = max(color_dets, key=lambda d: d["confidence"])
        cc = np.array([best_card["center_norm"][0] * aspect, best_card["center_norm"][1]], dtype=np.float32)
        # Opposite wrist relative to the card's assigned side
        opp_wrist = rw if best_card["side"] == "left" else lw
        opp_dist = float(np.linalg.norm(cc - opp_wrist)) / sw
        card_at_opp_wrist = float(np.exp(-opp_dist / 0.55))
        card_above_shoulder = float(np.clip((mid[1] - best_card["center_norm"][1]) / sw, -2.0, 2.0))

    return [
        has_yellow,
        has_red,
        yellow_conf,
        red_conf,
        same_hand,
        opposite_hands,
        wrist_dist_norm,
        raised_ratio,
        card_at_opp_wrist,
        card_above_shoulder,
        card_pair_dist_norm,
    ]


def extract_full_feature_vector(frame_bgr, pose_lms, hand_lms):
    """Extract all 269 features (258 isotropic normalized landmarks + 11 card/spatial features) + raw card detections."""
    h_f, w_f = frame_bgr.shape[:2]
    aspect = w_f / float(h_f)
    lm_258, side_map = extract_258_normalized_landmarks(pose_lms, hand_lms, aspect=aspect)
    color_dets = detect_cards(frame_bgr, pose_lms, hand_lms, side_map=side_map) if (pose_lms is not None or hand_lms is not None) else []
    card_feats = extract_card_spatial_features(frame_bgr, pose_lms, hand_lms, color_dets=color_dets, side_map=side_map, aspect=aspect)
    return lm_258 + card_feats, color_dets


def extract_temporal_pose_step(pose_lms, aspect=1.0):
    """Extract 24 isotropic shoulder-normalized upper-body arm coords + 4 wrist coords (28 dims)."""
    if pose_lms is None:
        return np.zeros(28, dtype=np.float32)
    mid, sw = _get_shoulder_frame(pose_lms, aspect=aspect)
    arm_xy = []
    for idx in ARM_JOINTS:
        arm_xy.extend([
            float(((pose_lms[idx].x * aspect) - mid[0]) / sw),
            float((pose_lms[idx].y - mid[1]) / sw),
        ])
    lw_x, lw_y = arm_xy[8], arm_xy[9]    # pose_15 relative index
    rw_x, rw_y = arm_xy[10], arm_xy[11]  # pose_16 relative index
    return np.array(arm_xy + [lw_x, lw_y, rw_x, rw_y], dtype=np.float32)


def _sample_motion_frames(file_path, n_seq=SEQ_LEN):
    """Single-pass grab/retrieve of n_seq evenly spaced frames without repeated seeking."""
    cap = cv2.VideoCapture(file_path)
    frames_rgb = []
    if cap.isOpened():
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            target_set = set(int(i) for i in np.linspace(0, total - 1, n_seq, dtype=int))
            idx = 0
            while True:
                grabbed = cap.grab()
                if not grabbed:
                    break
                if idx in target_set:
                    ret, bgr = cap.retrieve()
                    if ret and bgr is not None:
                        frames_rgb.append(_downscale_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_dim=720))
                idx += 1
        else:
            raw = []
            while cap.isOpened():
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                raw.append(_downscale_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_dim=720))
            if raw:
                idx = np.linspace(0, len(raw) - 1, n_seq, dtype=int)
                frames_rgb = [raw[i] for i in idx]
    cap.release()
    return frames_rgb


def load_static_rgb(file_path):
    """Load RGB image from self-captured static photos (.jpg/.heic/.png) with EXIF correction."""
    try:
        with Image.open(file_path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            return _downscale_rgb(np.array(pil_img.convert("RGB")), max_dim=640)
    except Exception:
        bgr = cv2.imread(file_path)
        if bgr is not None:
            return _downscale_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_dim=640)
    return None


def main():
    if not os.path.exists(POSE_MODEL_PATH) or not os.path.exists(HAND_MODEL_PATH):
        raise FileNotFoundError("Missing pose_landmarker_lite.task or hand_landmarker.task in models/")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_PATH}")

    pose_detector = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
            min_pose_detection_confidence=0.3,
            running_mode=vision.RunningMode.IMAGE,
        )
    )
    hand_detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
            num_hands=2,
            min_hand_detection_confidence=0.3,
            running_mode=vision.RunningMode.IMAGE,
        )
    )

    static_rows = []   # Raw base samples ONLY (augmentation happens strictly inside train folds to prevent leakage!)
    seq_X = []         # (N, SEQ_LEN, 28) temporal arm trajectories
    seq_y = []         # labels: 'Attack_Hit_Fault', 'Challenge_Request', or 'Static_Hold'
    seq_groups = []

    print(f"Extracting 258+8 features (no fold leakage) from '{DATASET_PATH}'...\n")

    all_files = sorted(os.listdir(DATASET_PATH))
    for idx_f, file_name in enumerate(all_files, 1):
        ext = os.path.splitext(file_name)[1].lower()
        if ext not in MEDIA_EXTS:
            continue

        label = parse_label_from_filename(file_name)
        if not label or re.match(r"^number_\d+$", label, re.IGNORECASE):
            continue

        if idx_f % 20 == 0 or ext == ".gif":
            print(f"  [{idx_f}/{len(all_files)}] Processing {file_name}...", flush=True)

        file_path = os.path.join(DATASET_PATH, file_name)

        try:
            if ext in STATIC_EXTS:
                rgb_frame = load_static_rgb(file_path)
                if rgb_frame is None:
                    continue

                for variant_tag, arr in [("orig", rgb_frame), ("flip", cv2.flip(rgb_frame, 1))]:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
                    pr = pose_detector.detect(mpi)
                    hr = hand_detector.detect(mpi)
                    pl = pr.pose_landmarks[0] if pr.pose_landmarks else None
                    hl = hr.hand_landmarks if hr.hand_landmarks else None
                    if pl is None and not hl:
                        continue

                    feats, _ = extract_full_feature_vector(bgr, pl, hl)
                    static_rows.append([label, file_name, variant_tag] + feats)

                    # Add static-hold temporal sequence from original pose
                    if variant_tag == "orig" and pl is not None:
                        step = extract_temporal_pose_step(pl, aspect=arr.shape[1] / float(arr.shape[0]))
                        seq = np.tile(step, (SEQ_LEN, 1))
                        seq_X.append(seq)
                        seq_y.append("Static_Hold")
                        seq_groups.append(file_name)

            elif ext == ".gif":
                # Self-captured dynamic gestures (Attack_Hit_Fault & Challenge_Request)
                seq_frames = _sample_motion_frames(file_path, n_seq=SEQ_LEN)
                if not seq_frames:
                    continue

                # Select KEYFRAMES_PER_MOTION_CLIP representative still frames (peak mid-action poses)
                kf_indices = np.linspace(3, max(3, len(seq_frames) - 3), KEYFRAMES_PER_MOTION_CLIP, dtype=int)
                kf_set = set(int(k) for k in kf_indices)

                for variant_tag, flip_flag in [("orig", False), ("flip", True)]:
                    traj_steps = []
                    for f_idx, rgb in enumerate(seq_frames):
                        arr = cv2.flip(rgb, 1) if flip_flag else rgb
                        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                        mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
                        pr = pose_detector.detect(mpi)
                        pl = pr.pose_landmarks[0] if pr.pose_landmarks else None

                        traj_steps.append(extract_temporal_pose_step(pl, aspect=arr.shape[1] / float(arr.shape[0])))

                        if f_idx in kf_set:
                            hr = hand_detector.detect(mpi)
                            hl = hr.hand_landmarks if hr.hand_landmarks else None
                            if pl is not None or hl:
                                feats, _ = extract_full_feature_vector(bgr, pl, hl)
                                static_rows.append([label, file_name, f"{variant_tag}_kf{f_idx}"] + feats)

                    if len(traj_steps) == SEQ_LEN:
                        seq_X.append(np.stack(traj_steps, axis=0))
                        seq_y.append(label)
                        seq_groups.append(file_name)

        except Exception as exc:
            print(f"Error processing {file_name}: {exc}")

    pose_detector.close()
    hand_detector.close()

    if not static_rows:
        raise RuntimeError("0 samples extracted from dataset.")

    columns = ["label", "source_group", "variant"] + FEATURE_COLUMNS
    df = pd.DataFrame(static_rows, columns=columns)
    output_csv = os.path.join(BASE_DIR, "referee_dataset.csv")
    df.to_csv(output_csv, index=False)

    print("--- Extracted Base Samples Per Class (orig + mirrored, balanced keyframes) ---")
    print(df.groupby("label")["source_group"].agg(["count", "nunique"]).to_string())
    print(f"\nSaved {len(df)} base rows ({TOTAL_FEATURE_DIM} features + metadata) across {df['label'].nunique()} classes to '{output_csv}'.")

    # Convert temporal sequences to (pos + frame-to-frame velocity) = (N, SEQ_LEN, 28)
    seq_arr = np.array(seq_X, dtype=np.float32)
    # Replace last 4 dims (raw wrist dupes) with frame-to-frame wrist velocity deltas (dlx, dly, drx, dry)
    deltas = np.zeros((seq_arr.shape[0], SEQ_LEN, 4), dtype=np.float32)
    deltas[:, 1:, :] = seq_arr[:, 1:, 24:28] - seq_arr[:, :-1, 24:28]
    seq_arr[:, :, 24:28] = deltas

    seq_out = os.path.join(BASE_DIR, "referee_sequences.npz")
    np.savez(
        seq_out,
        X=seq_arr,
        y=np.array(seq_y),
        groups=np.array(seq_groups),
    )
    print(f"Saved {len(seq_arr)} temporal sequences {seq_arr.shape} to '{seq_out}' ({dict(pd.Series(seq_y).value_counts())}).")


if __name__ == "__main__":
    main()
