import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import re
import math
import itertools
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "gesture_images")
POSE_MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

TARGET_SAMPLES_PER_CLASS = 80
GIF_FRAME_STEP = 2
MEDIA_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

if not os.path.exists(POSE_MODEL_PATH) or not os.path.exists(HAND_MODEL_PATH):
    raise FileNotFoundError("Missing pose_landmarker_lite.task or hand_landmarker.task in models/")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset folder not found: {DATASET_PATH}")

pose_detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
        min_pose_detection_confidence=0.25,
        running_mode=vision.RunningMode.IMAGE
    )
)

hand_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        num_hands=2,
        min_hand_detection_confidence=0.15,
        running_mode=vision.RunningMode.IMAGE
    )
)

ARM_JOINTS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
rng = np.random.default_rng(42)

def parse_label_from_filename(filename):
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"\s*\(\d+\)$", "", stem).strip()
    stem = re.sub(r"\s*_\s*", "_", stem)
    stem = re.sub(r"\s+", "_", stem)
    parts = [p.capitalize() for p in stem.split("_") if p]
    return "_".join(parts)

def upscale_if_small(rgb_frame, min_long_side=640):
    """Upscale small static images so MediaPipe detects hands accurately."""
    h, w, _ = rgb_frame.shape
    long_side = max(h, w)
    if long_side < min_long_side:
        scale = min_long_side / float(long_side)
        rgb_frame = cv2.resize(rgb_frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return rgb_frame

def load_rgb_frames(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    frames_rgb = []

    if ext == ".gif":
        raw_frames = []
        cap = cv2.VideoCapture(file_path)
        while cap.isOpened():
            ret, bgr_frame = cap.read()
            if not ret:
                break
            raw_frames.append(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if not raw_frames:
            try:
                from PIL import Image, ImageSequence
                with Image.open(file_path) as gif_img:
                    for frame in ImageSequence.Iterator(gif_img):
                        raw_frames.append(np.array(frame.convert("RGB")))
            except Exception:
                pass

        # Trim first/last 20% idle frames so only peak signal motion is learned
        if len(raw_frames) >= 10:
            trim = int(len(raw_frames) * 0.2)
            raw_frames = raw_frames[trim : len(raw_frames) - trim]

        frames_rgb = [upscale_if_small(f) for f in raw_frames[::GIF_FRAME_STEP]]

    elif ext in MEDIA_EXTS:
        bgr_img = cv2.imread(file_path)
        if bgr_img is not None:
            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            frames_rgb.append(upscale_if_small(rgb_img))

    return frames_rgb

def normalize_pose_arms(pose_lms):
    l_shoulder = np.array([pose_lms[11].x, pose_lms[11].y])
    r_shoulder = np.array([pose_lms[12].x, pose_lms[12].y])
    mid_shoulder = (l_shoulder + r_shoulder) / 2.0
    shoulder_width = np.linalg.norm(l_shoulder - r_shoulder)
    if shoulder_width < 1e-6:
        shoulder_width = 1.0

    feats = []
    for idx in ARM_JOINTS:
        pt = np.array([pose_lms[idx].x, pose_lms[idx].y])
        norm_pt = (pt - mid_shoulder) / shoulder_width
        feats.extend([norm_pt[0], norm_pt[1]])
    return feats, mid_shoulder[0]

def normalize_single_hand(hand_lms, img_w, img_h):
    pts = []
    for lm in hand_lms:
        px = min(int(lm.x * img_w), img_w - 1)
        py = min(int(lm.y * img_h), img_h - 1)
        pts.append([px, py])

    flat = list(itertools.chain.from_iterable(pts))
    base_x, base_y = flat[0], flat[1]
    for i in range(0, len(flat), 2):
        flat[i] -= base_x
        flat[i + 1] -= base_y

    max_val = max(map(abs, flat))
    if max_val == 0:
        max_val = 1.0
    return [v / max_val for v in flat]

def mirror_feature_vector(feats):
    """Horizontally mirror a 108-feature vector so both left and right webcam perspectives match."""
    pose = np.array(feats[:24], dtype=float).reshape(12, 2)
    l_hand = np.array(feats[24:66], dtype=float).reshape(21, 2)
    r_hand = np.array(feats[66:108], dtype=float).reshape(21, 2)

    # Flip X coordinates and swap left/right arm pairs (0<->1, 2<->3, 4<->5, 6<->7, 8<->9, 10<->11)
    pose[:, 0] *= -1.0
    swap_idx = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
    pose = pose[swap_idx]

    # Flip hand X coordinates and swap left-slot <-> right-slot hands
    l_hand[:, 0] *= -1.0
    r_hand[:, 0] *= -1.0
    return np.concatenate([pose.flatten(), r_hand.flatten(), l_hand.flatten()]).tolist()

def augment_feature_vector(feats):
    """Apply realistic 2D rotation, scale, and slight jitter without breaking joint geometry."""
    angle = math.radians(rng.uniform(-12.0, 12.0))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    scale = rng.uniform(0.92, 1.08)

    pose = np.array(feats[:24], dtype=float).reshape(12, 2)
    l_hand = np.array(feats[24:66], dtype=float).reshape(21, 2)
    r_hand = np.array(feats[66:108], dtype=float).reshape(21, 2)

    if np.any(pose != 0.0):
        pose = (pose @ rot_mat.T) * scale + rng.normal(0.0, 0.015, size=pose.shape)
    if np.any(l_hand != 0.0):
        l_hand = (l_hand @ rot_mat.T) + rng.normal(0.0, 0.012, size=l_hand.shape)
    if np.any(r_hand != 0.0):
        r_hand = (r_hand @ rot_mat.T) + rng.normal(0.0, 0.012, size=r_hand.shape)

    return np.concatenate([pose.flatten(), l_hand.flatten(), r_hand.flatten()]).tolist()

raw_class_samples = {}
hand_detect_stats = {}

print(f"Extracting and balancing referee signal features from '{DATASET_PATH}'...\n")

for file_name in sorted(os.listdir(DATASET_PATH)):
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in MEDIA_EXTS:
        continue

    label = parse_label_from_filename(file_name)
    if not label or re.match(r"^number_\d+$", label, re.IGNORECASE):
        continue

    file_path = os.path.join(DATASET_PATH, file_name)
    try:
        rgb_frames = load_rgb_frames(file_path)
        for rgb_frame in rgb_frames:
            h, w, _ = rgb_frame.shape
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            pose_res = pose_detector.detect(mp_image)
            hand_res = hand_detector.detect(mp_image)

            if pose_res.pose_landmarks or hand_res.hand_landmarks:
                if pose_res.pose_landmarks:
                    pose_feats, center_x = normalize_pose_arms(pose_res.pose_landmarks[0])
                else:
                    pose_feats = [0.0] * 24
                    center_x = 0.5

                left_hand_feats = [0.0] * 42
                right_hand_feats = [0.0] * 42
                has_hands = bool(hand_res.hand_landmarks)

                if has_hands:
                    sorted_hands = sorted(hand_res.hand_landmarks, key=lambda h_lms: h_lms[0].x)
                    if len(sorted_hands) >= 2:
                        left_hand_feats = normalize_single_hand(sorted_hands[0], w, h)
                        right_hand_feats = normalize_single_hand(sorted_hands[1], w, h)
                    elif len(sorted_hands) == 1:
                        single_feats = normalize_single_hand(sorted_hands[0], w, h)
                        if sorted_hands[0][0].x < center_x:
                            left_hand_feats = single_feats
                        else:
                            right_hand_feats = single_feats

                base_feats = pose_feats + left_hand_feats + right_hand_feats
                raw_class_samples.setdefault(label, []).append(base_feats)
                hand_detect_stats.setdefault(label, [0, 0])
                hand_detect_stats[label][0] += 1
                if has_hands:
                    hand_detect_stats[label][1] += 1
    except Exception as e:
        print(f"Error reading {file_name}: {e}")

pose_detector.close()
hand_detector.close()

# Build a strictly balanced dataset (TARGET_SAMPLES_PER_CLASS per signal)
balanced_data = []
for label, samples in sorted(raw_class_samples.items()):
    total_raw, with_hands = hand_detect_stats[label]
    # Include both original and horizontally mirrored base samples
    pool = list(samples) + [mirror_feature_vector(s) for s in samples]

    if len(pool) >= TARGET_SAMPLES_PER_CLASS:
        chosen_indices = rng.choice(len(pool), size=TARGET_SAMPLES_PER_CLASS, replace=False)
        final_samples = [pool[i] for i in chosen_indices]
    else:
        final_samples = list(pool)
        while len(final_samples) < TARGET_SAMPLES_PER_CLASS:
            base = pool[rng.integers(0, len(pool))]
            final_samples.append(augment_feature_vector(base))

    for feat_vec in final_samples:
        balanced_data.append([label] + feat_vec)

    print(f"Class '{label:22s}' | Raw frames: {total_raw:3d} (Hands detected: {with_hands:3d}) -> Balanced: {len(final_samples)}")

if balanced_data:
    columns = ["label"] + [f"feat_{i}" for i in range(108)]
    df = pd.DataFrame(balanced_data, columns=columns)
    output_csv = os.path.join(BASE_DIR, "referee_dataset.csv")
    df.to_csv(output_csv, index=False)
    print(f"\nSaved {len(balanced_data)} balanced samples across {len(raw_class_samples)} classes to '{output_csv}'.")
else:
    print("\nWARNING: 0 landmarks extracted from gesture_images.")