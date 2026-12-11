import os
import sys
import re
import argparse
import shutil
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageSequence
import pillow_heif
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

from extract_referee import (
    CARD_CALLS as EXTRACT_CARD_CALLS,
    StaticEnsembleClassifier,
    _downscale_rgb,
    extract_full_feature_vector,
)

# Register HEIC opener for Apple iPhone images
pillow_heif.register_heif_opener()

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = BASE_DIR / "dataset" / "gesture_images"
DEFAULT_DEST = BASE_DIR / "dataset" / "images_sorted"
POSE_MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_lite.task"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
MODEL_PATH = BASE_DIR / "models" / "referee_signal_model.pkl"

MEDIA_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".heic"}

# Official volleyball calls that use penalty cards
CARD_CALLS = {k: v["card"] for k, v in EXTRACT_CARD_CALLS.items()}

def load_models():
    """Load MediaPipe pose and hand detectors and the trained signal classifier."""
    if not POSE_MODEL_PATH.exists() or not HAND_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing MediaPipe task models in {BASE_DIR / 'models'}. "
            "Please ensure pose_landmarker_lite.task and hand_landmarker.task exist."
        )
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained referee model not found at {MODEL_PATH}. "
            "Please run train_referee.py first."
        )

    pose_detector = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
            min_pose_detection_confidence=0.3,
            running_mode=vision.RunningMode.IMAGE
        )
    )

    hand_detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            num_hands=2,
            min_hand_detection_confidence=0.3,
            running_mode=vision.RunningMode.IMAGE
        )
    )

    with open(MODEL_PATH, "rb") as f:
        classifier = pickle.load(f)

    return pose_detector, hand_detector, classifier

def load_image_frames(file_path):
    """Load RGB frames from image/gif."""
    ext = file_path.suffix.lower()
    frames = []

    if ext == ".gif":
        cap = cv2.VideoCapture(str(file_path))
        raw = []
        while cap.isOpened():
            ret, bgr = cap.read()
            if not ret:
                break
            raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()

        if not raw:
            try:
                with Image.open(file_path) as g_img:
                    for f in ImageSequence.Iterator(g_img):
                        raw.append(np.array(f.convert("RGB")))
            except Exception:
                pass

        if raw:
            if len(raw) <= 5:
                frames = raw
            else:
                idxs = np.linspace(0, len(raw) - 1, 5, dtype=int)
                frames = [raw[i] for i in idxs]
    else:
        try:
            with Image.open(file_path) as im:
                im = ImageOps.exif_transpose(im)
                frames.append(np.array(im.convert("RGB")))
        except Exception:
            bgr = cv2.imread(str(file_path))
            if bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    return frames

def detect_signal(frames, pose_detector, hand_detector, classifier):
    """Detect volleyball referee signal using 258+8 features and strictly gate cards to official card calls."""
    if not frames:
        return None, 0.0, "N/A (Non-Card Signal)"

    predictions = []

    for rgb_frame in frames:
        rgb_s = _downscale_rgb(rgb_frame, max_dim=640)
        bgr_frame = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_s)

        pose_res = pose_detector.detect(mp_image)
        hand_res = hand_detector.detect(mp_image)

        if not pose_res.pose_landmarks and not hand_res.hand_landmarks:
            continue

        pose_lms = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
        hand_lms = hand_res.hand_landmarks if hand_res.hand_landmarks else None

        feats_266, color_dets = extract_full_feature_vector(bgr_frame, pose_lms, hand_lms)
        probs = classifier.predict_proba(np.asarray([feats_266], dtype=np.float32))[0]
        max_idx = int(np.argmax(probs))
        pred_label = classifier.classes_[max_idx]
        conf = float(probs[max_idx]) * 100.0

        # Card Gating: ONLY report card colors if this is an official card call
        if pred_label in CARD_CALLS:
            detected_names = list(dict.fromkeys(d["color"] for d in color_dets))
            card_colors = ", ".join(detected_names) if detected_names else CARD_CALLS[pred_label]
        else:
            card_colors = "N/A (Non-Card Signal)"

        predictions.append((pred_label, conf, card_colors))

    if not predictions:
        return None, 0.0, "N/A (Non-Card Signal)"

    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[0]

def parse_args():
    parser = argparse.ArgumentParser(
        description="Accurately detect volleyball referee signals and sort images into category folders."
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        default=None,
        help="Source directory containing images to sort"
    )
    parser.add_argument(
        "--dest", "-d",
        type=str,
        default=None,
        help="Destination directory for sorted category folders"
    )
    parser.add_argument(
        "--move", "-m",
        action="store_true",
        help="Move images instead of copying them (default: copy)"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=30.0,
        help="Confidence threshold percentage for classification (default: 30.0)"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    # Determine source directory
    if args.source:
        source_dir = Path(args.source.strip('"'))
    else:
        prompt_val = input(f"Enter source image folder path [default: {DEFAULT_SOURCE}]: ").strip('"').strip()
        source_dir = Path(prompt_val) if prompt_val else DEFAULT_SOURCE

    if not source_dir.is_dir():
        print(f"Error: Source directory '{source_dir}' does not exist.")
        sys.exit(1)

    # Determine destination directory
    if args.dest:
        dest_dir = Path(args.dest.strip('"'))
    else:
        prompt_val = input(f"Enter destination folder path [default: {DEFAULT_DEST}]: ").strip('"').strip()
        dest_dir = Path(prompt_val) if prompt_val else DEFAULT_DEST

    dest_dir.mkdir(parents=True, exist_ok=True)
    is_move = args.move

    print("\n" + "=" * 65)
    print(" Volleyball Referee Signal Detection & Image Sorting")
    print("=" * 65)
    print(f"Source folder     : {source_dir}")
    print(f"Destination folder: {dest_dir}")
    print(f"Action            : {'MOVE' if is_move else 'COPY'}")
    print(f"Confidence cutoff : {args.threshold}%\n")

    print("Loading models and MediaPipe detectors...")
    pose_detector, hand_detector, classifier = load_models()
    print("Models loaded successfully!\n")

    image_files = [
        f for f in source_dir.iterdir()
        if f.is_file() and f.suffix.lower() in MEDIA_EXTS
    ]

    if not image_files:
        print(f"No supported image files found in '{source_dir}'.")
        sys.exit(0)

    print(f"Found {len(image_files)} image files to process.\n")

    sorted_records = []
    category_counts = {}

    for i, file_path in enumerate(sorted(image_files), 1):
        try:
            frames = load_image_frames(file_path)
            pred_signal, confidence, detected_card = detect_signal(frames, pose_detector, hand_detector, classifier)

            card_tag = f" | Card: {detected_card}" if detected_card != "N/A (Non-Card Signal)" else ""
            if pred_signal is not None and confidence >= args.threshold:
                category = pred_signal
                status = f"Detected: {category} ({confidence:.1f}%){card_tag}"
            else:
                category = "Uncertain_or_Undetected"
                conf_str = f"{confidence:.1f}%" if confidence > 0 else "N/A"
                status = f"Uncertain ({conf_str}){card_tag}"

            cat_folder = dest_dir / category
            cat_folder.mkdir(parents=True, exist_ok=True)
            target_path = cat_folder / file_path.name

            if is_move:
                shutil.move(str(file_path), str(target_path))
                action_str = "Moved"
            else:
                shutil.copy2(str(file_path), str(target_path))
                action_str = "Copied"

            category_counts[category] = category_counts.get(category, 0) + 1
            sorted_records.append({
                "filename": file_path.name,
                "detected_signal": pred_signal or "Undetected",
                "detected_card_color": detected_card,
                "confidence_pct": round(confidence, 1),
                "category_folder": category,
                "destination_path": str(target_path)
            })

            print(f"[{i:3d}/{len(image_files):3d}] {file_path.name:<28} -> {status:<32} [{action_str} -> {category}/]")

        except Exception as e:
            print(f"[{i:3d}/{len(image_files):3d}] Error processing {file_path.name}: {e}")

    pose_detector.close()
    hand_detector.close()

    # Save manifest summary
    manifest_path = dest_dir / "sorting_manifest.csv"
    if sorted_records:
        df_manifest = pd.DataFrame(sorted_records)
        df_manifest.to_csv(manifest_path, index=False)

    print("\n" + "=" * 65)
    print(" Sorting Completed Summary")
    print("=" * 65)
    for cat, count in sorted(category_counts.items()):
        print(f"  {cat:<32} : {count:3d} images")
    print("-" * 65)
    print(f"Total processed: {len(sorted_records)} images")
    print(f"Manifest saved : {manifest_path}\n")

if __name__ == "__main__":
    main()
