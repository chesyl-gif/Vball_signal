import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pickle
import itertools
from collections import deque, Counter
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSE_MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
CLF_PATH = os.path.join(BASE_DIR, "models", "referee_signal_model.pkl")

if not os.path.exists(CLF_PATH):
    raise FileNotFoundError(f"referee_signal_model.pkl not found at {CLF_PATH}. Run train_referee.py first.")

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
        min_hand_detection_confidence=0.2,
        running_mode=vision.RunningMode.IMAGE
    )
)

with open(CLF_PATH, "rb") as f:
    model = pickle.load(f)

ARM_JOINTS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

ARM_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22)
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

def open_webcam(preferred_indices=(1, 0)):
    for idx in preferred_indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                print(f"Connected to webcam index {idx}.")
                return cap, idx
        cap.release()
    raise RuntimeError("Could not open any webcam. Check your USB connection and camera permissions.")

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

prediction_history = deque(maxlen=7)
CONFIDENCE_THRESHOLD = 25.0
mirror_mode = True

cap, current_cam_idx = open_webcam(preferred_indices=(1, 0))
print("Controls: [q] Quit | [c] Switch Camera | [m] Toggle Mirror Flip")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if mirror_mode:
        frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    pose_res = pose_detector.detect(mp_image)
    hand_res = hand_detector.detect(mp_image)
    h, w, _ = frame.shape

    if pose_res.pose_landmarks or hand_res.hand_landmarks:
        if pose_res.pose_landmarks:
            pose_lms = pose_res.pose_landmarks[0]
            pose_feats, center_x = normalize_pose_arms(pose_lms)

            for p1, p2 in ARM_CONNECTIONS:
                pt1 = (int(pose_lms[p1].x * w), int(pose_lms[p1].y * h))
                pt2 = (int(pose_lms[p2].x * w), int(pose_lms[p2].y * h))
                cv2.line(frame, pt1, pt2, (255, 255, 0), 3)

            for idx in ARM_JOINTS:
                cx, cy = int(pose_lms[idx].x * w), int(pose_lms[idx].y * h)
                cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1)
        else:
            pose_feats = [0.0] * 24
            center_x = 0.5

        left_hand_feats = [0.0] * 42
        right_hand_feats = [0.0] * 42

        if hand_res.hand_landmarks:
            for hand_lms in hand_res.hand_landmarks:
                for p1, p2 in HAND_CONNECTIONS:
                    pt1 = (int(hand_lms[p1].x * w), int(hand_lms[p1].y * h))
                    pt2 = (int(hand_lms[p2].x * w), int(hand_lms[p2].y * h))
                    cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

                for lm in hand_lms:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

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

        features = np.array(pose_feats + left_hand_feats + right_hand_feats).reshape(1, -1)
        probs = model.predict_proba(features)[0]
        top_indices = np.argsort(probs)[::-1]

        top1_idx = top_indices[0]
        top1_conf = probs[top1_idx] * 100
        top1_label = model.classes_[top1_idx]

        top2_label = model.classes_[top_indices[1]] if len(top_indices) > 1 else ""
        top2_conf = probs[top_indices[1]] * 100 if len(top_indices) > 1 else 0.0

        if top1_conf >= CONFIDENCE_THRESHOLD:
            prediction_history.append(top1_label)
            stable_pred = Counter(prediction_history).most_common(1)[0][0]
            label_text = f"Signal: {stable_pred} ({top1_conf:.1f}%) | 2nd: {top2_label} ({top2_conf:.1f}%)"
            banner_color = (0, 255, 0)
        else:
            prediction_history.clear()
            label_text = f"Detecting... Top: {top1_label} ({top1_conf:.1f}%)"
            banner_color = (0, 165, 255)

        cv2.rectangle(frame, (10, 10), (920, 65), (0, 0, 0), -1)
        cv2.putText(frame, label_text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, banner_color, 2)
    else:
        prediction_history.clear()

    status_text = f"Cam: {current_cam_idx} | Mirror: {'ON' if mirror_mode else 'OFF'} | [c] Switch Cam  [m] Mirror  [q] Quit"
    cv2.putText(frame, status_text, (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    cv2.imshow("Volleyball Referee Signal Recognition", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("m"):
        mirror_mode = not mirror_mode
        prediction_history.clear()
    elif key == ord("c"):
        next_idx = 0 if current_cam_idx == 1 else 1
        cap.release()
        cap, current_cam_idx = open_webcam(preferred_indices=(next_idx, current_cam_idx))
        prediction_history.clear()

cap.release()
cv2.destroyAllWindows()
pose_detector.close()
hand_detector.close()