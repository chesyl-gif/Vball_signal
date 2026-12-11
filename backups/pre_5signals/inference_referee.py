import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import json
import time
import argparse
import pickle
import threading
import warnings
from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from esp32_bridge import ESP32LcdBridge
from extract_referee import (
    ARM_JOINTS,
    CARD_CALLS,
    COLOR_RANGES,
    SEQ_LEN,
    StaticEnsembleClassifier,
    apply_landmark_focus,
    detect_cards,
    extract_258_normalized_landmarks,
    extract_card_spatial_features,
    extract_full_feature_vector,
    extract_temporal_pose_step,
)

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
POSE_MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_lite.task"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
CLF_PATH = BASE_DIR / "models" / "referee_signal_model.pkl"
MOTION_LSTM_PATH = BASE_DIR / "models" / "referee_motion_lstm.keras"
MOTION_CLS_PATH = BASE_DIR / "models" / "referee_motion_classes.json"

if not CLF_PATH.exists():
    raise FileNotFoundError(f"referee_signal_model.pkl not found at {CLF_PATH}. Run train_referee.py first.")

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


class AutoLightingController:
    """
    Fast real-time adaptive lighting detector and compensator for webcam frames.
    Detects TOO DARK, TOO BRIGHT (overexposed), and NORMAL conditions:
      - TOO DARK: soft-knee linear exposure gain LUT (preserves RGB ratios so
        Red/Yellow card hue & saturation remain intact).
      - TOO BRIGHT: HSV V-channel gamma attenuation LUT + S-channel saturation
        recovery LUT (pulls blown highlights down while restoring washed-out colors).
      - MediaPipe 384p input also gets mild LAB CLAHE contrast under extremes.
    """

    def __init__(
        self,
        enabled: bool = True,
        dark_threshold: float = 85.0,
        bright_threshold: float = 165.0,
        target_luma: float = 128.0,
    ):
        self.enabled = enabled
        self.dark_threshold = dark_threshold
        self.bright_threshold = bright_threshold
        self.target_luma = target_luma

        self.gain_ema = 1.0
        self.gamma_ema = 1.0
        self._cached_dark_key = None
        self._dark_lut = np.arange(256, dtype=np.uint8)
        self._cached_bright_key = None
        self._v_lut = np.arange(256, dtype=np.uint8)
        self._s_lut = np.arange(256, dtype=np.uint8)
        self._clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))

    def reset(self):
        self.gain_ema = 1.0
        self.gamma_ema = 1.0

    def _get_dark_lut(self, gain: float) -> np.ndarray:
        gq = int(round(gain * 100))
        if gq != self._cached_dark_key:
            x = np.arange(256, dtype=np.float32) * float(gain)
            # Linear up to 210 to keep card RGB chromaticity intact, soft knee 210..255
            knee = 210.0
            over = np.maximum(0.0, x - knee)
            x = np.where(x <= knee, x, knee + (255.0 - knee) * (over / (over + (255.0 - knee))))
            self._dark_lut = np.clip(x, 0, 255).astype(np.uint8)
            self._cached_dark_key = gq
        return self._dark_lut

    def _get_bright_luts(self, gamma_v: float, sat_boost: float) -> tuple[np.ndarray, np.ndarray]:
        key = (int(round(gamma_v * 100)), int(round(sat_boost * 100)))
        if key != self._cached_bright_key:
            x = np.arange(256, dtype=np.float32) / 255.0
            self._v_lut = np.clip((x ** float(gamma_v)) * 255.0, 0, 255).astype(np.uint8)
            s = np.arange(256, dtype=np.float32) * float(sat_boost)
            self._s_lut = np.clip(s, 0, 255).astype(np.uint8)
            self._cached_bright_key = key
        return self._v_lut, self._s_lut

    def adjust(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        """Measure frame brightness and apply smooth exposure/contrast correction if too dark or too bright."""
        thumb = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        raw_luma = float(np.mean(gray))

        if raw_luma < self.dark_threshold:
            condition = "TOO DARK"
            target_gain = float(np.clip(self.target_luma / max(15.0, raw_luma), 1.10, 4.00))
            target_gamma = 1.0
        elif raw_luma > self.bright_threshold:
            condition = "TOO BRIGHT"
            target_gain = 1.0
            target_gamma = float(np.clip(
                np.log(self.target_luma / 255.0) / np.log(min(248.0, max(130.0, raw_luma)) / 255.0),
                1.15,
                3.80,
            ))
        else:
            condition = "NORMAL"
            target_gain = 1.0
            target_gamma = 1.0

        self.gain_ema = 0.35 * target_gain + 0.65 * self.gain_ema
        self.gamma_ema = 0.35 * target_gamma + 0.65 * self.gamma_ema

        if not self.enabled or condition == "NORMAL" and abs(self.gain_ema - 1.0) < 0.05 and abs(self.gamma_ema - 1.0) < 0.05:
            return frame_bgr, {
                "condition": condition,
                "raw_luma": raw_luma,
                "adjusted_luma": raw_luma,
                "gamma": 1.0,
                "gain": 1.0,
                "active": False,
            }

        if self.gain_ema >= self.gamma_ema and self.gain_ema > 1.05:
            adjusted = cv2.LUT(frame_bgr, self._get_dark_lut(self.gain_ema))
            applied_val = self.gain_ema
        elif self.gamma_ema > 1.05:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            sat_boost = float(np.clip(1.0 + (self.gamma_ema - 1.0) * 0.45, 1.0, 1.75))
            v_lut, s_lut = self._get_bright_luts(self.gamma_ema, sat_boost)
            adjusted = cv2.cvtColor(
                cv2.merge((h_ch, cv2.LUT(s_ch, s_lut), cv2.LUT(v_ch, v_lut))),
                cv2.COLOR_HSV2BGR,
            )
            applied_val = self.gamma_ema
        else:
            return frame_bgr, {
                "condition": condition,
                "raw_luma": raw_luma,
                "adjusted_luma": raw_luma,
                "gamma": 1.0,
                "gain": 1.0,
                "active": False,
            }

        adj_thumb = cv2.resize(adjusted, (96, 54), interpolation=cv2.INTER_AREA)
        adj_luma = float(np.mean(cv2.cvtColor(adj_thumb, cv2.COLOR_BGR2GRAY)))

        return adjusted, {
            "condition": condition,
            "raw_luma": raw_luma,
            "adjusted_luma": adj_luma,
            "gamma": self.gamma_ema,
            "gain": self.gain_ema,
            "active": True,
        }

    def enhance_contrast_small(self, small_bgr: np.ndarray, condition: str) -> np.ndarray:
        """Apply fast mild LAB CLAHE on the 384p inference frame under extreme dark/bright lighting."""
        if not self.enabled or condition == "NORMAL":
            return small_bgr
        lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        l_blend = cv2.addWeighted(l_ch, 0.50, l_eq, 0.50, 0)
        return cv2.cvtColor(cv2.merge((l_blend, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


DYNAMIC_SIGNALS = {"Attack_Hit_Fault", "Challenge_Request"}


class SignalEvaluator:
    """
    Adaptive Gesture Confirmation & Auto-Transition Engine:
    - Static & Card gestures: locks rapidly via sliding consensus (4 of last 5 frames >= 55% -> ~0.25-0.35s).
    - Dynamic gestures (Attack_Hit_Fault, Challenge_Request): retains a >= 0.65s temporal window (5 of last 7).
    - Borderline cases fall back to full processing_duration (default 2.0s) majority vote.
    - Auto-unlocks cleanly on neutral rest OR direct transition to a new referee signal.
    """
    def __init__(self, processing_duration=2.0, min_confidence=35.0):
        self.duration = processing_duration
        self.min_confidence = min_confidence

        # States: 'IDLE', 'ANALYZING', 'LOCKED'
        self.state = "IDLE"
        self.start_time = None
        self.samples = []       # [(time, signal, confidence)]
        self.card_samples = []  # [(time, card_color)]

        self.locked_decision = None
        self.locked_confidence = 0.0
        self.locked_card = None
        self.locked_time = None
        self.lock_hold_duration = 0.60  # Minimum display hold before allowing transition unlock
        self._none_streak = 0
        self._switch_samples = []  # [(time, signal, confidence, dets)]

    def reset(self):
        self.state = "IDLE"
        self.start_time = None
        self.samples = []
        self.card_samples = []
        self.locked_decision = None
        self.locked_confidence = 0.0
        self.locked_card = None
        self.locked_time = None
        self._none_streak = 0
        self._switch_samples = []

    def _finalize_lock(self, winning_signal, avg_conf, now):
        self.locked_decision = winning_signal
        self.locked_confidence = avg_conf

        if winning_signal in CARD_CALLS:
            if winning_signal in ("Expulsion", "Disqualification"):
                seen_colors = {c for _, c in self.card_samples}
                if ("RED CARD" in seen_colors and "YELLOW CARD" in seen_colors) or not seen_colors:
                    self.locked_card = CARD_CALLS[winning_signal]["card"]
                else:
                    top_card, _ = Counter([c for _, c in self.card_samples]).most_common(1)[0]
                    self.locked_card = top_card
            elif self.card_samples:
                card_counts = Counter([c for _, c in self.card_samples])
                top_card, _ = card_counts.most_common(1)[0]
                self.locked_card = top_card
            else:
                self.locked_card = CARD_CALLS[winning_signal]["card"]
        else:
            self.locked_card = None

        self.state = "LOCKED"
        self.locked_time = now
        self._none_streak = 0
        self._switch_samples = []

    def update(self, raw_pred, confidence, card_detections, is_moving=False):
        now = time.perf_counter()

        # State 1: LOCKED (Hold briefly, then auto-unlock on rest OR direct gesture change)
        if self.state == "LOCKED":
            if (now - self.locked_time) >= self.lock_hold_duration:
                if raw_pred is None or confidence < self.min_confidence:
                    self._none_streak += 1
                    self._switch_samples.clear()
                    if self._none_streak >= 2:
                        self.reset()
                elif raw_pred != self.locked_decision and confidence >= 45.0:
                    self._none_streak = 0
                    self._switch_samples.append((now, raw_pred, confidence, list(card_detections or [])))
                    self._switch_samples = self._switch_samples[-4:]
                    new_sigs = [s for _, s, _, _ in self._switch_samples]
                    top_new, top_cnt = Counter(new_sigs).most_common(1)[0]
                    if top_cnt >= 3:
                        # Immediately transition into ANALYZING seeded with the new signal frames
                        seed = [(t, s, c) for t, s, c, _ in self._switch_samples if s == top_new]
                        seed_cards = [
                            (t, det["color"])
                            for t, s, _, dets in self._switch_samples
                            if s == top_new
                            for det in dets
                        ]
                        self.state = "ANALYZING"
                        self.start_time = seed[0][0]
                        self.samples = seed
                        self.card_samples = seed_cards
                        self.locked_decision = None
                        self.locked_confidence = 0.0
                        self.locked_card = None
                        self.locked_time = None
                        self._switch_samples = []
                else:
                    self._none_streak = 0
                    self._switch_samples.clear()
            return self.get_status()

        # State 2: IDLE (Waiting for referee to start a gesture)
        if self.state == "IDLE":
            if raw_pred is not None and confidence >= self.min_confidence:
                self.state = "ANALYZING"
                self.start_time = now
                self.samples = [(now, raw_pred, confidence)]
                self.card_samples = [
                    (now, det["color"]) for det in (card_detections or [])
                ]
            return self.get_status()

        # State 3: ANALYZING (Adaptive Rapid Consensus + Temporal Window Fallback)
        if self.state == "ANALYZING":
            elapsed = now - self.start_time

            if raw_pred is not None and confidence >= self.min_confidence:
                self.samples.append((now, raw_pred, confidence))
                if card_detections:
                    for det in card_detections:
                        self.card_samples.append((now, det["color"]))

            # If user drops arms completely for > 0.35s during evaluation, reset
            if raw_pred is None:
                if self.samples and (now - self.samples[-1][0]) > 0.35:
                    self.reset()
                    return self.get_status()

            if self.samples:
                # 1) Fast sliding consensus for static & card gestures (deferred while arms are actively swinging)
                recent_static = self.samples[-5:]
                if (not is_moving or elapsed >= 0.70) and len(recent_static) >= 4:
                    rs_sigs = [s for _, s, _ in recent_static]
                    lead, lead_cnt = Counter(rs_sigs).most_common(1)[0]
                    if lead not in DYNAMIC_SIGNALS and lead_cnt >= 4:
                        lead_confs = [c for _, s, c in recent_static if s == lead]
                        avg_c = sum(lead_confs) / len(lead_confs)
                        if avg_c >= 55.0:
                            self._finalize_lock(lead, avg_c, now)
                            return self.get_status()

                # 2) Dynamic gesture trajectory consensus (retains motion context >= 0.65s)
                if elapsed >= 0.65 and len(self.samples) >= 7:
                    recent_dyn = self.samples[-7:]
                    rd_sigs = [s for _, s, _ in recent_dyn]
                    lead_d, lead_d_cnt = Counter(rd_sigs).most_common(1)[0]
                    if lead_d in DYNAMIC_SIGNALS and lead_d_cnt >= 5:
                        d_confs = [c for _, s, c in recent_dyn if s == lead_d]
                        avg_dc = sum(d_confs) / len(d_confs)
                        if avg_dc >= 50.0:
                            self._finalize_lock(lead_d, avg_dc, now)
                            return self.get_status()

            # 3) Max duration fallback window completed
            if elapsed >= self.duration:
                if self.samples:
                    signals = [s for _, s, c in self.samples]
                    winning_signal, _ = Counter(signals).most_common(1)[0]
                    win_confs = [c for _, s, c in self.samples if s == winning_signal]
                    avg_conf = sum(win_confs) / len(win_confs)
                    self._finalize_lock(winning_signal, avg_conf, now)
                else:
                    self.reset()

            return self.get_status()

    def get_status(self):
        now = time.perf_counter()

        if self.state == "IDLE":
            return {
                "state": "IDLE",
                "progress": 0.0,
                "elapsed": 0.0,
                "duration": self.duration,
                "candidate": None,
                "candidate_conf": 0.0,
                "decision": None,
                "confidence": 0.0,
                "card": None
            }

        elif self.state == "ANALYZING":
            elapsed = min(self.duration, now - self.start_time)
            progress = min(1.0, elapsed / self.duration)
            candidate = None
            cand_conf = 0.0

            if self.samples:
                signals = [s for _, s, c in self.samples]
                candidate, count = Counter(signals).most_common(1)[0]
                matching_confs = [c for _, s, c in self.samples if s == candidate]
                cand_conf = sum(matching_confs) / len(matching_confs)

            return {
                "state": "ANALYZING",
                "progress": progress,
                "elapsed": elapsed,
                "duration": self.duration,
                "candidate": candidate,
                "candidate_conf": cand_conf,
                "decision": None,
                "confidence": 0.0,
                "card": None
            }

        elif self.state == "LOCKED":
            return {
                "state": "LOCKED",
                "progress": 1.0,
                "elapsed": self.duration,
                "duration": self.duration,
                "candidate": self.locked_decision,
                "candidate_conf": self.locked_confidence,
                "decision": self.locked_decision,
                "confidence": self.locked_confidence,
                "card": self.locked_card
            }


class ThreadedCamera:
    """Non-blocking webcam capture thread to guarantee full 30-60 FPS camera throughput."""
    def __init__(self, preferred_indices=(1, 0), width=1280, height=720, target_fps=60):
        self.cap = None
        self.cam_idx = None
        self.preferred_indices = preferred_indices
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.frame = None
        self.ret = False
        self.stopped = False
        self.lock = threading.Lock()

        self._open_stream()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _open_stream(self):
        for idx in self.preferred_indices:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                ret, frame = cap.read()
                if ret and frame is not None:
                    self.cap = cap
                    self.cam_idx = idx
                    self.frame = frame
                    self.ret = True
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_fps = cap.get(cv2.CAP_PROP_FPS)
                    print(f"Connected to webcam {idx} ({actual_w}x{actual_h} @ {actual_fps:.0f} FPS requested).")
                    return
            cap.release()
        raise RuntimeError("Could not open any webcam. Check connection and permissions.")

    def _capture_loop(self):
        while not self.stopped:
            if self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.lock:
                        self.frame = frame
                        self.ret = True
                else:
                    time.sleep(0.005)
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def switch_camera(self):
        next_idx = 0 if self.cam_idx == 1 else 1
        with self.lock:
            if self.cap:
                self.cap.release()
            self.preferred_indices = (next_idx, self.cam_idx)
            self._open_stream()

    def release(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=0.5)
        if self.cap:
            self.cap.release()


class OverclockedAsyncInferenceWorker:
    """Overclocked Parallel MediaPipe Worker with 258+8 Feature Ensemble, Temporal Motion LSTM, and 2s Evaluator."""
    def __init__(self, classifier, pose_model_path, hand_model_path, processing_duration=2.0, auto_light=True):
        self.classifier = classifier
        if hasattr(self.classifier, "n_jobs"):
            self.classifier.n_jobs = 1
        self.evaluator = SignalEvaluator(processing_duration=processing_duration, min_confidence=35.0)
        self.auto_light = AutoLightingController(enabled=auto_light)

        # Load optional Temporal Motion LSTM for dynamic gestures (Attack_Hit_Fault / Challenge_Request)
        self.motion_model = None
        self.motion_classes = []
        self._fast_motion_fn = None
        if MOTION_LSTM_PATH.exists() and MOTION_CLS_PATH.exists():
            try:
                import tensorflow as tf
                self.motion_model = tf.keras.models.load_model(str(MOTION_LSTM_PATH))
                with open(MOTION_CLS_PATH, "r") as f:
                    self.motion_classes = json.load(f)

                @tf.function(reduce_retracing=True)
                def _run_motion(seq_tensor):
                    return self.motion_model(seq_tensor, training=False)

                # Warm up graph once so live frames run in ~1.7 ms instead of 78 ms
                _ = _run_motion(tf.zeros((1, SEQ_LEN, 28), dtype=tf.float32))
                self._fast_motion_fn = _run_motion
            except Exception as exc:
                print(f"Note: Temporal motion LSTM not loaded ({exc}); running static+card branch.")

        self.temporal_buffer = deque(maxlen=48)  # ~0.8-1.6s rolling pose steps
        self.last_motion_probs = {}
        self._motion_frame_tick = 0
        self.ema_probs = None
        self._recent_cards = {}  # {"YELLOW CARD": (timestamp, det), "RED CARD": (timestamp, det)}
        self._card_hold_sec = 0.30

        self.pose_detector = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(pose_model_path)),
                running_mode=vision.RunningMode.VIDEO
            )
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(hand_model_path)),
                num_hands=2,
                running_mode=vision.RunningMode.VIDEO
            )
        )

        self.parallel_executor = ThreadPoolExecutor(max_workers=2)

        self.input_frame = None
        self.input_light_info = None
        self.has_new_frame = False
        self.stopped = False
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

        # Output states
        self.pose_landmarks = None
        self.hand_landmarks = None
        self.color_detections = []
        self.light_info = {"condition": "NORMAL", "raw_luma": 128.0, "adjusted_luma": 128.0, "gamma": 1.0, "active": False}
        self.eval_status = self.evaluator.get_status()
        self.inf_fps = 0.0
        self.last_ts_ms = 0

        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def submit_frame(self, frame_bgr, light_info=None):
        with self.condition:
            self.input_frame = frame_bgr
            self.input_light_info = light_info
            self.has_new_frame = True
            self.condition.notify()

    def reset_evaluation(self):
        with self.lock:
            self.evaluator.reset()
            self.eval_status = self.evaluator.get_status()
            self.temporal_buffer.clear()
            self.last_motion_probs = {}
            self.ema_probs = None
            self._recent_cards.clear()

    @staticmethod
    def _is_neutral_rest(pose_lms, color_dets, aspect=1.0):
        """Return True when both wrists rest low by the hips with no cards visible."""
        if pose_lms is None or color_dets:
            return False
        ls = np.array([pose_lms[11].x * aspect, pose_lms[11].y], dtype=np.float32)
        rs = np.array([pose_lms[12].x * aspect, pose_lms[12].y], dtype=np.float32)
        sw = max(0.05, float(np.linalg.norm(ls - rs)))
        mid_y = 0.5 * (pose_lms[11].y + pose_lms[12].y)
        min_wy = min((pose_lms[15].y - mid_y) / sw, (pose_lms[16].y - mid_y) / sw)
        return min_wy > 1.50

    def _compute_motion_features(self, now, pose_lms, aspect=1.0):
        """Update rolling trajectory buffer and evaluate dynamic vs static hold via LSTM."""
        if pose_lms is None:
            return 0.0, {}, False

        step = extract_temporal_pose_step(pose_lms, aspect=aspect)
        self.temporal_buffer.append((now, step))

        # Keep last ~1.4s of trajectory frames
        recent = [s for t, s in self.temporal_buffer if (now - t) <= 1.4]
        inst_speed = 0.0
        if len(recent) >= 2:
            d = recent[-1][8:12] - recent[-2][8:12]
            inst_speed = max(float(np.linalg.norm(d[0:2])), float(np.linalg.norm(d[2:4])))

        if len(recent) < 6:
            return 0.0, self.last_motion_probs, (inst_speed >= 0.08)

        arr = np.asarray(recent, dtype=np.float32)
        wrist_deltas = np.diff(arr[:, 8:12], axis=0)
        l_travel = float(np.sum(np.linalg.norm(wrist_deltas[:, 0:2], axis=1)))
        r_travel = float(np.sum(np.linalg.norm(wrist_deltas[:, 2:4], axis=1)))
        wrist_travel = max(l_travel, r_travel)

        if self._fast_motion_fn is not None and self.motion_classes and (self._motion_frame_tick % 2 == 0):
            idxs = np.linspace(0, len(arr) - 1, SEQ_LEN, dtype=int)
            seq = arr[idxs].copy()
            deltas = np.zeros((SEQ_LEN, 4), dtype=np.float32)
            deltas[1:, :2] = seq[1:, 8:10] - seq[:-1, 8:10]
            deltas[1:, 2:4] = seq[1:, 10:12] - seq[:-1, 10:12]
            seq[:, 24:28] = deltas

            raw_p = self._fast_motion_fn(seq[np.newaxis, :, :]).numpy()[0]
            self.last_motion_probs = {cls_n: float(raw_p[i]) for i, cls_n in enumerate(self.motion_classes)}

        static_p = self.last_motion_probs.get("Static_Hold", 1.0)
        is_moving = (inst_speed >= 0.08) or (wrist_travel >= 0.45 and static_p < 0.70)
        return wrist_travel, self.last_motion_probs, is_moving

    def get_results(self):
        with self.lock:
            return {
                "pose_landmarks": self.pose_landmarks,
                "hand_landmarks": self.hand_landmarks,
                "color_detections": list(self.color_detections),
                "light_info": dict(self.light_info),
                "eval_status": dict(self.eval_status),
                "inf_fps": self.inf_fps
            }

    def _worker_loop(self):
        t_start = time.perf_counter()
        fps_timer = time.perf_counter()
        inf_count = 0

        while not self.stopped:
            with self.condition:
                while not self.has_new_frame and not self.stopped:
                    self.condition.wait(timeout=0.05)
                if self.stopped:
                    break
                frame = self.input_frame
                light_info = self.input_light_info
                self.has_new_frame = False

            if frame is None:
                continue

            if light_info is None:
                frame, light_info = self.auto_light.adjust(frame)

            h, w = frame.shape[:2]

            target_w = 384
            scale = target_w / float(w)
            target_h = int(h * scale)
            small_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            if light_info.get("active"):
                small_frame = self.auto_light.enhance_contrast_small(small_frame, light_info.get("condition", "NORMAL"))
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)

            ts_ms = int((time.perf_counter() - t_start) * 1000)
            if ts_ms <= self.last_ts_ms:
                ts_ms = self.last_ts_ms + 1
            self.last_ts_ms = ts_ms

            # OVERCLOCK: Parallel Pose + Hand detection
            future_pose = self.parallel_executor.submit(self.pose_detector.detect_for_video, mp_image, ts_ms)
            future_hand = self.parallel_executor.submit(self.hand_detector.detect_for_video, mp_image, ts_ms)

            pose_res = future_pose.result()
            hand_res = future_hand.result()

            pose_lms = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
            hand_lms = hand_res.hand_landmarks if hand_res.hand_landmarks else None

            pred_label = None
            conf = 0.0
            color_dets = []
            is_moving = False
            now_perf = time.perf_counter()

            if pose_lms is not None or hand_lms is not None:
                feats_full, raw_color_dets = extract_full_feature_vector(frame, pose_lms, hand_lms)

                # Update short temporal persistence for Yellow and Red independently so brief blur doesn't drop dual cards
                seen_now_colors = set()
                for det in raw_color_dets:
                    cname = det["color"]
                    seen_now_colors.add(cname)
                    prev = self._recent_cards.get(cname)
                    if prev is None or prev[0] < now_perf or det["confidence"] >= prev[1]["confidence"]:
                        self._recent_cards[cname] = (now_perf, det)

                color_dets = list(raw_color_dets)
                persisted_added = False
                for cname, (seen_t, cached_det) in list(self._recent_cards.items()):
                    if (now_perf - seen_t) > self._card_hold_sec:
                        del self._recent_cards[cname]
                    elif cname not in seen_now_colors:
                        color_dets.append(cached_det)
                        persisted_added = True

                if persisted_added:
                    aspect_f = w / float(h)
                    lm_258, side_map = extract_258_normalized_landmarks(pose_lms, hand_lms, aspect=aspect_f)
                    card_11 = extract_card_spatial_features(
                        frame, pose_lms, hand_lms, color_dets=color_dets, side_map=side_map, aspect=aspect_f
                    )
                    feats_full = lm_258 + card_11

                features = apply_landmark_focus(np.asarray([feats_full], dtype=np.float32))
                self._motion_frame_tick += 1
                # Sub-millisecond (~0.7ms) deterministic MLP+LR inference every frame (no 30ms RF stall or jitter)
                if hasattr(self.classifier, "predict_fast_proba"):
                    raw_probs = self.classifier.predict_fast_proba(features)[0].copy()
                else:
                    raw_probs = self.classifier.predict_proba(features)[0].copy()

                # Fuse Temporal Motion LSTM + Wrist Travel with Static+Card Classifier
                wrist_travel, motion_probs, is_moving = self._compute_motion_features(now_perf, pose_lms, aspect=w / float(h))
                classes = self.classifier.classes_

                if motion_probs:
                    static_p = motion_probs.get("Static_Hold", 0.0)
                    for idx, cls_name in enumerate(classes):
                        if cls_name in ("Attack_Hit_Fault", "Challenge_Request"):
                            dyn_p = motion_probs.get(cls_name, 0.0)
                            if static_p >= 0.85 and wrist_travel < 0.45:
                                raw_probs[idx] *= 0.20
                            elif static_p >= 0.70 or wrist_travel < 0.65:
                                raw_probs[idx] *= 0.45
                            elif dyn_p >= 0.55 and wrist_travel >= 0.85:
                                raw_probs[idx] += 0.35 * dyn_p

                if self._is_neutral_rest(pose_lms, color_dets, aspect=w / float(h)):
                    self.ema_probs = None
                    self._recent_cards.clear()
                    pred_label = None
                    conf = 0.0
                else:
                    # Responsive temporal EMA smoothing: fast transitions without single-frame flicker
                    if self.ema_probs is None or len(self.ema_probs) != len(raw_probs):
                        self.ema_probs = raw_probs
                    else:
                        self.ema_probs = 0.65 * raw_probs + 0.35 * self.ema_probs

                    probs = self.ema_probs / max(1e-6, float(np.sum(self.ema_probs)))

                    # Shape-validated Yellow/Red card consistency & wrist-vs-overhead spatial guard
                    has_yellow = any("YELLOW" in d["color"] for d in color_dets)
                    has_red = any("RED" in d["color"] for d in color_dets)
                    same_hand = len(feats_full) >= 263 and feats_full[262] > 0.5
                    opposite_hands = len(feats_full) >= 264 and feats_full[263] > 0.5
                    card_at_opp_wrist = float(feats_full[266]) if len(feats_full) >= 267 else 0.0
                    card_above_shoulder = float(feats_full[267]) if len(feats_full) >= 268 else 0.0

                    if has_yellow or has_red:
                        adj = probs.copy()
                        for idx, cls_name in enumerate(classes):
                            if cls_name not in CARD_CALLS:
                                adj[idx] *= 0.25
                                continue

                            if has_yellow and has_red:
                                if same_hand:
                                    if cls_name == "Expulsion":
                                        adj[idx] *= 3.2
                                    elif cls_name == "Disqualification":
                                        adj[idx] *= 0.60
                                    else:
                                        adj[idx] *= 0.20
                                elif opposite_hands:
                                    if cls_name == "Disqualification":
                                        adj[idx] *= 3.2
                                    elif cls_name == "Expulsion":
                                        adj[idx] *= 0.60
                                    else:
                                        adj[idx] *= 0.20
                                else:
                                    if cls_name in ("Expulsion", "Disqualification"):
                                        adj[idx] *= 2.4
                            elif has_yellow:
                                if cls_name in ("Delay_Warning", "Misconduct_Warning"):
                                    adj[idx] *= 2.2
                                    if cls_name == "Delay_Warning" and card_at_opp_wrist >= 0.22 and card_above_shoulder < 0.35:
                                        adj[idx] *= 1.6
                                    elif cls_name == "Misconduct_Warning" and card_at_opp_wrist < 0.15 and card_above_shoulder >= 0.45:
                                        adj[idx] *= 1.6
                                elif cls_name in ("Delay_Penalty", "Misconduct_Penalty"):
                                    adj[idx] *= 0.12
                                else:
                                    adj[idx] *= 0.18
                            elif has_red:
                                if cls_name in ("Delay_Penalty", "Misconduct_Penalty"):
                                    adj[idx] *= 2.2
                                    if cls_name == "Delay_Penalty" and card_at_opp_wrist >= 0.22 and card_above_shoulder < 0.35:
                                        adj[idx] *= 1.6
                                    elif cls_name == "Misconduct_Penalty" and card_at_opp_wrist < 0.15 and card_above_shoulder >= 0.45:
                                        adj[idx] *= 1.6
                                elif cls_name in ("Delay_Warning", "Misconduct_Warning"):
                                    adj[idx] *= 0.12
                                else:
                                    adj[idx] *= 0.18

                        probs = adj / max(1e-6, float(np.sum(adj)))

                    max_idx = int(np.argmax(probs))
                    conf = min(100.0, float(probs[max_idx]) * 100.0)
                    pred_label = classes[max_idx]

                    if has_yellow and not has_red:
                        if pred_label == "Delay_Penalty":
                            pred_label = "Delay_Warning"
                        elif pred_label == "Misconduct_Penalty":
                            pred_label = "Misconduct_Warning"
                    elif has_red and not has_yellow:
                        if pred_label == "Delay_Warning":
                            pred_label = "Delay_Penalty"
                        elif pred_label == "Misconduct_Warning":
                            pred_label = "Misconduct_Penalty"
            else:
                self.ema_probs = None
                self._recent_cards.clear()

            # Update Adaptive Confirmation & Auto-Transition Evaluator
            prev_state = self.evaluator.state
            status = self.evaluator.update(pred_label, conf, color_dets, is_moving=is_moving)
            if prev_state == "LOCKED" and status["state"] != "LOCKED":
                self._recent_cards.clear()
                self.ema_probs = None

            # Suppress card boxes if LOCKED decision is non-card
            if status["state"] == "LOCKED" and status["decision"] not in CARD_CALLS:
                color_dets = []

            inf_count += 1
            dt = time.perf_counter() - fps_timer
            if dt >= 0.5:
                current_inf_fps = inf_count / dt
                inf_count = 0
                fps_timer = time.perf_counter()
            else:
                current_inf_fps = self.inf_fps

            with self.lock:
                self.pose_landmarks = pose_lms
                self.hand_landmarks = hand_lms
                self.color_detections = color_dets
                self.light_info = light_info
                self.eval_status = status
                self.inf_fps = current_inf_fps

    def close(self):
        self.stopped = True
        with self.condition:
            self.condition.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.parallel_executor.shutdown(wait=True)
        self.pose_detector.close()
        self.hand_detector.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Volleyball Referee Signal Recognition (2-Second Evaluation + ESP32 16x4 I2C LCD)")
    parser.add_argument("--port", type=str, default=None, help="ESP32 COM port (e.g. COM5). Auto-detects if omitted.")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate for ESP32 (default: 115200).")
    parser.add_argument("--no-esp32", action="store_true", help="Disable ESP32 serial output.")
    parser.add_argument("--no-auto-light", action="store_true", help="Disable automatic dark/bright lighting adjustment.")
    parser.add_argument("--duration", type=float, default=2.0, help="Evaluation processing window in seconds (default: 2.0).")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 72)
    print(f" Volleyball Referee Signal Detection ({args.duration:.0f}-Second Evaluation Mode)")
    print("=" * 72)
    print(f"Features: {args.duration:.0f}-Second Processing Window | ESP32 16x4 I2C LCD Output | Auto-Lighting")
    print(f"Controls: [r] Reset {args.duration:.0f}s Window | [l] Light | [q] Quit | [c] Cam | [m] Mirror | [s] Skeleton | [k] Card\n")

    with open(CLF_PATH, "rb") as f:
        classifier = pickle.load(f)

    lcd_bridge = ESP32LcdBridge(
        port=args.port,
        baud=args.baud,
        enabled=not args.no_esp32,
        only_locked=True,
    )
    cam = ThreadedCamera(preferred_indices=(1, 0), width=1280, height=720, target_fps=60)
    display_auto_light = AutoLightingController(enabled=not args.no_auto_light)
    worker = OverclockedAsyncInferenceWorker(
        classifier,
        POSE_MODEL_PATH,
        HAND_MODEL_PATH,
        processing_duration=args.duration,
        auto_light=not args.no_auto_light,
    )

    mirror_mode = True
    draw_skeleton = True
    draw_color_boxes = True

    fps_history = deque(maxlen=30)
    prev_frame_time = time.perf_counter()
    display_fps = 0.0

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            current_time = time.perf_counter()
            dt = current_time - prev_frame_time
            prev_frame_time = current_time
            if dt > 0:
                fps_history.append(1.0 / dt)
                display_fps = sum(fps_history) / len(fps_history)

            if mirror_mode:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            frame, light_info = display_auto_light.adjust(frame)
            worker.submit_frame(frame, light_info=light_info)
            res = worker.get_results()

            pose_lms = res["pose_landmarks"]
            hand_lms = res["hand_landmarks"]
            color_dets = res["color_detections"]
            eval_stat = res["eval_status"]
            inf_fps = res["inf_fps"]

            # Stream evaluation state to ESP32 16x4 I2C LCD asynchronously
            lcd_bridge.send_evaluation(eval_stat)

            eval_state = eval_stat["state"]
            progress = eval_stat["progress"]
            elapsed = eval_stat["elapsed"]
            duration = eval_stat["duration"]
            candidate = eval_stat["candidate"]
            cand_conf = eval_stat["candidate_conf"]
            decision = eval_stat["decision"]
            confidence = eval_stat["confidence"]
            card = eval_stat["card"]

            # 1. Draw Skeleton overlays
            if draw_skeleton:
                if pose_lms:
                    for p1, p2 in ARM_CONNECTIONS:
                        pt1 = (int(pose_lms[p1].x * w), int(pose_lms[p1].y * h))
                        pt2 = (int(pose_lms[p2].x * w), int(pose_lms[p2].y * h))
                        cv2.line(frame, pt1, pt2, (255, 230, 0), 3)

                    for idx in ARM_JOINTS:
                        cx, cy = int(pose_lms[idx].x * w), int(pose_lms[idx].y * h)
                        cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1)

                if hand_lms:
                    for h_pts in hand_lms:
                        for p1, p2 in HAND_CONNECTIONS:
                            pt1 = (int(h_pts[p1].x * w), int(h_pts[p1].y * h))
                            pt2 = (int(h_pts[p2].x * w), int(h_pts[p2].y * h))
                            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

                        for lm in h_pts:
                            cx, cy = int(lm.x * w), int(lm.y * h)
                            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            # 2. Draw Live Card Color Bounding Boxes (always show live during IDLE/ANALYZING; card calls only when LOCKED)
            show_boxes_now = (eval_state != "LOCKED") or (decision in CARD_CALLS)
            if draw_color_boxes and show_boxes_now and color_dets:
                for det in color_dets:
                    x1, y1, x2, y2 = det["box"]
                    c_label = det["color"]
                    c_conf = det["confidence"]
                    box_color = det["box_color"]

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    tag = f"{c_label} ({c_conf:.0f}%)"
                    tag_size, _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + tag_size[0] + 6, max(22, y1)), box_color, -1)
                    cv2.putText(frame, tag, (x1 + 3, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)

            detected_colors_str = (
                " + ".join(sorted({d["color"] for d in color_dets})) if color_dets else "None"
            )

            # Separate Yellow and Red card HUD indicators (independent + simultaneous mode)
            y_confs = [d["confidence"] for d in color_dets if "YELLOW" in d["color"]]
            r_confs = [d["confidence"] for d in color_dets if "RED" in d["color"]]
            y_best = max(y_confs) if y_confs else 0.0
            r_best = max(r_confs) if r_confs else 0.0

            pill_x = 900
            pill_w = max(180, w - pill_x - 10)
            if pill_x + pill_w <= w - 10:
                # Yellow pill
                y_bg = (30, 80, 95) if y_confs else (25, 25, 25)
                y_bd = (0, 230, 255) if y_confs else (75, 75, 75)
                y_fg = (0, 240, 255) if y_confs else (130, 130, 130)
                cv2.rectangle(frame, (pill_x, 10), (pill_x + pill_w, 42), y_bg, -1)
                cv2.rectangle(frame, (pill_x, 10), (pill_x + pill_w, 42), y_bd, 2 if y_confs else 1)
                y_txt = f"YELLOW CARD: {y_best:.0f}%" if y_confs else "YELLOW CARD: --"
                cv2.putText(frame, y_txt, (pill_x + 12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.54, y_fg, 2 if y_confs else 1)

                # Red pill
                r_bg = (25, 25, 95) if r_confs else (25, 25, 25)
                r_bd = (60, 60, 255) if r_confs else (75, 75, 75)
                r_fg = (90, 110, 255) if r_confs else (130, 130, 130)
                cv2.rectangle(frame, (pill_x, 48), (pill_x + pill_w, 80), r_bg, -1)
                cv2.rectangle(frame, (pill_x, 48), (pill_x + pill_w, 80), r_bd, 2 if r_confs else 1)
                r_txt = f"RED CARD:    {r_best:.0f}%" if r_confs else "RED CARD:    --"
                cv2.putText(frame, r_txt, (pill_x + 12, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.54, r_fg, 2 if r_confs else 1)

                if y_confs and r_confs:
                    mode_txt = "BOTH CARDS DETECTED"
                    mode_col = (0, 255, 160)
                elif y_confs:
                    mode_txt = "MODE: YELLOW ONLY"
                    mode_col = (0, 230, 255)
                elif r_confs:
                    mode_txt = "MODE: RED ONLY"
                    mode_col = (90, 110, 255)
                else:
                    mode_txt = "MODE: NO CARD"
                    mode_col = (150, 150, 150)
                cv2.rectangle(frame, (pill_x, 86), (pill_x + pill_w, 110), (20, 20, 20), -1)
                cv2.putText(frame, mode_txt, (pill_x + 12, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.45, mode_col, 1)

            # 3. HUD Top Banner: 2-Second Processing & Decision Status
            banner_w = 880
            banner_h = 78
            cv2.rectangle(frame, (10, 10), (banner_w, banner_h), (20, 20, 20), -1)

            if eval_state == "IDLE":
                cv2.rectangle(frame, (10, 10), (banner_w, banner_h), (70, 70, 70), 1)
                title_text = "Signal: Waiting for referee gesture..."
                sub_text = (
                    f"Rapid consensus lock (max {duration:.0f}s) | "
                    f"Detecting Color: {detected_colors_str}"
                )
                cv2.putText(frame, title_text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (200, 200, 200), 2)
                color_text_col = (0, 230, 255) if "YELLOW" in detected_colors_str else ((80, 80, 255) if "RED" in detected_colors_str else (160, 160, 160))
                cv2.putText(frame, sub_text, (24, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_text_col, 1)

            elif eval_state == "ANALYZING":
                cv2.rectangle(frame, (10, 10), (banner_w, banner_h), (0, 180, 255), 1)
                title_text = f"DETECTING ({elapsed:.2f}s): {candidate or 'Tracking...'}"
                if candidate:
                    sub_text = f"Confidence: {cand_conf:.1f}% | Detecting Color: {detected_colors_str}"
                else:
                    sub_text = f"Tracking gesture... | Detecting Color: {detected_colors_str}"

                cv2.putText(frame, title_text, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 200, 255), 2)
                cv2.putText(frame, sub_text, (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)

                # Progress bar at bottom of banner
                bar_x1, bar_y = 24, 70
                bar_max_w = banner_w - 48
                cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + bar_max_w, bar_y + 4), (50, 50, 50), -1)
                fill_w = int(bar_max_w * progress)
                if fill_w > 0:
                    cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + fill_w, bar_y + 4), (0, 210, 255), -1)

            elif eval_state == "LOCKED":
                cv2.rectangle(frame, (10, 10), (banner_w, banner_h), (0, 220, 100), 2)
                card_str = f" | Card: {card}" if (decision in CARD_CALLS and card) else ""
                title_text = f"SIGNAL: {decision} ({confidence:.1f}%){card_str}"
                sub_text = "Auto-updates on new gesture or rest. Press [r] to reset."

                cv2.putText(frame, title_text, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (0, 255, 100), 2)
                cv2.putText(frame, sub_text, (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 255, 200), 1)

                # Completed full green progress bar
                bar_x1, bar_y = 24, 70
                bar_max_w = banner_w - 48
                cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + bar_max_w, bar_y + 4), (0, 255, 100), -1)

            # 4. HUD Bottom Bar: Overclocked FPS & Performance Stats
            if not display_auto_light.enabled:
                light_tag = "Light: OFF"
            elif light_info["active"]:
                if light_info["condition"] == "TOO DARK":
                    light_tag = f"Light: TOO DARK (x{light_info['gain']:.1f})"
                else:
                    light_tag = f"Light: {light_info['condition']} (g={light_info['gamma']:.2f})"
            else:
                light_tag = f"Light: OK ({light_info['raw_luma']:.0f})"

            stats_text = (
                f"FPS: {display_fps:.1f} (MP: {inf_fps:.1f}) | {light_tag} | {lcd_bridge.get_status_text()} | "
                f"Color: {'ON' if draw_color_boxes else 'OFF'} | [r] Reset {duration:.0f}s [l] Light [s] Skel [k] Color [c] Cam [q] Quit"
            )
            cv2.rectangle(frame, (10, h - 38), (w - 10, h - 8), (20, 20, 20), -1)
            cv2.rectangle(frame, (10, h - 38), (w - 10, h - 8), (80, 80, 80), 1)
            cv2.putText(frame, stats_text, (18, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1)

            cv2.imshow(f"Volleyball Referee Signal Recognition ({args.duration:.0f}-Second Evaluation)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break
            elif key == ord("r"):
                print(f"Resetting {args.duration:.0f}-second evaluation window...")
                worker.reset_evaluation()
                lcd_bridge.clear_evaluation()
            elif key == ord("l"):
                display_auto_light.enabled = not display_auto_light.enabled
                worker.auto_light.enabled = display_auto_light.enabled
                print(f"Auto-lighting {'ENABLED' if display_auto_light.enabled else 'DISABLED'}.")
            elif key == ord("m"):
                mirror_mode = not mirror_mode
            elif key == ord("s"):
                draw_skeleton = not draw_skeleton
            elif key == ord("k"):
                draw_color_boxes = not draw_color_boxes
            elif key == ord("c"):
                print("Switching webcam...")
                cam.switch_camera()

    finally:
        print("\nShutting down cleanly...")
        cam.release()
        worker.close()
        lcd_bridge.close()
        cv2.destroyAllWindows()
        print("Application stopped.")

if __name__ == "__main__":
    main()
