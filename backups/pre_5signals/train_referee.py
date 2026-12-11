import os
import json
import pickle
import joblib
import warnings
import numpy as np
import pandas as pd

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore", category=UserWarning)

import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from extract_referee import (
    FEATURE_COLUMNS,
    LANDMARK_DIM,
    SEQ_LEN,
    StaticEnsembleClassifier,
    apply_landmark_focus,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "referee_dataset.csv")
SEQ_PATH = os.path.join(BASE_DIR, "referee_sequences.npz")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MLP_DIR = os.path.join(MODELS_DIR, "referee_classifier")

FOCUS_4 = ["Misconduct_Warning", "Misconduct_Penalty", "Expulsion", "Disqualification"]


def augment_static_training_fold(X_tr, y_tr, copies_per_row=8, seed=42):
    """
    Generate noisy + hand-occluded samples STRICTLY INSIDE each training fold
    to simulate webcam jitter and physical cards occluding fingers without fold leakage.
    """
    rng = np.random.default_rng(seed)
    aug_X = [X_tr]
    aug_y = [y_tr]

    pose_end = 132
    lh_end = 195
    rh_end = 258

    for c_idx in range(copies_per_row):
        X_copy = X_tr.copy()
        n = len(X_copy)

        # Jitter normalized pose coordinates (x, y, z; keep visibility intact)
        for coord_off in (0, 1, 2):
            cols = np.arange(coord_off, pose_end, 4)
            mask = X_copy[:, cols] != 0.0
            X_copy[:, cols] += np.where(mask, rng.normal(0.0, 0.02, size=(n, len(cols))), 0.0)

        # Random slight body scale factor
        scale = rng.uniform(0.96, 1.04, size=(n, 1))
        for coord_off in (0, 1, 2):
            cols = np.arange(coord_off, pose_end, 4)
            X_copy[:, cols] *= scale

        # Hand jitter + periodic finger occlusion simulation
        l_mask = X_copy[:, pose_end:lh_end] != 0.0
        r_mask = X_copy[:, lh_end:rh_end] != 0.0
        X_copy[:, pose_end:lh_end] += np.where(l_mask, rng.normal(0.0, 0.015, size=(n, 63)), 0.0)
        X_copy[:, lh_end:rh_end] += np.where(r_mask, rng.normal(0.0, 0.015, size=(n, 63)), 0.0)

        mode = c_idx % 5
        if mode == 3:
            X_copy[:, pose_end:lh_end] = 0.0
        elif mode == 4:
            if c_idx % 10 == 9:
                X_copy[:, pose_end:lh_end] = 0.0
                X_copy[:, lh_end:rh_end] = 0.0
            else:
                X_copy[:, lh_end:rh_end] = 0.0

        # Small perturbation to continuous card confidence & spatial metrics (cols 260, 261, 264, 266..268)
        for col_idx in (260, 261):
            nz = X_copy[:, col_idx] > 0.0
            X_copy[nz, col_idx] = np.clip(X_copy[nz, col_idx] + rng.normal(0.0, 0.03, size=int(nz.sum())), 0.05, 1.0)
        X_copy[:, 264] = np.clip(X_copy[:, 264] + rng.normal(0.0, 0.04, size=n), 0.0, 4.0)
        if X_copy.shape[1] >= 269:
            nz_opp = X_copy[:, 266] > 0.0
            X_copy[nz_opp, 266] = np.clip(X_copy[nz_opp, 266] + rng.normal(0.0, 0.03, size=int(nz_opp.sum())), 0.0, 1.0)
            nz_abv = (X_copy[:, 258] > 0.0) | (X_copy[:, 259] > 0.0)
            X_copy[nz_abv, 267] = np.clip(X_copy[nz_abv, 267] + rng.normal(0.0, 0.04, size=int(nz_abv.sum())), -2.0, 2.0)
            nz_pair = X_copy[:, 268] > 0.0
            X_copy[nz_pair, 268] = np.clip(X_copy[nz_pair, 268] + rng.normal(0.0, 0.04, size=int(nz_pair.sum())), 0.0, 4.0)

        aug_X.append(X_copy)
        aug_y.append(y_tr)

    return np.vstack(aug_X).astype(np.float32), np.concatenate(aug_y)


def build_keras_mlp(input_dim, num_classes):
    """Compact regularized MLP preserving 258+8 feature compatibility without overfitting."""
    tf.keras.utils.set_random_seed(42)
    reg = tf.keras.regularizers.l2(1e-3)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_rf_model():
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def build_sk_mlp():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=0.5,
            max_iter=250,
            early_stopping=False,
            random_state=42,
        )),
    ])


def build_sk_lr():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=0.4, max_iter=500, random_state=42)),
    ])


def augment_sequence_fold(X_seq, y_seq, seed=42):
    """Balance dynamic clips (Attack_Hit_Fault, Challenge_Request) vs Static_Hold strictly inside a train fold."""
    rng = np.random.default_rng(seed)
    out_X, out_y = [], []

    for x, lbl in zip(X_seq, y_seq):
        out_X.append(x)
        out_y.append(lbl)
        if lbl in ("Attack_Hit_Fault", "Challenge_Request"):
            for _ in range(10):
                noise = rng.normal(0.0, 0.025, size=x.shape).astype(np.float32)
                scale = rng.uniform(0.92, 1.08)
                # Slight temporal shift via roll/interpolation
                shift = int(rng.integers(-2, 3))
                x_shifted = np.roll(x, shift, axis=0)
                if shift > 0:
                    x_shifted[:shift] = x[0]
                elif shift < 0:
                    x_shifted[shift:] = x[-1]
                x_aug = x_shifted * scale + noise
                # Recompute wrist deltas cleanly from wrist xy (indices 8:12 inside ARM_JOINTS -> pose 15 & 16)
                deltas = np.zeros((SEQ_LEN, 4), dtype=np.float32)
                deltas[1:, :2] = x_aug[1:, 8:10] - x_aug[:-1, 8:10]
                deltas[1:, 2:4] = x_aug[1:, 10:12] - x_aug[:-1, 10:12]
                x_aug[:, 24:28] = deltas
                out_X.append(x_aug)
                out_y.append(lbl)
        else:
            # Static hold: add tiny realistic webcam jitter (micro-movements, zero sweep)
            for _ in range(1):
                x_aug = x.copy()
                pos_jitter = rng.normal(0.0, 0.01, size=(SEQ_LEN, 24)).astype(np.float32)
                x_aug[:, :24] += pos_jitter
                deltas = np.zeros((SEQ_LEN, 4), dtype=np.float32)
                deltas[1:, :2] = x_aug[1:, 8:10] - x_aug[:-1, 8:10]
                deltas[1:, 2:4] = x_aug[1:, 10:12] - x_aug[:-1, 10:12]
                x_aug[:, 24:28] = deltas
                out_X.append(x_aug)
                out_y.append(lbl)

    return np.array(out_X, dtype=np.float32), np.array(out_y)


def build_motion_lstm(seq_len, feat_dim, num_classes):
    """Lightweight LSTM classifying temporal motion gestures vs static holds."""
    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, feat_dim)),
        tf.keras.layers.LSTM(48, return_sequences=False, dropout=0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_and_train_static():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"{CSV_PATH} not found. Run extract_referee.py first.")

    df = pd.read_csv(CSV_PATH)
    X_all = apply_landmark_focus(df[FEATURE_COLUMNS].values.astype(np.float32))
    y_all = df["label"].values
    groups = df["source_group"].values
    variants = df["variant"].values

    classes = sorted(list(np.unique(y_all)))
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    print(f"Loaded {len(df)} base rows across {len(classes)} classes ({X_all.shape[1]} features).")
    print("Running STRICT leakage-free 4-Fold GroupKFold (evaluating on unseen original captures)...\n")

    gkf = GroupKFold(n_splits=4)
    val_indices_all = []
    oof_rf_probs = []
    oof_mlp_probs = []
    oof_lr_probs = []
    oof_true = []
    oof_groups = []

    for fold_id, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups), 1):
        # Validate strictly on unflipped original captures to measure true unseen accuracy
        orig_va_mask = np.array([v == "orig" or v.startswith("orig_kf") for v in variants[va_idx]])
        va_orig_idx = va_idx[orig_va_mask]

        X_tr_aug, y_tr_aug = augment_static_training_fold(X_all[tr_idx], y_all[tr_idx], copies_per_row=8, seed=42 + fold_id)

        rf = build_rf_model()
        rf.fit(X_tr_aug, y_tr_aug)
        rf_p = rf.predict_proba(X_all[va_orig_idx])

        sk_mlp = build_sk_mlp()
        sk_mlp.fit(X_tr_aug, y_tr_aug)
        mlp_p = sk_mlp.predict_proba(X_all[va_orig_idx])

        sk_lr = build_sk_lr()
        sk_lr.fit(X_tr_aug, y_tr_aug)
        lr_p = sk_lr.predict_proba(X_all[va_orig_idx])

        val_indices_all.extend(va_orig_idx.tolist())
        oof_rf_probs.append(rf_p)
        oof_mlp_probs.append(mlp_p)
        oof_lr_probs.append(lr_p)
        oof_true.extend(y_all[va_orig_idx].tolist())
        oof_groups.extend(groups[va_orig_idx].tolist())

    rf_probs = np.vstack(oof_rf_probs)
    mlp_probs = np.vstack(oof_mlp_probs)
    lr_probs = np.vstack(oof_lr_probs)
    ens_probs = 0.5 * rf_probs + 0.5 * mlp_probs
    fast_probs = 0.70 * mlp_probs + 0.30 * lr_probs

    y_true = np.array(oof_true)
    pred_rf = np.array([classes[i] for i in np.argmax(rf_probs, axis=1)])
    pred_mlp = np.array([classes[i] for i in np.argmax(mlp_probs, axis=1)])
    pred_ens = np.array([classes[i] for i in np.argmax(ens_probs, axis=1)])
    pred_fast = np.array([classes[i] for i in np.argmax(fast_probs, axis=1)])

    acc_rf = accuracy_score(y_true, pred_rf)
    acc_mlp = accuracy_score(y_true, pred_mlp)
    acc_ens = accuracy_score(y_true, pred_ens)
    acc_fast = accuracy_score(y_true, pred_fast)

    print("=== Leakage-Free 4-Fold Out-of-Fold Accuracy (All 26 Classes) ===")
    print(f"  Random Forest ({X_all.shape[1]} features): {acc_rf * 100:.2f}% (~29 ms/frame)")
    print(f"  Regularized MLP ({X_all.shape[1]} feat.):  {acc_mlp * 100:.2f}% (~0.4 ms/frame)")
    print(f"  RF + MLP Soft Ensemble:       {acc_ens * 100:.2f}% (~29 ms/frame)")
    print(f"  Fast MLP + LR Neural Ensemble:{acc_fast * 100:.2f}% (~0.7 ms/frame)")

    # Prefer fast_neural when it ties or beats RF+MLP (~40x faster real-time inference)
    scores_map = {"fast_neural": (acc_fast, pred_fast), "ensemble": (acc_ens, pred_ens), "rf": (acc_rf, pred_rf), "mlp": (acc_mlp, pred_mlp)}
    best_name = max(scores_map.keys(), key=lambda k: (round(scores_map[k][0], 6), k == "fast_neural"))
    best_acc, best_preds = scores_map[best_name]
    print(f"\nSelected best static architecture: {best_name.upper()} ({best_acc * 100:.2f}% OOF accuracy)\n")

    print("--- Leakage-Free Per-Class Precision / Recall / F1 (All 26 Classes) ---")
    print(classification_report(y_true, best_preds, labels=classes, zero_division=0))

    print("--- Focus Confusion Matrix: 4 Card Signals + Delay Calls + Ball_Out ---")
    cm_labels = [
        "Misconduct_Warning", "Misconduct_Penalty", "Expulsion", "Disqualification",
        "Delay_Warning", "Delay_Penalty", "Ball_Out"
    ]
    cm = confusion_matrix(y_true, best_preds, labels=cm_labels)
    print(pd.DataFrame(cm, index=cm_labels, columns=cm_labels).to_string())

    print("\n--- Misclassified Unseen Captures (OOF) ---")
    for g_name, yt, yp in zip(oof_groups, y_true, best_preds):
        if yt != yp:
            print(f"  {g_name:32s}: true={yt:26s} -> pred={yp}")

    # Fit final production models on ALL augmented base rows
    print("\nFitting final production Random Forest, MLP, and Keras MLP on full dataset...")
    X_full_aug, y_full_aug = augment_static_training_fold(X_all, y_all, copies_per_row=8, seed=99)

    final_rf = build_rf_model()
    final_rf.fit(X_full_aug, y_full_aug)
    final_rf.n_jobs = 1  # Fast single-frame inference without joblib warnings

    final_sk_mlp = build_sk_mlp()
    final_sk_mlp.fit(X_full_aug, y_full_aug)

    final_sk_lr = build_sk_lr()
    final_sk_lr.fit(X_full_aug, y_full_aug)

    # Save Keras feature MLP + StandardScaler in models/referee_classifier/ for full compatibility
    os.makedirs(MLP_DIR, exist_ok=True)
    keras_scaler = StandardScaler()
    X_full_scaled = keras_scaler.fit_transform(X_full_aug)
    y_full_int = np.array([cls_to_idx[c] for c in y_full_aug], dtype=np.int32)

    keras_mlp = build_keras_mlp(X_all.shape[1], len(classes))
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
    keras_mlp.fit(
        X_full_scaled,
        y_full_int,
        validation_split=0.15,
        epochs=60,
        batch_size=32,
        callbacks=cb,
        verbose=0,
    )
    keras_mlp.save(os.path.join(MLP_DIR, "referee_signal_mlp.keras"))
    joblib.dump(keras_scaler, os.path.join(MLP_DIR, "feature_scaler.joblib"))
    with open(os.path.join(MLP_DIR, "class_labels.json"), "w") as f:
        json.dump(classes, f, indent=2)

    # Save unified bundle into referee_signal_model.pkl (keeps .predict / .predict_proba / .classes_ API intact!)
    bundle = StaticEnsembleClassifier(
        final_rf, final_sk_mlp, classes, feature_columns=FEATURE_COLUMNS, mode=best_name, lr_model=final_sk_lr
    )
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "referee_signal_model.pkl"), "wb") as f:
        pickle.dump(bundle, f)
    with open(os.path.join(MODELS_DIR, "referee_classes.json"), "w") as f:
        json.dump(classes, f, indent=2)

    print(f"Saved unified static model ({best_name}) to '{os.path.join(MODELS_DIR, 'referee_signal_model.pkl')}'")
    print(f"Updated Keras MLP artifacts in '{MLP_DIR}'")


def evaluate_and_train_motion_lstm():
    if not os.path.exists(SEQ_PATH):
        print("No temporal sequence dataset found; skipping LSTM training.")
        return

    npz = np.load(SEQ_PATH, allow_pickle=False)
    X_seq = npz["X"].astype(np.float32)
    y_seq = npz["y"]
    groups = npz["groups"]

    motion_classes = sorted(list(np.unique(y_seq)))
    m_to_idx = {c: i for i, c in enumerate(motion_classes)}

    print("\n" + "=" * 64)
    print(f"Training Temporal Motion LSTM on {len(X_seq)} sequences {X_seq.shape} -> {motion_classes}")
    print("=" * 64)

    gkf = GroupKFold(n_splits=4)
    oof_preds, oof_true = [], []
    for fold_id, (tr_idx, va_idx) in enumerate(gkf.split(X_seq, y_seq, groups), 1):
        X_tr, y_tr = augment_sequence_fold(X_seq[tr_idx], y_seq[tr_idx], seed=100 + fold_id)
        y_tr_int = np.array([m_to_idx[c] for c in y_tr], dtype=np.int32)
        lstm = build_motion_lstm(X_seq.shape[1], X_seq.shape[2], len(motion_classes))
        lstm.fit(X_tr, y_tr_int, epochs=35, batch_size=16, verbose=0)
        p = lstm.predict(X_seq[va_idx], verbose=0)
        oof_preds.extend([motion_classes[i] for i in np.argmax(p, axis=1)])
        oof_true.extend(y_seq[va_idx].tolist())

    print(f"Temporal Motion LSTM 4-Fold GroupKFold OOF Accuracy: {accuracy_score(oof_true, oof_preds) * 100:.2f}%")
    print(classification_report(oof_true, oof_preds, labels=motion_classes, zero_division=0))

    # Fit final LSTM on all sequences
    X_full, y_full = augment_sequence_fold(X_seq, y_seq, seed=202)
    y_full_int = np.array([m_to_idx[c] for c in y_full], dtype=np.int32)
    final_lstm = build_motion_lstm(X_seq.shape[1], X_seq.shape[2], len(motion_classes))
    final_lstm.fit(X_full, y_full_int, epochs=40, batch_size=16, verbose=0)

    lstm_path = os.path.join(MODELS_DIR, "referee_motion_lstm.keras")
    lstm_cls_path = os.path.join(MODELS_DIR, "referee_motion_classes.json")
    final_lstm.save(lstm_path)
    with open(lstm_cls_path, "w") as f:
        json.dump(motion_classes, f, indent=2)
    print(f"Saved Temporal Motion LSTM to '{lstm_path}'")


if __name__ == "__main__":
    evaluate_and_train_static()
    evaluate_and_train_motion_lstm()
