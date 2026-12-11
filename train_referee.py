import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "referee_dataset.csv")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"referee_dataset.csv not found at {CSV_PATH}. Run extract_referee.py first.")

df = pd.read_csv(CSV_PATH)
X = df.drop("label", axis=1)
y = df["label"]

print(f"Loaded {len(X)} balanced samples across {y.nunique()} referee signal classes.")
print("-" * 55)

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf)
print(f"5-Fold Cross-Validation Accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

model.fit(X, y)

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
MODEL_OUTPUT = os.path.join(MODELS_DIR, "referee_signal_model.pkl")

with open(MODEL_OUTPUT, "wb") as f:
    pickle.dump(model, f)

print(f"Balanced Referee Signal Model saved to '{MODEL_OUTPUT}'")