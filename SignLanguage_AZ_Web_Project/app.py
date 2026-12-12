from flask import Flask, render_template, request, jsonify
from pathlib import Path
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)
BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
MODEL_PATH = BASE / "gesture_model.joblib"
DATA_DIR.mkdir(exist_ok=True)

def feature_vector(landmarks):
    """Normalize 21 hand landmarks so position and hand size matter less."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError("Expected 21 hand landmarks with x, y, z values.")
    pts = pts - pts[0]  # wrist becomes origin
    scale = float(np.max(np.abs(pts)))
    if scale > 1e-6:
        pts = pts / scale
    return pts.flatten().tolist()

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/api/sample")
def add_sample():
    body = request.get_json(force=True)
    letter = str(body.get("letter", "")).upper()
    if letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" or len(letter) != 1:
        return jsonify(error="Choose a letter from A to Z."), 400
    try:
        features = feature_vector(body.get("landmarks", []))
    except Exception as exc:
        return jsonify(error=str(exc)), 400

    path = DATA_DIR / f"{letter}.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    rows.append(features)
    path.write_text(json.dumps(rows))
    return jsonify(ok=True, count=len(rows), letter=letter)

@app.get("/api/counts")
def counts():
    result = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        path = DATA_DIR / f"{letter}.json"
        result[letter] = len(json.loads(path.read_text())) if path.exists() else 0
    return jsonify(result)

@app.post("/api/train")
def train():
    X, y = [], []
    counts = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        path = DATA_DIR / f"{letter}.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        counts[letter] = len(rows)
        for row in rows:
            X.append(row)
            y.append(letter)

    missing = [letter for letter, count in counts.items() if count < 10]
    if missing:
        return jsonify(error="Collect at least 10 samples for every letter. Missing: " + ", ".join(missing)), 400
    if len(set(y)) < 2:
        return jsonify(error="Collect samples for multiple letters first."), 400

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    model = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return jsonify(ok=True, samples=len(y), message="Model trained and saved. Try the live recognizer!")

@app.post("/api/predict")
def predict():
    if not MODEL_PATH.exists():
        return jsonify(error="Train your model first in the Training tab."), 400
    body = request.get_json(force=True)
    try:
        features = feature_vector(body.get("landmarks", []))
    except Exception as exc:
        return jsonify(error=str(exc)), 400
    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba([features])[0]
    index = int(np.argmax(probabilities))
    return jsonify(letter=str(model.classes_[index]), confidence=float(probabilities[index]))

@app.post("/api/clear-data")
def clear_data():
    for path in DATA_DIR.glob("*.json"):
        path.unlink()
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()
    return jsonify(ok=True)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
