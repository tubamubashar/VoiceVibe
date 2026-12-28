"""Load the model logged in MLflow and predict the emotion of one audio clip.

Usage: python predict_mlflow.py samples/<clip>.wav
"""
import json
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import torch

from src.extract_features import extract_audio_features_and_heatmap

ROOT = Path(__file__).resolve().parent

if len(sys.argv) != 2:
    sys.exit("Usage: python predict_mlflow.py <audio file>")

config = json.loads((ROOT / "artifacts" / "model_config.json").read_text(encoding="utf-8"))
if "mlflow_model_uri" not in config:
    sys.exit("No MLflow model recorded yet. Run src/train.py first.")

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

# 1. Model, scaler and label names all come from MLflow
model = mlflow.pytorch.load_model(config["mlflow_model_uri"], map_location="cpu")
model.eval()


def load_from_run(name):
    path = mlflow.artifacts.download_artifacts(
        run_id=config["mlflow_run_id"], artifact_path=f"preprocessing/{name}"
    )
    return joblib.load(path)


scaler = load_from_run("scaler.pkl")
encoder = load_from_run("label_encoder.pkl")

# 2. Turn the clip into the same features used in training
features, _, _ = extract_audio_features_and_heatmap(
    sys.argv[1],
    sr=config["sr"],
    n_mfcc=config["n_mfcc"],
    preprocess=config["preprocess"],
    feature_set=config["feature_set"],
    return_quality=True,
)
x = torch.tensor(scaler.transform(features.reshape(1, -1)).astype(np.float32))

# 3. Predict
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]

best = int(probs.argmax())
print(f"Clip       : {Path(sys.argv[1]).name}")
print(f"Prediction : {encoder.classes_[best]} ({probs[best].item() * 100:.1f}%)")
