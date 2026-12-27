from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from src.extract_features import extract_audio_features_and_heatmap
from src.model import VoiceVibeNet

ARTIFACTS_DIR = Path("artifacts")

EMOTION_META = {
    "neutral": {
        "label": "Neutral",
        "accent": "#A1A1AA",
        "soft": "rgba(161, 161, 170, 0.14)",
        "waveFreq": 0.18,
        "waveAmp": 0.42,
        "coords": "(0.00, -0.16)",
        "x": 50,
        "y": 58,
        "signal": "Steady & Clear",
        "insight": "Balanced vocal tone and even cadence. Add subtle pitch variation on key takeaways to keep listeners engaged.",
    },
    "calm": {
        "label": "Calm",
        "accent": "#6EE7B7",
        "soft": "rgba(110, 231, 183, 0.14)",
        "waveFreq": 0.22,
        "waveAmp": 0.58,
        "coords": "(+0.44, -0.44)",
        "x": 72,
        "y": 72,
        "signal": "Composed & Confident",
        "insight": "Composed vocal pacing with steady harmonic decay. Effective for persuasive openings and analytical explanations.",
    },
    "happy": {
        "label": "Happy",
        "accent": "#38BDF8",
        "soft": "rgba(56, 189, 248, 0.14)",
        "waveFreq": 0.42,
        "waveAmp": 1.05,
        "coords": "(+0.64, +0.62)",
        "x": 82,
        "y": 19,
        "signal": "Engaging & Energetic",
        "insight": "Bright upward pitch contours and dynamic energy that build warmth. Keep pace measured so complex points stay crisp.",
    },
    "sad": {
        "label": "Sad",
        "accent": "#818CF8",
        "soft": "rgba(129, 140, 248, 0.14)",
        "waveFreq": 0.16,
        "waveAmp": 0.36,
        "coords": "(-0.56, -0.58)",
        "x": 22,
        "y": 79,
        "signal": "Low Vocal Energy",
        "insight": "Subdued delivery energy. Raise vocal projection slightly, pause cleanly between thoughts, and lift pitch on final phrases.",
    },
    "angry": {
        "label": "Angry",
        "accent": "#EF4444",
        "soft": "rgba(239, 68, 68, 0.14)",
        "waveFreq": 0.72,
        "waveAmp": 1.25,
        "coords": "(-0.60, +0.64)",
        "x": 20,
        "y": 18,
        "signal": "High Vocal Intensity",
        "insight": "Strong spectral intensity and sharp attacks. Soften stressed consonants and insert brief pauses to channel power into persuasion.",
    },
    "fearful": {
        "label": "Fearful",
        "accent": "#FB7185",
        "soft": "rgba(251, 113, 133, 0.14)",
        "waveFreq": 0.60,
        "waveAmp": 0.74,
        "coords": "(-0.44, +0.34)",
        "x": 28,
        "y": 33,
        "signal": "Hesitant Delivery",
        "insight": "Vocal tension or micro-jitter detected. Slow down by 10–15%, take a full breath before opening lines, and land firmly on final words.",
    },
    "disgust": {
        "label": "Disgust",
        "accent": "#A3E635",
        "soft": "rgba(163, 230, 53, 0.14)",
        "waveFreq": 0.34,
        "waveAmp": 0.68,
        "coords": "(-0.36, -0.12)",
        "x": 32,
        "y": 56,
        "signal": "Sharp / Critical Tone",
        "insight": "Inflection may come across as dismissive. Neutralize steep downward drops and open key statements with a warmer tone.",
    },
    "surprised": {
        "label": "Surprised",
        "accent": "#F59E0B",
        "soft": "rgba(245, 158, 11, 0.14)",
        "waveFreq": 0.50,
        "waveAmp": 1.12,
        "coords": "(+0.48, +0.52)",
        "x": 74,
        "y": 24,
        "signal": "Expressive & Dynamic",
        "insight": "High vocal reactivity grabs attention fast. Follow up with a steadier cadence to reinforce authority and clarity.",
    },
}


class VoiceVibeBundle:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model: VoiceVibeNet | None = None
        self.scaler = None
        self.label_encoder = None
        self.config: dict = {}
        self.missing: list[str] = []
        self.error: str | None = None
        self._loaded_mtimes: dict[str, float] = {}
        self.reload()

    def _current_mtimes(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in ("model_config.json", "scaler.pkl", "label_encoder.pkl", "best_model.pt"):
            p = self.artifacts_dir / name
            if p.exists():
                try:
                    out[name] = p.stat().st_mtime
                except OSError:
                    pass
        return out

    def reload_if_changed(self) -> None:
        if not self.is_ready or self._current_mtimes() != self._loaded_mtimes:
            self.reload()

    @property
    def is_ready(self) -> bool:
        return self.model is not None and len(self.missing) == 0 and self.error is None

    def reload(self) -> None:
        required = ["model_config.json", "scaler.pkl", "label_encoder.pkl", "best_model.pt"]
        self.missing = [name for name in required if not (self.artifacts_dir / name).exists()]
        self.error = None
        self.model = None

        if self.missing:
            return

        try:
            with open(self.artifacts_dir / "model_config.json", "r", encoding="utf-8") as f:
                self.config = json.load(f)

            self.scaler = joblib.load(self.artifacts_dir / "scaler.pkl")
            self.label_encoder = joblib.load(self.artifacts_dir / "label_encoder.pkl")

            model = VoiceVibeNet(
                input_dim=int(self.config["input_dim"]),
                hidden_dim=int(self.config["hidden_dim"]),
                num_classes=int(self.config["num_classes"]),
                dropout=float(self.config["dropout"]),
            )
            try:
                state_dict = torch.load(
                    self.artifacts_dir / "best_model.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            except TypeError:
                state_dict = torch.load(
                    self.artifacts_dir / "best_model.pt",
                    map_location="cpu",
                )
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            self._loaded_mtimes = self._current_mtimes()
        except Exception as exc:
            self.error = str(exc)

    def predict_file(self, audio_path: str | Path) -> dict:
        if not self.is_ready or self.model is None or self.scaler is None or self.label_encoder is None:
            raise RuntimeError(
                "Model artifacts are missing or failed to load. "
                "Run extract_features.py and train.py first."
            )

        sr = int(self.config.get("sr", 22050))
        n_mfcc = int(self.config.get("n_mfcc", 40))
        preprocess = str(self.config.get("preprocess", "legacy_v1"))
        feature_set = str(self.config.get("feature_set", "mfcc_delta_160"))

        features, mfcc_heatmap, audio_quality = extract_audio_features_and_heatmap(
            audio_path,
            sr=sr,
            n_mfcc=n_mfcc,
            preprocess=preprocess,
            feature_set=feature_set,
            return_quality=True,
        )
        scaled = self.scaler.transform(features.reshape(1, -1)).astype(np.float32)
        x_tensor = torch.tensor(scaled, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(x_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        classes = self.label_encoder.classes_.tolist()
        prob_items = sorted(
            [
                {"emotion": str(cls).lower(), "label": str(cls).capitalize(), "pct": round(float(p) * 100.0, 2)}
                for cls, p in zip(classes, probs)
            ],
            key=lambda item: item["pct"],
            reverse=True,
        )
        top = prob_items[0]
        runner_up = prob_items[1] if len(prob_items) > 1 else None
        top_key = top["emotion"]
        meta = EMOTION_META.get(top_key, EMOTION_META["neutral"])

        return {
            "emotion": top_key,
            "label": meta["label"],
            "confidence": round(float(top["pct"]), 1),
            "runner_up": runner_up,
            "margin_pct": round(float(top["pct"] - runner_up["pct"]), 1) if runner_up else 100.0,
            "signal": meta["signal"],
            "insight": meta["insight"],
            "accent": meta["accent"],
            "soft": meta["soft"],
            "waveFreq": meta["waveFreq"],
            "waveAmp": meta["waveAmp"],
            "coords": meta["coords"],
            "probabilities": prob_items,
            "mfcc_heatmap": mfcc_heatmap,
            "audio_quality": audio_quality,
            "preprocess": preprocess,
            "feature_set": feature_set,
        }

    def get_metadata(self) -> dict:
        exp_path = self.artifacts_dir / "experiments.json"
        experiments = None
        if exp_path.exists():
            try:
                with open(exp_path, "r", encoding="utf-8") as f:
                    experiments = json.load(f)
            except Exception:
                experiments = None

        artifact_files = []
        for fname in [
            "best_model.pt",
            "model_config.json",
            "scaler.pkl",
            "label_encoder.pkl",
            "confusion_matrix.png",
            "experiments.json",
        ]:
            fpath = self.artifacts_dir / fname
            if fpath.exists():
                artifact_files.append(
                    {"name": fname, "size_kb": round(fpath.stat().st_size / 1024.0, 1)}
                )

        return {
            "ready": self.is_ready,
            "missing": self.missing,
            "error": self.error,
            "config": self.config,
            "experiments": experiments,
            "has_confusion_matrix": (self.artifacts_dir / "confusion_matrix.png").exists(),
            "artifacts": artifact_files,
            "emotion_meta": EMOTION_META,
        }
