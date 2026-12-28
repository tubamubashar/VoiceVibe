from __future__ import annotations

import argparse
import copy
import inspect
import json
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.model import VoiceVibeNet

optuna.logging.set_verbosity(optuna.logging.WARNING)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)

            batch_len = yb.size(0)
            total_loss += loss.item() * batch_len
            total_samples += batch_len

            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(yb.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / max(total_samples, 1)
    acc = accuracy_score(y_true, y_pred)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return avg_loss, acc, weighted_f1, y_true, y_pred


def train_single_run(
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    input_dim: int,
    num_classes: int,
    lr: float,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    epochs: int,
    device: str,
    seed: int,
    feature_noise: float = 0.04,
    label_smoothing: float = 0.05,
    weight_decay: float = 5e-4,
    log_epoch_metrics: bool = True,
) -> tuple[dict, dict, np.ndarray, np.ndarray, list[dict]]:
    set_seed(seed)

    drop_last = len(X_train_t) % batch_size == 1
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=batch_size,
        shuffle=False,
    )

    model = VoiceVibeNet(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics = {
        "train_loss": 0.0,
        "val_loss": 0.0,
        "val_accuracy": 0.0,
        "val_f1_weighted": 0.0,
        "best_epoch": 1,
    }
    best_y_true = np.array([])
    best_y_pred = np.array([])
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            if feature_noise > 0.0:
                xb = xb + torch.randn_like(xb) * feature_noise

            optimizer.zero_grad()
            logits = model(xb)
            loss = train_criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_len = yb.size(0)
            running_loss += loss.item() * batch_len
            seen_samples += batch_len

        train_loss = running_loss / max(seen_samples, 1)
        val_loss, val_acc, val_f1, y_true, y_pred = evaluate_model(
            model, val_loader, val_criterion, device
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(train_loss), 4),
                "val_loss": round(float(val_loss), 4),
                "val_accuracy": round(float(val_acc), 4),
                "val_f1_weighted": round(float(val_f1), 4),
            }
        )

        if log_epoch_metrics:
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_f1_weighted": val_f1,
                },
                step=epoch,
            )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
                "val_f1_weighted": float(val_f1),
                "best_epoch": epoch,
            }
            best_y_true = y_true
            best_y_pred = y_pred

    return best_state, best_metrics, best_y_true, best_y_pred, history


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str = "VoiceVibe Validation Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#0f0f13")
    ax.set_facecolor("#0f0f13")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format="d")
    ax.set_title(title, color="#F4F4F5", pad=12)
    ax.tick_params(colors="#A1A1AA")
    ax.xaxis.label.set_color("#A1A1AA")
    ax.yaxis.label.set_color("#A1A1AA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#27272A")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train VoiceVibe PyTorch model with Optuna tuning and MLflow tracking."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--experiment-name", type=str, default="VoiceVibe-Speech-Emotion")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--n-trials", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument(
        "--val-mode",
        choices=["speaker", "stratified"],
        default="stratified",
        help="'stratified' makes a 70/15/15 train/val/test split; 'speaker' uses unseen actors for val and test.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-mfcc", type=int, default=40)
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--feature-noise", type=float, default=0.04)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    features_path = args.data_dir / "features.npy"
    labels_path = args.data_dir / "labels.npy"
    if not features_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Missing extracted features in {args.data_dir}. "
            "Run `python src/extract_features.py` first."
        )

    X = np.load(features_path)
    y_raw = np.load(labels_path)

    # Read preprocessing metadata saved by extract_features.py (falls back safely for older datasets)
    meta_path = args.data_dir / "meta.json"
    preprocess = "legacy_v1"
    feature_set = "mfcc_delta_160"
    sr = args.sr
    n_mfcc = args.n_mfcc
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            data_meta = json.load(f)
        preprocess = str(data_meta.get("preprocess", preprocess))
        feature_set = str(data_meta.get("feature_set", feature_set))
        sr = int(data_meta.get("sr", sr))
        n_mfcc = int(data_meta.get("n_mfcc", n_mfcc))

    actor_ids_path = args.data_dir / "actor_ids.npy"
    actor_ids = np.load(actor_ids_path) if actor_ids_path.exists() else None

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_.tolist()

    indices = np.arange(len(X))
    effective_val_mode = args.val_mode
    val_actors: list[int] = []
    test_actors: list[int] = []
    # Share of the remaining (non-test) data that goes to validation
    val_share = args.val_size / (1 - args.test_size)

    # Step 1: lock away the test set. Step 2: split the rest into train and validation.
    if (
        args.val_mode == "speaker"
        and actor_ids is not None
        and len(np.unique(actor_ids)) >= 8
    ):
        outer = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
        rest_idx, test_idx = next(outer.split(indices, y_encoded, groups=actor_ids))
        inner = GroupShuffleSplit(n_splits=1, test_size=val_share, random_state=args.seed)
        tr, va = next(inner.split(rest_idx, y_encoded[rest_idx], groups=actor_ids[rest_idx]))
        train_idx, val_idx = rest_idx[tr], rest_idx[va]
        val_actors = sorted({int(a) for a in actor_ids[val_idx]})
        test_actors = sorted({int(a) for a in actor_ids[test_idx]})
        print(f"Split mode : speaker-independent (val actors {val_actors}, test actors {test_actors})", flush=True)
    else:
        effective_val_mode = "stratified"
        rest_idx, test_idx = train_test_split(
            indices, test_size=args.test_size, random_state=args.seed, stratify=y_encoded
        )
        train_idx, val_idx = train_test_split(
            rest_idx, test_size=val_share, random_state=args.seed, stratify=y_encoded[rest_idx]
        )
        print("Split mode : stratified train / validation / test", flush=True)

    print(f"Original clips : train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)

    X_train = X[train_idx]
    y_train = y_encoded[train_idx]
    X_val = X[val_idx]
    y_val = y_encoded[val_idx]
    X_test = X[test_idx]
    y_test = y_encoded[test_idx]

    # Append waveform-augmented copies strictly to training split (ZERO leakage into validation!)
    aug_path = args.data_dir / "aug_features.npy"
    used_aug_copies = 0
    if aug_path.exists():
        X_aug_all = np.load(aug_path)
        if X_aug_all.shape[0] == len(X) and X_aug_all.shape[2] == X.shape[1]:
            k_aug = X_aug_all.shape[1]
            X_train_aug = X_aug_all[train_idx].reshape(-1, X.shape[1])
            y_train_aug = np.repeat(y_train, k_aug)
            X_train = np.vstack([X_train, X_train_aug]).astype(np.float32)
            y_train = np.concatenate([y_train, y_train_aug])
            used_aug_copies = int(k_aug)
            print(
                f"Training augmentation : +{len(X_train_aug)} noisy/gain-shifted clips (train split only)",
                flush=True,
            )

    # Fit StandardScaler strictly on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_test_scaled, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=False,
    )

    input_dim = X_train_scaled.shape[1]
    num_classes = len(class_names)
    num_actors = len(np.unique(actor_ids)) if actor_ids is not None else 0

    mlflow.set_tracking_uri(args.tracking_uri or f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(args.experiment_name)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    trial_records: list[dict] = []

    with mlflow.start_run(run_name="optuna_study_parent") as parent_run:
        mlflow.log_params(
            {
                "device": device,
                "seed": args.seed,
                "epochs": args.epochs,
                "n_trials": args.n_trials,
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "test_samples": len(X_test),
                "input_dim": input_dim,
                "num_classes": num_classes,
                "preprocess": preprocess,
                "feature_set": feature_set,
                "val_mode": effective_val_mode,
                "num_actors": num_actors,
                "aug_copies_train": used_aug_copies,
            }
        )

        def objective(trial: optuna.Trial) -> float:
            lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
            hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
            dropout = trial.suggest_float("dropout", 0.2, 0.55)
            batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

            with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True):
                mlflow.log_params(
                    {
                        "lr": lr,
                        "hidden_dim": hidden_dim,
                        "dropout": dropout,
                        "batch_size": batch_size,
                        "epochs": args.epochs,
                    }
                )
                _, metrics, _, _, _ = train_single_run(
                    X_train_t=X_train_t,
                    y_train_t=y_train_t,
                    X_val_t=X_val_t,
                    y_val_t=y_val_t,
                    input_dim=input_dim,
                    num_classes=num_classes,
                    lr=lr,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    batch_size=batch_size,
                    epochs=args.epochs,
                    device=device,
                    seed=args.seed,
                    feature_noise=args.feature_noise,
                    label_smoothing=args.label_smoothing,
                    log_epoch_metrics=True,
                )
                mlflow.log_metrics(
                    {
                        "best_train_loss": metrics["train_loss"],
                        "best_val_loss": metrics["val_loss"],
                        "best_val_accuracy": metrics["val_accuracy"],
                        "best_val_f1_weighted": metrics["val_f1_weighted"],
                    }
                )
                trial_records.append(
                    {
                        "id": f"trial_{trial.number:02d}",
                        "number": int(trial.number),
                        "lr": round(float(lr), 6),
                        "hidden_dim": int(hidden_dim),
                        "dropout": round(float(dropout), 3),
                        "batch_size": int(batch_size),
                        "val_acc": round(float(metrics["val_accuracy"]), 4),
                        "val_f1": round(float(metrics["val_f1_weighted"]), 4),
                        "best_epoch": int(metrics["best_epoch"]),
                        "status": "FINISHED",
                    }
                )
                print(
                    f"  [Trial {trial.number + 1:02d}/{args.n_trials:02d}] "
                    f"lr={lr:.5f} | hidden={hidden_dim:<3} | drop={dropout:.2f} | bs={batch_size:<2} "
                    f"-> val_acc={metrics['val_accuracy']:.4f} | val_f1={metrics['val_f1_weighted']:.4f}",
                    flush=True,
                )
                return metrics["val_f1_weighted"]

        print(f"Running Optuna optimization ({args.n_trials} trials, {args.epochs} epochs/trial)...", flush=True)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=args.seed),
        )
        study.optimize(objective, n_trials=args.n_trials)

        best_params = study.best_params
        best_trial_num = study.best_trial.number
        for rec in trial_records:
            if rec["number"] == best_trial_num:
                rec["status"] = "BEST"
        trial_records.sort(key=lambda r: r["val_f1"], reverse=True)

        print("\nBest Optuna Hyperparameters:")
        for key, value in best_params.items():
            print(f"  - {key}: {value}")

        best_state, final_metrics, y_true, y_pred, best_history = train_single_run(
            X_train_t=X_train_t,
            y_train_t=y_train_t,
            X_val_t=X_val_t,
            y_val_t=y_val_t,
            input_dim=input_dim,
            num_classes=num_classes,
            lr=best_params["lr"],
            hidden_dim=best_params["hidden_dim"],
            dropout=best_params["dropout"],
            batch_size=best_params["batch_size"],
            epochs=args.epochs,
            device=device,
            seed=args.seed,
            feature_noise=args.feature_noise,
            label_smoothing=args.label_smoothing,
            log_epoch_metrics=True,
        )

        best_model = VoiceVibeNet(
            input_dim=input_dim,
            hidden_dim=best_params["hidden_dim"],
            num_classes=num_classes,
            dropout=best_params["dropout"],
        )
        best_model.load_state_dict(best_state)
        best_model.eval()

        # The test set is used only here, once, after all tuning is finished
        test_loss, test_acc, test_f1, test_true, test_pred = evaluate_model(
            best_model, test_loader, nn.CrossEntropyLoss(), "cpu"
        )
        mlflow.log_metrics(
            {"test_loss": test_loss, "test_accuracy": test_acc, "test_f1_weighted": test_f1}
        )

        model_path = args.artifacts_dir / "best_model.pt"
        config_path = args.artifacts_dir / "model_config.json"
        scaler_path = args.artifacts_dir / "scaler.pkl"
        encoder_path = args.artifacts_dir / "label_encoder.pkl"
        cm_path = args.artifacts_dir / "confusion_matrix.png"
        exp_path = args.artifacts_dir / "experiments.json"

        torch.save(best_model.state_dict(), model_path)
        joblib.dump(scaler, scaler_path)
        joblib.dump(label_encoder, encoder_path)
        save_confusion_matrix(y_true, y_pred, class_names, cm_path)
        test_cm_path = args.artifacts_dir / "test_confusion_matrix.png"
        save_confusion_matrix(test_true, test_pred, class_names, test_cm_path, "VoiceVibe Test Confusion Matrix")

        model_config = {
            "input_dim": input_dim,
            "hidden_dim": int(best_params["hidden_dim"]),
            "dropout": float(best_params["dropout"]),
            "lr": float(best_params["lr"]),
            "batch_size": int(best_params["batch_size"]),
            "num_classes": num_classes,
            "classes": class_names,
            "n_mfcc": n_mfcc,
            "sr": sr,
            "preprocess": preprocess,
            "feature_set": feature_set,
            "val_mode": effective_val_mode,
            "val_actors": val_actors,
            "test_actors": test_actors,
            "test_accuracy": round(float(test_acc), 4),
            "test_f1_weighted": round(float(test_f1), 4),
            "num_actors": num_actors,
            "aug_copies_train": used_aug_copies,
            "best_val_accuracy": round(final_metrics["val_accuracy"], 4),
            "best_val_f1_weighted": round(final_metrics["val_f1_weighted"], 4),
            "best_epoch": final_metrics["best_epoch"],
            "best_trial_id": f"trial_{best_trial_num:02d}",
            "n_trials": args.n_trials,
            "epochs": args.epochs,
            "mlflow_run_id": parent_run.info.run_id,
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)

        experiments_payload = {
            "best_trial_id": f"trial_{best_trial_num:02d}",
            "best_val_f1_weighted": round(final_metrics["val_f1_weighted"], 4),
            "best_val_accuracy": round(final_metrics["val_accuracy"], 4),
            "val_mode": effective_val_mode,
            "num_actors": num_actors,
            "preprocess": preprocess,
            "feature_set": feature_set,
            "n_trials": args.n_trials,
            "epochs": args.epochs,
            "history": best_history,
            "trials": trial_records,
        }
        with open(exp_path, "w", encoding="utf-8") as f:
            json.dump(experiments_payload, f, indent=2)

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics(
            {
                "final_train_loss": final_metrics["train_loss"],
                "final_val_loss": final_metrics["val_loss"],
                "final_val_accuracy": final_metrics["val_accuracy"],
                "final_val_f1_weighted": final_metrics["val_f1_weighted"],
            }
        )
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(test_cm_path))
        mlflow.log_artifact(str(scaler_path), artifact_path="preprocessing")
        mlflow.log_artifact(str(encoder_path), artifact_path="preprocessing")
        mlflow.log_artifact(str(config_path))
        mlflow.log_artifact(str(exp_path))

        log_model_params = inspect.signature(mlflow.pytorch.log_model).parameters
        log_kwargs = {"name" if "name" in log_model_params else "artifact_path": "voicevibe_model"}
        if "serialization_format" in log_model_params:
            # Newer MLflow defaults to "pt2", which fails here without an input example
            log_kwargs["serialization_format"] = "pickle"
        model_info = mlflow.pytorch.log_model(best_model, **log_kwargs)

        # Remember where the logged model is, so predict_mlflow.py can load it
        model_config["mlflow_model_uri"] = model_info.model_uri
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)

        try:
            mlflow.register_model(model_uri=model_info.model_uri, name="VoiceVibeClassifier")
            print("Registered best model in MLflow Model Registry as 'VoiceVibeClassifier'.")
        except Exception:
            print(
                "Logged best PyTorch model to MLflow run artifacts "
                "(use --tracking-uri sqlite:///mlflow.db to enable local Model Registry)."
            )

        print("\nTraining Complete — Final Results:")
        print(f"  Validation Mode        : {effective_val_mode}")
        print(f"  Validation Accuracy    : {final_metrics['val_accuracy']:.4f}")
        print(f"  Validation Weighted F1 : {final_metrics['val_f1_weighted']:.4f}")
        print(f"  TEST Accuracy          : {test_acc:.4f}")
        print(f"  TEST Weighted F1       : {test_f1:.4f}")
        print("\nPer-Emotion Report (TEST set):")
        print(
            classification_report(
                test_true,
                test_pred,
                labels=list(range(len(class_names))),
                target_names=class_names,
                zero_division=0,
            ),
            flush=True,
        )
        print(f"  Optuna trials saved    : {exp_path.name} ({len(trial_records)} trials)", flush=True)
        print(f"  Artifacts saved in     : {args.artifacts_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
