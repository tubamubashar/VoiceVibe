from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import librosa
import numpy as np

# RAVDESS speech filename convention: 03-01-XX-01-02-01-YY.wav
# Index 2 (XX) = emotion code, Index 6 (YY) = actor ID (01..24)
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

DEFAULT_PREPROCESS = "rms_v2"
DEFAULT_FEATURE_SET = "mfcc_delta2_240"


def _assess_audio_quality(y_raw: np.ndarray, sample_rate: int) -> dict:
    """Measure basic audio quality before normalization so UI can warn on short/quiet/clipped files."""
    duration_sec = float(len(y_raw) / max(sample_rate, 1))
    if len(y_raw) == 0:
        return {
            "duration_sec": 0.0,
            "raw_rms": 0.0,
            "clipped_ratio": 0.0,
            "warnings": ["Recording appears empty — speak clearly for 2–5 seconds."],
        }

    centered = y_raw - float(np.mean(y_raw))
    raw_rms = float(np.sqrt(np.mean(centered * centered)))
    clipped_ratio = float(np.mean(np.abs(y_raw) >= 0.985))
    warnings: list[str] = []

    if duration_sec < 0.8:
        warnings.append(
            f"Clip is very short ({duration_sec:.1f}s) — try speaking for 2–5 seconds for steadier tone reading."
        )
    if raw_rms < 0.008:
        warnings.append(
            "Audio volume is very low — try a cleaner, clearer speech clip."
        )
    if clipped_ratio > 0.02:
        warnings.append(
            "Audio is clipping/distorting — try a cleaner unclipped speech clip."
        )

    return {
        "duration_sec": round(duration_sec, 2),
        "raw_rms": round(raw_rms, 5),
        "clipped_ratio": round(clipped_ratio, 4),
        "warnings": warnings,
    }


def _preprocess_waveform(
    y: np.ndarray,
    sample_rate: int,
    preprocess: str = DEFAULT_PREPROCESS,
) -> np.ndarray:
    if y is None or len(y) == 0:
        raise ValueError("Audio clip is empty or could not be decoded.")

    y = np.nan_to_num(y.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if preprocess == "rms_v2":
        # 1. Remove DC offset if present in raw recordings
        y = y - float(np.mean(y))

        # 2. Trim leading/trailing silence (slightly tighter to drop room hum)
        y_trimmed, _ = librosa.effects.trim(y, top_db=22)
        if len(y_trimmed) >= int(0.20 * sample_rate):
            y = y_trimmed

        # 3. Soft RMS loudness normalization with gain cap (prevents amplifying pure silence)
        rms = float(np.sqrt(np.mean(y * y)))
        if rms > 1e-4:
            target_rms = 0.08
            gain = min(target_rms / rms, 10.0)
            y = y * gain
            peak = float(np.max(np.abs(y)))
            if peak > 0.98:
                y = y * (0.98 / peak)
    else:
        # Legacy v1 behavior for backward compatibility with older trained artifacts
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trimmed) >= int(0.15 * sample_rate):
            y = y_trimmed

    # Ensure at least 1.0 second of audio so delta/delta2 kernels always have enough frames
    if len(y) < sample_rate:
        y = np.pad(y, (0, sample_rate - len(y)), mode="constant")

    return y.astype(np.float32)


def _mfcc_to_vector(
    mfcc: np.ndarray,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> np.ndarray:
    delta1 = librosa.feature.delta(mfcc)
    parts = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta1, axis=1),
        np.std(delta1, axis=1),
    ]
    if feature_set == "mfcc_delta2_240":
        delta2 = librosa.feature.delta(mfcc, order=2)
        parts.extend([np.mean(delta2, axis=1), np.std(delta2, axis=1)])

    features = np.concatenate(parts, axis=0).astype(np.float32)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_from_waveform(
    y_raw: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 40,
    preprocess: str = DEFAULT_PREPROCESS,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> tuple[np.ndarray, np.ndarray]:
    y = _preprocess_waveform(y_raw, sample_rate, preprocess=preprocess)
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=n_mfcc)
    features = _mfcc_to_vector(mfcc, feature_set=feature_set)
    return features, mfcc


def _augment_waveform(y_raw: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Mild gain/noise/time-shift augmentation applied strictly inside the training split."""
    y = np.nan_to_num(y_raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Random mic gain (handles loudness variation across clips)
    gain = float(rng.uniform(0.45, 1.6))
    y = y * gain

    # Additive low-level Gaussian noise (SNR roughly 18–34 dB)
    sig_rms = float(np.sqrt(np.mean(y * y)))
    if sig_rms > 1e-4:
        snr_db = float(rng.uniform(18.0, 34.0))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        noise = rng.normal(0.0, noise_rms, size=len(y)).astype(np.float32)
        y = y + noise

    # Mild circular time shift (<= 60 ms)
    max_shift = min(int(0.06 * sample_rate), max(len(y) // 10, 1))
    if max_shift > 1:
        shift = int(rng.integers(-max_shift, max_shift + 1))
        y = np.roll(y, shift)

    return np.clip(y, -1.0, 1.0).astype(np.float32)


def extract_audio_features(
    file_path: str | Path,
    sr: int = 22050,
    n_mfcc: int = 40,
    preprocess: str = "legacy_v1",
    feature_set: str = "mfcc_delta_160",
) -> np.ndarray:
    """Extract a fixed-length MFCC feature vector from an audio clip."""
    y_raw, sample_rate = librosa.load(str(file_path), sr=sr, mono=True)
    features, _ = _extract_from_waveform(
        y_raw, sample_rate, n_mfcc=n_mfcc, preprocess=preprocess, feature_set=feature_set
    )
    return features


def extract_audio_features_and_heatmap(
    file_path: str | Path,
    sr: int = 22050,
    n_mfcc: int = 40,
    heatmap_rows: int = 10,
    heatmap_cols: int = 40,
    preprocess: str = "legacy_v1",
    feature_set: str = "mfcc_delta_160",
    return_quality: bool = False,
):
    """Extract feature vector, normalized MFCC matrix, and optional raw mic quality info."""
    y_raw, sample_rate = librosa.load(str(file_path), sr=sr, mono=True)
    if y_raw is None or len(y_raw) == 0:
        raise ValueError("Audio clip is empty or could not be decoded.")

    quality = _assess_audio_quality(y_raw, sample_rate)
    features, mfcc = _extract_from_waveform(
        y_raw, sample_rate, n_mfcc=n_mfcc, preprocess=preprocess, feature_set=feature_set
    )

    row_idx = np.linspace(0, mfcc.shape[0] - 1, heatmap_rows).astype(int)
    col_idx = np.linspace(0, mfcc.shape[1] - 1, heatmap_cols).astype(int)
    grid = np.abs(mfcc[np.ix_(row_idx, col_idx)]).astype(np.float32)
    g_min = float(np.min(grid))
    g_max = float(np.max(grid))
    if g_max - g_min > 1e-6:
        grid = (grid - g_min) / (g_max - g_min)
    else:
        grid = np.zeros_like(grid)
    heatmap = [[round(float(v), 3) for v in row] for row in grid]

    if return_quality:
        return features, heatmap, quality
    return features, heatmap


def parse_ravdess_filename(wav_path: Path) -> tuple[str | None, int | None]:
    """Return (emotion_label, actor_id) from a RAVDESS .wav filename."""
    parts = wav_path.stem.split("-")
    if len(parts) < 7:
        return None, None

    emotion_code = parts[2]
    emotion = RAVDESS_EMOTIONS.get(emotion_code)
    try:
        actor_id = int(parts[6])
    except ValueError:
        return None, None

    return emotion, actor_id


def discover_balanced_samples(
    per_emotion: int = 2,
    include_custom: bool = True,
    folders: tuple[Path, ...] = (Path("samples"), Path("data/raw")),
) -> list[dict]:
    """Return balanced audio sample metadata covering ALL 8 RAVDESS emotions."""
    custom_items: list[dict] = []
    by_emotion: dict[str, list[dict]] = {name: [] for name in RAVDESS_EMOTIONS.values()}
    seen_paths: set[str] = set()

    for folder in folders:
        if not folder.exists():
            continue
        is_samples_dir = folder.name.lower() == "samples"
        audio_paths = sorted(
            [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".wav", ".mp3"}]
        )
        for path in audio_paths:
            resolved = str(path.resolve())
            if resolved in seen_paths:
                continue
            emotion, actor_id = parse_ravdess_filename(path)
            if emotion is not None:
                if is_samples_dir or len(by_emotion[emotion]) < per_emotion:
                    by_emotion[emotion].append(
                        {
                            "path": path,
                            "name": path.name,
                            "emotion": emotion,
                            "actor": actor_id,
                            "source": "samples" if is_samples_dir else "dataset",
                            "label": f"{emotion.capitalize()} — {path.name}",
                        }
                    )
                    seen_paths.add(resolved)
            elif include_custom and is_samples_dir:
                custom_items.append(
                    {
                        "path": path,
                        "name": path.name,
                        "emotion": "custom",
                        "actor": None,
                        "source": "samples",
                        "label": f"Custom — {path.name}",
                    }
                )
                seen_paths.add(resolved)

    ordered: list[dict] = list(custom_items)
    for emotion in RAVDESS_EMOTIONS.values():
        ordered.extend(by_emotion[emotion])

    for idx, item in enumerate(ordered):
        item["id"] = f"s{idx:03d}"

    return ordered


def build_dataset(
    data_dir: Path,
    output_dir: Path,
    max_actors: int = 0,
    sr: int = 22050,
    n_mfcc: int = 40,
    preprocess: str = DEFAULT_PREPROCESS,
    feature_set: str = DEFAULT_FEATURE_SET,
    augment_copies: int = 2,
    seed: int = 42,
) -> None:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {data_dir}\n"
            "Download RAVDESS Emotional Speech Audio and extract Actor_01..Actor_24 into data/raw/."
        )

    wav_files = sorted(data_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(
            f"No .wav files found inside {data_dir}.\n"
            "Expected paths like: data/raw/Actor_01/03-01-01-01-01-01-01.wav"
        )

    rng = np.random.default_rng(seed)
    feature_list: list[np.ndarray] = []
    aug_list: list[np.ndarray] = []
    label_list: list[str] = []
    actor_list: list[int] = []
    skipped = 0

    for wav_path in wav_files:
        emotion, actor_id = parse_ravdess_filename(wav_path)
        if emotion is None or actor_id is None:
            skipped += 1
            continue

        if max_actors > 0 and actor_id > max_actors:
            continue

        try:
            y_raw, sample_rate = librosa.load(str(wav_path), sr=sr, mono=True)
            feats, _ = _extract_from_waveform(
                y_raw,
                sample_rate,
                n_mfcc=n_mfcc,
                preprocess=preprocess,
                feature_set=feature_set,
            )
            feature_list.append(feats)
            label_list.append(emotion)
            actor_list.append(actor_id)

            # Generate leak-free per-clip augmented variants (train.py uses ONLY train_idx copies!)
            if augment_copies > 0:
                clip_augs = []
                for _ in range(augment_copies):
                    y_aug = _augment_waveform(y_raw, sample_rate, rng)
                    aug_feats, _ = _extract_from_waveform(
                        y_aug,
                        sample_rate,
                        n_mfcc=n_mfcc,
                        preprocess=preprocess,
                        feature_set=feature_set,
                    )
                    clip_augs.append(aug_feats)
                aug_list.append(np.stack(clip_augs, axis=0))
        except Exception as exc:
            print(f"[WARN] Skipped unreadable file {wav_path.name}: {exc}")
            skipped += 1

    if not feature_list:
        raise RuntimeError(
            "Zero valid RAVDESS clips were extracted. "
            "Check that filenames match the RAVDESS pattern (e.g. 03-01-03-01-01-01-01.wav)."
        )

    X = np.vstack(feature_list).astype(np.float32)
    y = np.array(label_list, dtype=str)
    actors = np.array(actor_list, dtype=np.int32)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "features.npy", X)
    np.save(output_dir / "labels.npy", y)
    np.save(output_dir / "actor_ids.npy", actors)

    aug_path = output_dir / "aug_features.npy"
    if augment_copies > 0 and aug_list:
        X_aug = np.stack(aug_list, axis=0).astype(np.float32)
        np.save(aug_path, X_aug)
    elif aug_path.exists():
        aug_path.unlink()

    unique_actors = sorted(set(actor_list))
    meta = {
        "preprocess": preprocess,
        "feature_set": feature_set,
        "sr": sr,
        "n_mfcc": n_mfcc,
        "input_dim": int(X.shape[1]),
        "num_samples": int(X.shape[0]),
        "num_actors": len(unique_actors),
        "actors": unique_actors,
        "augment_copies": int(augment_copies),
    }
    with open(output_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    actor_scope = f"Actor_01..Actor_{max_actors:02d}" if max_actors > 0 else f"All available ({len(unique_actors)} actors)"
    print(f"Extraction complete ({actor_scope})", flush=True)
    print(f"  Samples saved  : {X.shape[0]} (skipped: {skipped})")
    print(f"  Aug copies     : {augment_copies} per clip (train-only, leak-free)")
    print(f"  Feature dim    : {X.shape[1]} ({feature_set}, preprocess={preprocess})")
    print(f"  Output folder  : {output_dir.resolve()}")
    print("  Class counts   :")
    for emotion, count in sorted(Counter(label_list).items()):
        print(f"    - {emotion:<10}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract RMS-normalized MFCC features from RAVDESS .wav files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing RAVDESS Actor_* folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to save features.npy, labels.npy, actor_ids.npy, aug_features.npy, and meta.json.",
    )
    parser.add_argument(
        "--max-actors",
        type=int,
        default=0,
        help="Max actors to include (default: 0 = ALL actors in data/raw for broader multi-actor generalization; use 5 for quick test).",
    )
    parser.add_argument("--sr", type=int, default=22050, help="Target sample rate.")
    parser.add_argument("--n-mfcc", type=int, default=40, help="Number of MFCC coefficients.")
    parser.add_argument(
        "--preprocess",
        choices=["rms_v2", "legacy_v1"],
        default=DEFAULT_PREPROCESS,
        help="Waveform preprocessing mode (rms_v2 recommended for consistent loudness across .wav/.mp3 uploads).",
    )
    parser.add_argument(
        "--feature-set",
        choices=["mfcc_delta2_240", "mfcc_delta_160"],
        default=DEFAULT_FEATURE_SET,
        help="MFCC feature set (mfcc_delta2_240 adds delta-delta dynamics).",
    )
    parser.add_argument(
        "--augment-copies",
        type=int,
        default=2,
        help="Noisy/gain-shifted copies per clip used STRICTLY inside training split (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_actors=args.max_actors,
        sr=args.sr,
        n_mfcc=args.n_mfcc,
        preprocess=args.preprocess,
        feature_set=args.feature_set,
        augment_copies=args.augment_copies,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
