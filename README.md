# VoiceVibe — Speech Emotion & Delivery Confidence Analyzer

## Portal Project Description
**VoiceVibe** is an end-to-end deep learning system that evaluates vocal emotion and speaking delivery confidence from short speech clips. Built for public speakers, debaters, and students, VoiceVibe extracts fixed-length MFCC features from RAVDESS `.wav` audio clips using `librosa`, uses a clean **80% train / 20% validation** stratified split with `StandardScaler` fit strictly on the training split, and trains a regularized PyTorch MLP (`Linear -> BatchNorm1d -> ReLU -> Dropout`) with `nn.CrossEntropyLoss`. Hyperparameters (`lr`, `hidden_dim`, `dropout`, `batch_size`) are tuned with **Optuna** to maximize weighted validation F1, while **MLflow** tracks every trial's parameters, loss curves, validation metrics, confusion matrix artifact, and best PyTorch model. The interactive 3D web interface (available via both **Streamlit** `app.py` and standalone `server.py`) runs CPU inference on uploaded `.wav`/`.mp3` clips or balanced sample clips covering all 8 RAVDESS emotions.

---

## Project Structure
- `src/extract_features.py` — Extracts fixed-length MFCC features from RAVDESS `.wav` clips and provides balanced 8-emotion sample discovery.
- `src/model.py` — PyTorch `VoiceVibeNet` architecture (raw logits output, no manual Softmax).
- `src/train.py` — 80/20 split (`--val-mode stratified` default, optional `--val-mode speaker`), leak-free `StandardScaler`, Optuna tuning, MLflow tracking, and `artifacts/` export.
- `src/inference.py` — Shared inference wrapper with auto-reload and backward compatibility (`160-dim` legacy & `240-dim` `rms_v2`).
- `app.py` — Streamlit web app rendering `static/index.html` (recommended for Streamlit Community Cloud deployment).
- `server.py` — Zero-extra-dependency local server rendering the same `static/index.html` (local viva backup).
- `static/index.html` — Moving Three.js 3D WebGL Studio interface (`Overview`, `Studio`, `Voice Map`, `Experiments`).

---

## Quickstart (Windows PowerShell)
```powershell
# 1. Extract MFCC features from RAVDESS
python src/extract_features.py --data-dir data/raw --output-dir data/processed --max-actors 0

# 2. Train with 80/20 split, Optuna tuning, and MLflow tracking
python src/train.py --data-dir data/processed --artifacts-dir artifacts --val-mode stratified --n-trials 15 --epochs 40

# 3. Inspect MLflow experiments (http://127.0.0.1:5000)
mlflow ui

# 4. Launch Streamlit app (http://localhost:8501)
streamlit run app.py

# Optional local backup server (http://127.0.0.1:8000)
python server.py
```

---

## 3-Question Viva Cheat Sheet

### Q1. How is the dataset split, and why fit `StandardScaler` only on the training set?
- The RAVDESS dataset is split **80% training / 20% held-out validation** (stratified across all 8 emotions so class balance is preserved; optional `--val-mode speaker` holds out unseen actors).
- Fitting `StandardScaler` strictly on `X_train` prevents data leakage from validation mean/variance into training. The fitted `scaler.pkl` is saved and reused during inference.

### Q2. Why use `nn.CrossEntropyLoss` without a Softmax layer in `VoiceVibeNet`, and why optimize weighted F1?
- `nn.CrossEntropyLoss` combines `LogSoftmax` + `NLLLoss` internally for numerical stability; adding a manual Softmax inside `forward()` would distort gradients. `torch.softmax()` is only called during inference to display percentages.
- RAVDESS has fewer `neutral` clips than other emotions (neutral only has normal intensity), so weighted validation F1 balances precision and recall across unequal class counts.

### Q3. How do MLflow and shared modules keep experiments reproducible?
- Every Optuna trial logs hyperparameters (`lr`, `hidden_dim`, `dropout`, `batch_size`), epoch-level metrics, confusion matrix artifact, and the best PyTorch model under fixed random seeds (`torch.manual_seed`).
- Both training and web inference share `src/model.py` and `src/extract_features.py`, preventing train/serving skew.
