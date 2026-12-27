from __future__ import annotations

import base64
import mimetypes
import os
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.extract_features import discover_balanced_samples
from src.inference import VoiceVibeBundle

APP_ROOT = Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "static"
ARTIFACTS_DIR = APP_ROOT / "artifacts"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_SAMPLE_AUDIO_URI_BYTES = 5 * 1024 * 1024

st.set_page_config(
    page_title="VOICEVIBE® — Speech Emotion & Delivery Confidence Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Mount the exact 3D WebGL VoiceVibe Studio UI inside Streamlit
voicevibe_studio = components.declare_component(
    "voicevibe_studio",
    path=str(STATIC_DIR),
)


@st.cache_resource
def get_bundle() -> VoiceVibeBundle:
    return VoiceVibeBundle(ARTIFACTS_DIR)


@st.cache_data(show_spinner=False)
def _file_to_data_uri(path_str: str, mtime: float, size: int) -> str:
    """Base64-encode a local file into a browser data URI (cache invalidated on mtime/size)."""
    raw = Path(path_str).read_bytes()
    mime = mimetypes.guess_type(path_str)[0] or "application/octet-stream"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_meta_payload(bundle: VoiceVibeBundle) -> dict:
    meta = bundle.get_metadata()
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
    if cm_path.exists():
        try:
            stat = cm_path.stat()
            meta["confusion_matrix_uri"] = _file_to_data_uri(
                str(cm_path), stat.st_mtime, stat.st_size
            )
        except Exception:
            meta["confusion_matrix_uri"] = None
    else:
        meta["confusion_matrix_uri"] = None
    return meta


def build_sample_catalog() -> tuple[list[dict], list[str], dict[str, dict]]:
    items = discover_balanced_samples(
        per_emotion=2,
        include_custom=True,
        folders=(APP_ROOT / "samples", APP_ROOT / "data" / "raw"),
    )
    public_list = [
        {
            "id": it["id"],
            "name": it["name"],
            "emotion": it["emotion"],
            "actor": it["actor"],
            "source": it["source"],
            "label": it["label"],
        }
        for it in items
    ]
    emotions = sorted({s["emotion"] for s in public_list if s["emotion"] != "custom"})
    lookup = {it["id"]: it for it in items}
    return public_list, emotions, lookup


def inject_fullscreen_iframe_css() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        footer,
        #MainMenu {
            display: none !important;
            visibility: hidden !important;
        }
        html, body, .stApp, [data-testid="stAppViewContainer"], .main {
            background: #070709 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        .block-container,
        [data-testid="stMainBlockContainer"],
        [data-testid="stAppViewBlockContainer"] {
            max-width: 100% !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        iframe[title*="voicevibe_studio"],
        iframe[src*="voicevibe_studio"],
        [data-testid="stCustomComponentV1"] iframe {
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            height: 100dvh !important;
            border: none !important;
            z-index: 99999 !important;
            background: #070709 !important;
            display: block !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def handle_component_event(event: dict, bundle: VoiceVibeBundle, sample_lookup: dict[str, dict]) -> bool:
    """Process one event from the frontend. Returns True if Streamlit should rerun."""
    if not isinstance(event, dict):
        return False

    req_id = event.get("req_id")
    if not req_id or req_id == st.session_state.get("vv_last_req_id"):
        return False

    st.session_state["vv_last_req_id"] = req_id
    action = event.get("action")

    if action == "predict_sample":
        sample_id = str(event.get("sample_id", ""))
        item = sample_lookup.get(sample_id)
        if not item:
            st.session_state["vv_error_msg"] = "Sample clip not found."
            st.session_state["vv_error_id"] = req_id
            return True
        try:
            bundle.reload_if_changed()
            pred = bundle.predict_file(item["path"])
            pred["req_id"] = req_id
            pred["source"] = "sample"
            pred["filename"] = item["name"]
            pred["true_emotion"] = item["emotion"] if item["emotion"] != "custom" else None
            st.session_state["vv_prediction"] = pred

            spath = Path(item["path"])
            if spath.exists() and spath.stat().st_size <= MAX_SAMPLE_AUDIO_URI_BYTES:
                stat = spath.stat()
                st.session_state["vv_sample_audio_uri"] = _file_to_data_uri(
                    str(spath), stat.st_mtime, stat.st_size
                )
                st.session_state["vv_sample_audio_id"] = req_id
            st.session_state["vv_return_page"] = "studio"
        except Exception as exc:
            st.session_state["vv_error_msg"] = f"Sample analysis failed: {exc}"
            st.session_state["vv_error_id"] = req_id
        return True

    if action == "predict_audio":
        b64 = event.get("audio_b64")
        if not b64:
            st.session_state["vv_error_msg"] = "Empty audio payload received."
            st.session_state["vv_error_id"] = req_id
            return True

        temp_path: Path | None = None
        try:
            raw_bytes = base64.b64decode(b64)
            if len(raw_bytes) == 0:
                raise ValueError("Audio clip is empty.")
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise ValueError("Audio clip exceeds 25 MB limit.")

            raw_name = str(event.get("filename", "upload.wav"))
            suffix = Path(raw_name).suffix.lower()
            if suffix not in {".wav", ".mp3", ".ogg", ".webm", ".flac", ".m4a"}:
                suffix = ".wav"

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                temp_path = Path(tmp.name)

            bundle.reload_if_changed()
            pred = bundle.predict_file(temp_path)
            pred["req_id"] = req_id
            pred["source"] = "upload"
            pred["filename"] = Path(raw_name).name
            st.session_state["vv_prediction"] = pred
            st.session_state["vv_return_page"] = "studio"
        except Exception as exc:
            st.session_state["vv_error_msg"] = f"Could not analyze audio: {exc}"
            st.session_state["vv_error_id"] = req_id
        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
        return True

    return False


def main() -> None:
    bundle = get_bundle()
    bundle.reload_if_changed()

    inject_fullscreen_iframe_css()

    meta_payload = build_meta_payload(bundle)
    public_samples, emotions, sample_lookup = build_sample_catalog()

    event = voicevibe_studio(
        meta=meta_payload,
        samples=public_samples,
        emotions=emotions,
        prediction=st.session_state.get("vv_prediction"),
        sample_audio_uri=st.session_state.get("vv_sample_audio_uri"),
        sample_audio_id=st.session_state.get("vv_sample_audio_id"),
        error_msg=st.session_state.get("vv_error_msg"),
        error_id=st.session_state.get("vv_error_id"),
        active_page=st.session_state.get("vv_return_page"),
        key="voicevibe_studio_main",
        default=None,
    )

    if handle_component_event(event, bundle, sample_lookup):
        st.rerun()


if __name__ == "__main__":
    main()
