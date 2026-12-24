"""Streamlit page: upload a video and let the trained model score it. Rendered from app.py."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List

import plotly.graph_objects as go
import streamlit as st

from src.inference import (
    BUNDLE_FILES,
    DEFAULT_BUNDLE_DIR,
    MAX_DURATION_SEC,
    AnalysisResult,
    BundleError,
    NoFaceError,
    VideoError,
)

MAX_UPLOAD_MB = 100
ALLOWED_TYPES = ["mp4", "mov", "m4v", "avi", "mkv", "webm"]
RESULT_KEY = "upload_result"


def missing_bundle_files(bundle_dir: Path | None = None) -> List[str]:
    bundle_dir = Path(bundle_dir or DEFAULT_BUNDLE_DIR)      # looked up at call time so tests can redirect it
    return [f for f in BUNDLE_FILES.values() if not (bundle_dir / f).exists()]


def is_ready() -> bool:
    return not missing_bundle_files()


@st.cache_resource(show_spinner="Loading the trained model heads…")
def _load_verifier(bundle_dir: str):
    # Imported here so the rest of the app still works if torch is not installed.
    from src.inference import DeepfakeVerifier

    return DeepfakeVerifier(Path(bundle_dir))


def _limitations():
    st.warning(
        "**Research prototype, not a forensic tool.** Please read this before trusting a result.\n\n"
        "- The model was trained on two academic datasets only: FakeAVCeleb (celebrity interview clips) and "
        "FaceForensics++ (news-style clips, four older face-manipulation methods). Modern AI-generated video, "
        "phone footage, screen recordings or heavily edited clips can look nothing like that data.\n"
        "- On the project's own test set, **more than half of genuine clips were flagged as fake.** A FAKE verdict "
        "on a real-world video is weak evidence; an AUTHENTIC verdict is not proof either.\n"
        "- Only 16 face crops spread over the whole video and one 4-second audio window are analysed. "
        "If several people appear, only the first detected face is used.\n"
        "- Do not use the output to accuse, punish or make decisions about a person."
    )


def _gauge(p: float, thr: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "P(fake)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#c44e52" if p >= thr else "#55a868"},
                "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.9, "value": thr * 100},
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def _show_result(r: AnalysisResult):
    st.divider()
    st.subheader("Result")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model verdict", r.verdict, "borderline" if r.borderline else None, delta_color="off")
    k2.metric("P(fake)", f"{r.fake_prob:.1%}", f"threshold {r.threshold:.1%}", delta_color="off")
    k3.metric("Face found in", f"{r.faces_detected} / 16 frames")
    k4.metric("Audio analysed", "Yes" if r.has_audio else "No")

    if r.borderline:
        st.warning(
            f"The score is within 10 points of the decision threshold ({r.threshold:.1%}), so this result is "
            "close to a coin flip. Treat it as inconclusive."
        )
    for w in r.warnings:
        st.info(w)

    left, right = st.columns([1, 1.2])
    left.plotly_chart(_gauge(r.fake_prob, r.threshold), use_container_width=True)
    left.caption("The black line is the decision threshold tuned on the validation set.")

    with right:
        fig = go.Figure(
            go.Bar(
                x=["Visual", "Audio", "Emotion", "Fusion"],
                y=[r.stream_probs["visual"], r.stream_probs["audio"] or 0.0, r.stream_probs["emotion"], r.fake_prob],
                marker_color=["#7f8c8d", "#27ae60", "#2980b9", "#8e44ad"],
                text=[
                    f"{r.stream_probs['visual']:.2f}",
                    f"{r.stream_probs['audio']:.2f}" if r.stream_probs["audio"] is not None else "n/a",
                    f"{r.stream_probs['emotion']:.2f}",
                    f"{r.fake_prob:.2f}",
                ],
                textposition="auto",
            )
        )
        fig.update_layout(yaxis=dict(range=[0, 1.08], title="P(fake)"), height=260, margin=dict(l=10, r=10, t=30, b=20),
                          title="What each stream says")
        st.plotly_chart(fig, use_container_width=True)

    wfig = go.Figure(
        go.Bar(
            x=[r.weights["visual"], r.weights["audio"], r.weights["emotion"]],
            y=["Visual", "Audio", "Emotion"],
            orientation="h",
            marker_color=["#4c72b0", "#55a868", "#c44e52"],
            text=[f"{r.weights['visual']:.2f}", f"{r.weights['audio']:.2f}", f"{r.weights['emotion']:.2f}"],
            textposition="auto",
        )
    )
    wfig.update_layout(xaxis=dict(range=[0, 1], title="Fusion weight"), height=220, margin=dict(l=10, r=10, t=30, b=20),
                       title="How the fusion network weighted the streams")
    st.plotly_chart(wfig, use_container_width=True)
    st.caption(
        "These weights come from a learned gate. In this project's own stress tests they did not always move in "
        "the direction you would expect when one stream was degraded, so read them as a description of what the "
        "network did, not as a measure of how trustworthy each stream is."
    )

    with st.expander("Face crops the model actually saw (16 frames across the video)"):
        for row in range(2):
            idx = range(row * 8, row * 8 + 8)
            st.image([r.face_crops[i] for i in idx], width=110, caption=[f"t{i}" for i in idx])

    with st.expander("Details"):
        st.write(
            {
                "video_seconds": round(r.info.duration, 2),
                "fps": round(r.info.fps, 2),
                "resolution": f"{r.info.width}x{r.info.height}",
                "simple_average_of_streams": round(r.naive_prob, 4),
                "mc_dropout_std_visual": round(r.stream_std["visual"], 4),
                "mc_dropout_std_audio": None if r.stream_std["audio"] is None else round(r.stream_std["audio"], 4),
                "mc_dropout_std_emotion": round(r.stream_std["emotion"], 4),
                "mean_av_emotion_similarity": round(r.av_emotion_sim, 4),
                "timings_seconds": {k: round(v, 1) for k, v in r.timings.items()},
            }
        )


def render():
    st.subheader("🎬 Analyse your own video")
    _limitations()

    missing = missing_bundle_files()
    if missing:
        st.error(
            "The trained model files are not in this deployment yet, so uploads cannot be analysed. "
            f"Missing from `models/`: {', '.join(missing)}"
        )
        st.markdown(
            "Create them once, where your training outputs live, then commit the `models/` folder:\n"
            "```bash\npython scripts/export_inference_bundle.py\n```"
        )
        return

    try:
        verifier = _load_verifier(str(DEFAULT_BUNDLE_DIR))
    except BundleError as e:
        st.error(f"The model files in `models/` do not match the code: {e}")
        return
    except Exception as e:  # torch / timm / transformers not installed, etc.
        st.error(f"The analysis engine could not start: {e}")
        return

    st.caption(
        f"Up to {MAX_UPLOAD_MB} MB and {MAX_DURATION_SEC:.0f} s. The first analysis after the server starts downloads "
        "about 1 GB of pretrained feature extractors and can take several minutes; later ones take well under a "
        "minute on a GPU and roughly a minute on a shared CPU. The video is written to a temporary file for "
        "the analysis and deleted straight afterwards; the app does not keep it."
    )
    up = st.file_uploader("Upload a video", type=ALLOWED_TYPES)
    if up is None:
        st.info("Choose a video with a visible face. Short clips (5–15 s) match the training data best.")
        return
    if up.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"This file is {up.size / 1e6:.0f} MB; the limit is {MAX_UPLOAD_MB} MB.")
        return

    key = f"{up.name}:{up.size}"
    st.video(up)

    if st.button("Analyse video", type="primary"):
        suffix = Path(up.name).suffix or ".mp4"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        bar = st.progress(0.0, text="Starting…")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(up.getbuffer())
            result = verifier.analyze(tmp, progress=lambda frac, msg: bar.progress(frac, text=msg))
            st.session_state[RESULT_KEY] = (key, result)
        except NoFaceError:
            st.session_state.pop(RESULT_KEY, None)
            st.error("No face could be found in this video, so there is nothing for the model to analyse.")
        except VideoError as e:
            st.session_state.pop(RESULT_KEY, None)
            st.error(str(e))
        except Exception as e:
            st.session_state.pop(RESULT_KEY, None)
            st.error(f"Analysis failed: {e}")
        finally:
            bar.empty()
            try:
                os.remove(tmp)
            except OSError:
                pass

    stored = st.session_state.get(RESULT_KEY)
    if stored and stored[0] == key:
        _show_result(stored[1])
