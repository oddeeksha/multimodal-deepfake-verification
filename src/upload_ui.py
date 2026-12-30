from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List

import plotly.graph_objects as go
import streamlit as st

from src import engine_v2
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


def active_engine() -> str | None:
    """'v2' as soon as its weights are in the repo, otherwise 'v1', otherwise nothing."""
    if not engine_v2.missing_files():
        return "v2"
    return None if missing_bundle_files() else "v1"


def is_ready() -> bool:
    return active_engine() is not None


LABELS = {"visual": "Visual", "xception": "Xception", "effnb4": "EfficientNet", "audio": "Audio", "emotion": "Emotion"}
COLORS = {"visual": "#4c72b0", "xception": "#4c72b0", "effnb4": "#7f8c8d", "audio": "#55a868", "emotion": "#c44e52"}


@st.cache_resource(show_spinner="Loading the trained model heads…")
def _load_verifier(bundle_dir: str):
    # Imported here so the rest of the app still works if torch is not installed.
    from src.inference import DeepfakeVerifier

    return DeepfakeVerifier(Path(bundle_dir))


@st.cache_resource(show_spinner="Loading the v2 models (the first time takes several minutes)…")
def _load_v2():
    return engine_v2.V2Engine()


def _limitations():
    st.warning(
        "**Research prototype, not a forensic tool.** Please read this before trusting a result.\n\n"
        "- This model was trained with robustness as a priority and hence it is likely to give reliable"
        "results as long as the videos are not made by extremely good agents, hence be aware that any"
        "amount of confidence score from the model cannot be fully trusted.\n"
        "- Do not use the output to accuse, punish or make decisions about a person as this is a"
        "project made for academic and research purposes rather than real world usage"
    )

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def _showcase_gifs():
    fake_gif = ASSETS_DIR / "ai_cat.gif"
    real_gif = ASSETS_DIR / "real_cat.gif"
    if not (fake_gif.exists() and real_gif.exists()):
        return

    st.markdown("#### What this app is built to inspect")
    col_fake, col_real = st.columns(2)

    with col_fake:
        st.markdown(
            '<div style="color:#ff4b4b;font-weight:700;font-size:1.05rem;margin-bottom:0.25rem;">FAKE</div>',
            unsafe_allow_html=True,
        )
        st.image(str(fake_gif), use_container_width=True)
        st.caption("AI-generated / manipulated sample")

    with col_real:
        st.markdown(
            '<div style="color:#21c354;font-weight:700;font-size:1.05rem;margin-bottom:0.25rem;">REAL</div>',
            unsafe_allow_html=True,
        )
        st.image(str(real_gif), use_container_width=True)
        st.caption("Authentic / unedited reference sample")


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


def explain(r: AnalysisResult) -> str:
    """Plain-English summary built only from the numbers the model produced."""
    def leaning(p):
        if 0.4 < p < 0.6:
            return "close to undecided"
        if p >= 0.9:
            return "strongly points to fake"
        if p >= 0.5:
            return "leans fake"
        if p > 0.1:
            return "leans real"
        return "strongly points to real"

    names = {"visual": "Visual (face frames)", "xception": "Visual: Xception (face frames)",
             "effnb4": "Visual: EfficientNet-B4 (face frames)", "audio": "Audio (voice)",
             "emotion": "Emotion (face and voice features)"}
    side = "at or above" if r.fake_prob >= r.threshold else "below"
    text = [f"**Verdict: {r.verdict}.** The final fake score is {r.fake_prob:.1%}, {side} "
            f"the {r.threshold:.1%} cut-off needed to call a video fake."]

    used = {k: p for k, p in r.stream_probs.items() if p is not None}
    lines = [f"- **{names[k]}:** {p:.1%} fake, {leaning(p)}. Weight in the fusion: {r.weights[k]:.0%}."
             for k, p in used.items()]
    if not r.has_audio:
        lines.append("- **Audio (voice):** not used, because there is no usable audio in this video.")
    text.append("\n".join(lines))

    top = max(used, key=lambda k: r.weights[k])
    summary = f"The fusion network gave the most weight to the **{LABELS[top]}** stream."
    if len({p >= 0.5 for p in used.values()}) > 1:
        summary += " The streams disagree with each other, so treat this result with care."
    else:
        summary += f" All streams used lean {'fake' if next(iter(used.values())) >= 0.5 else 'real'}."
    text.append(summary)

    if r.borderline:
        text.append("The final score is close to the cut-off, so treat this result as inconclusive.")
    unsure = [k for k in used if r.stream_std[k] > 0.25]
    if unsure:
        text.append(f"Repeat runs of the {' and '.join(LABELS[k] for k in unsure)} stream gave very different answers, "
                    "so it is unsure about this video.")
    return "\n\n".join(text)


def _show_result(r: AnalysisResult):
    st.divider()
    st.subheader("Result")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model verdict", r.verdict, "borderline" if r.borderline else None, delta_color="off")
    k2.metric("P(fake)", f"{r.fake_prob:.1%}", f"threshold {r.threshold:.1%}", delta_color="off")
    k3.metric("Face found in", f"{r.faces_detected} / 16 frames")
    k4.metric("Audio analysed", "Yes" if r.has_audio else "No")

    st.markdown("#### Why the model said this")
    st.markdown(explain(r))
    for w in r.warnings:
        st.info(w)

    left, right = st.columns([1, 1.2])
    left.plotly_chart(_gauge(r.fake_prob, r.threshold), use_container_width=True)

    keys = list(r.stream_probs)
    with right:
        values = [r.stream_probs[k] for k in keys] + [r.fake_prob]
        fig = go.Figure(
            go.Bar(
                x=[LABELS[k] for k in keys] + ["Fusion"],
                y=[v or 0.0 for v in values],
                marker_color=[COLORS[k] for k in keys] + ["#8e44ad"],
                text=["n/a" if v is None else f"{v:.2f}" for v in values],
                textposition="auto",
            )
        )
        fig.update_layout(yaxis=dict(range=[0, 1.08], title="P(fake)"), height=260, margin=dict(l=10, r=10, t=30, b=20),
                          title="What each stream says")
        st.plotly_chart(fig, use_container_width=True)

    wfig = go.Figure(
        go.Bar(
            x=[r.weights[k] for k in keys],
            y=[LABELS[k] for k in keys],
            orientation="h",
            marker_color=[COLORS[k] for k in keys],
            text=["not used (no audio)" if k == "audio" and not r.has_audio else f"{r.weights[k]:.2f}" for k in keys],
            textposition="auto",
        )
    )
    wfig.update_layout(xaxis=dict(range=[0, 1], title="Fusion weight"), height=260, margin=dict(l=10, r=10, t=30, b=20),
                       title="How the fusion network weighted the streams")
    st.plotly_chart(wfig, use_container_width=True)

    with st.expander("Face crops the model actually saw (16 frames across the video)"):
        for row in range(2):
            idx = range(row * 8, row * 8 + 8)
            st.image([r.face_crops[i] for i in idx], width=110, caption=[f"t{i}" for i in idx])

    with st.expander("Details"):
        _details(r)


def _details(r: AnalysisResult):
    def chance(p):
        return "not used (no audio)" if p is None else f"{p:.4f} ({p:.1%})"

    def spread(s):
        if s is None:
            return "not used (no audio)"
        note = " - high, this stream is unsure" if s > 0.25 else ""
        return f"{s:.4f} ({s * 100:.1f} points){note}"

    rows = [
        ("Video length", f"{r.info.duration:.2f} seconds"),
        ("Frame rate", f"{r.info.fps:.2f} frames per second"),
        ("Resolution", f"{r.info.width} x {r.info.height}"),
        *[(f"Fake score: {LABELS[k]} stream", chance(v)) for k, v in r.stream_probs.items()],
        ("Fake score: simple average of streams", chance(r.naive_prob)),
        ("Fake score: final (fusion)", chance(r.fake_prob)),
        *[(f"Variation between repeat runs: {LABELS[k]}", spread(v)) for k, v in r.stream_std.items()],
        ("Audio and face emotion similarity (-1 to 1)",
         f"{r.av_emotion_sim:.4f}" if r.has_audio else "not used (no audio)"),
        ("Total analysis time", f"{r.timings.get('total_s', 0):.1f} seconds"),
    ]
    st.table({"Measure": [k for k, _ in rows], "Value": [v for _, v in rows]})


def render():
    st.subheader(f"🎬 Analyse your own video (model {active_engine() or 'not installed'})")
    _limitations()
    _showcase_gifs()

    engine = active_engine()
    if engine is None:
        st.error(
            "The trained model files are not in this deployment yet, so uploads cannot be analysed. "
            f"Missing from `models/`: {', '.join(missing_bundle_files())}"
        )
        return

    try:
        verifier = _load_v2() if engine == "v2" else _load_verifier(str(DEFAULT_BUNDLE_DIR))
    except BundleError as e:
        st.error(f"The model files in `models/` do not match the code: {e}")
        return
    except Exception as e:  # missing dependency, failed download, weights that do not match ...
        st.error(f"The {engine} analysis engine could not start: {e}")
        return

    up = st.file_uploader("Upload a video", type=ALLOWED_TYPES)
    if up is None:
        return
    if up.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"This file is {up.size / 1e6:.0f} MB; the limit is {MAX_UPLOAD_MB} MB.")
        return

    key = f"{engine}:{up.name}:{up.size}"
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
