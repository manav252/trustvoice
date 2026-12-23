"""Noise-reduction dashboard (Streamlit) in front of the existing speaker modules.

    TRUSTVOICE_DATA_ROOT=/data streamlit run frontend/enhancement/app.py

Uploads live in a private temporary folder for the browser session, are replaced by the next
upload and are never written to the repository or logged.
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.enhancement import plots  # noqa: E402
from research.enhancement.config import load_config  # noqa: E402
from research.enhancement.pipeline import Enhancer, InvalidAudio, Result  # noqa: E402

NAMES = {"none": "Original", "deepfilternet": "DeepFilterNet3", "spectral_gate": "Spectral gating"}

st.set_page_config(page_title="TrustVoice noise reduction", layout="wide")


@st.cache_resource(show_spinner="Loading models")
def enhancer(limit_db: float | None, stationary: bool) -> Enhancer:
    return Enhancer(
        load_config(
            None,
            {
                "deepfilternet": {"atten_lim_db": limit_db},
                "spectral_gate": {"stationary": stationary},
            },
        )
    )


def workdir() -> Path:
    if "tmp" not in st.session_state:  # removed when the session object is released
        st.session_state.tmp = tempfile.TemporaryDirectory(prefix="trustvoice-enh-")
    return Path(st.session_state.tmp.name)


def store(upload, stem: str) -> Path:
    path = workdir() / f"{stem}.wav"  # our own name: the uploaded one is never used as a path
    path.write_bytes(upload.getvalue())
    return path


def png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    return buf.getvalue()


def wav(result: Result, which: str) -> bytes:
    if which == "original":
        return result.recording.path.read_bytes()
    buf = io.BytesIO()
    result.write_enhanced(buf)
    return buf.getvalue()


def metric_table(results: dict[str, Result]) -> pd.DataFrame:
    first = next(iter(results.values()))
    cols = {"Original": (first, "original")} | {
        NAMES[m]: (r, "enhanced") for m, r in results.items()
    }
    rows: dict[str, list] = {}
    for r, which in cols.values():
        rep, ref = r.report, r.report["reference_based"].get(which, {})
        meas, enh = rep["measured"][which], which == "enhanced"
        for key, value in (
            ("Measured: duration (s)", meas["duration_s"]),
            ("Measured: RMS level (dBFS)", meas["rms_dbfs"]),
            ("Measured: peak (dBFS)", meas["peak_dbfs"]),
            (
                "Measured: processing time (s)",
                rep["enhancement"]["processing_time_s"] if enh else None,
            ),
            (
                "Estimated: change in quiet frames (dB)",
                rep["estimated"]["quiet_frames_level_change_db"] if enh else None,
            ),
            (
                "Estimated: change in loud frames (dB)",
                rep["estimated"]["loud_frames_level_change_db"] if enh else None,
            ),
            ("With clean reference: SI-SDR (dB)", ref.get("si_sdr_db")),
            ("With clean reference: PESQ", ref.get("pesq")),
            ("With clean reference: STOI", ref.get("stoi")),
            (
                "Speaker: cosine to original (ECAPA)",
                rep["speaker_preservation"]["cosine_original_vs_enhanced"] if enh else None,
            ),
        ):
            rows.setdefault(key, []).append("n/a" if value is None else f"{value:.3f}")
    return pd.DataFrame(rows, index=list(cols)).T


st.title("Noise reduction before speaker analysis")
st.caption(
    "Compare the recording before and after noise reduction, then send either version to the "
    "speaker modules. In our tests full noise reduction made speaker verification worse in "
    "steady noise, so trust the result on the original (docs/AUDIO_ENHANCEMENT.md)."
)

with st.sidebar:
    st.header("Recording")
    up = st.file_uploader("Noisy recording (WAV)", type=["wav"], key="noisy")
    clean = st.file_uploader(
        "Clean reference (WAV, optional)",
        type=["wav"],
        key="clean",
        help="The same speech without noise, sample-aligned. Enables SI-SDR, PESQ and STOI.",
    )
    st.header("Method")
    methods = st.multiselect(
        "Noise reduction",
        ["deepfilternet", "spectral_gate"],
        default=["deepfilternet", "spectral_gate"],
        format_func=NAMES.get,
    )
    limit = st.slider(
        "DeepFilterNet3: maximum suppression (dB)",
        6,
        60,
        60,
        2,
        help="Lower values keep some noise and change the speech less. 60 = no limit.",
    )
    stationary = st.toggle("Spectral gating: assume constant noise", value=False)
    run = st.button(
        "Reduce noise", type="primary", disabled=up is None or not methods, width="stretch"
    )

if up is None:
    st.info("Upload a WAV recording to start.")
    st.stop()

if run:
    st.session_state.pop("results", None)
    st.session_state.pop("downstream", None)
    try:
        enh = enhancer(None if limit == 60 else float(limit), stationary)
        src = store(up, "input")
        ref = store(clean, "clean") if clean else None
        with st.spinner("Processing"):
            st.session_state.results = {m: enh.process(src, m, ref) for m in methods}
        st.session_state.source, st.session_state.enhancer = up.file_id, enh
    except (InvalidAudio, FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc).replace(str(workdir()), "").lstrip("/"))

results: dict[str, Result] = st.session_state.get("results") or {}
if not results or st.session_state.get("source") != up.file_id:
    st.audio(up)
    st.info("Press **Reduce noise** to process this recording.")
    st.stop()

first = next(iter(results.values()))
info = first.report["input"]
st.write(
    f"**{up.name}**: {info['sample_rate']} Hz, {info['channels']} channel(s), "
    f"{info['bit_depth']}, {info['duration_s']:.2f} s"
)
for w in info["warnings"]:
    st.warning(w)

for col, (label, r, which) in zip(
    st.columns(1 + len(results)),
    [("Original", first, "original")] + [(NAMES[m], r, "enhanced") for m, r in results.items()],
    strict=True,
):
    with col:
        st.subheader(label)
        data = wav(r, which)
        st.audio(data, format="audio/wav")
        if which == "enhanced":
            st.download_button(
                "Download WAV", data, f"denoised_{r.method}.wav", "audio/wav", key=f"dl-{r.method}"
            )

shown = st.segmented_control(
    "Method shown in the plots", list(results), default=next(iter(results)), format_func=NAMES.get
) or next(iter(results))
cache = st.session_state.setdefault("figs", {})
key = (up.file_id, shown, first.report["created_utc"])
if key not in cache:
    with st.spinner("Drawing"):
        cache.clear()
        cache[key] = {k: png(f) for k, f in results[shown].figures().items()}
figs = cache[key]
compare, single, waves, numbers = st.tabs(
    ["Spectrogram comparison", "Single spectrograms", "Waveforms", "Measurements"]
)
with compare:
    st.image(figs["spectrogram_comparison"], width="stretch")
with single:
    a, b = st.columns(2)
    a.image(figs["original_spectrogram"], width="stretch")
    b.image(figs["denoised_spectrogram"], width="stretch")
with waves:
    st.image(figs["waveform_comparison"], width="stretch")
with numbers:
    st.dataframe(metric_table(results), width="stretch")
    st.caption(
        "Estimated values describe level changes in frames that were quiet or loud in the "
        "original. They are not an SNR. PESQ, STOI and SI-SDR need a clean reference."
    )

st.divider()
st.header("Speaker analysis")
versions = {"none": "Original"} | {m: NAMES[m] for m in results}
chosen = st.multiselect(
    "Versions to analyse", list(versions), default=list(versions), format_func=versions.get
)
refs = st.file_uploader(
    "Recordings of the claimed speaker (WAV)", type=["wav"], accept_multiple_files=True
)
consent = st.checkbox("I have the speaker's permission to compare their voice")
if refs and not consent:
    st.caption("Confirm permission to run the speaker comparison.")
if st.button(
    "Run speaker analysis", type="primary", disabled=not chosen or (bool(refs) and not consent)
):
    try:
        paths = [str(store(r, f"ref{i}")) for i, r in enumerate(refs)]
        enh = st.session_state.enhancer
        with st.spinner("Running"):
            st.session_state.downstream = {
                versions[v]: enh.downstream(
                    results.get(v, first), "original" if v == "none" else "enhanced", paths
                )
                for v in chosen
            }
    except Exception as exc:  # reference files and connected modules can fail in many ways
        st.error(f"Speaker analysis failed: {str(exc).replace(str(workdir()), '')}")

for name, d in (st.session_state.get("downstream") or {}).items():
    ver, dia = d["verification"], d["diarization"]
    with st.container(border=True):
        st.subheader(name)
        a, b = st.columns(2)
        if "cosine" in ver:
            a.metric(
                "Speaker verification",
                "Match" if ver["match"] else "No match",
                f"cosine {ver['cosine']:.3f}, threshold {ver['threshold']:.3f}",
                delta_color="off",
                delta_arrow="off",
            )
        else:
            a.write("Verification skipped: add a recording of the claimed speaker.")
        if dia["status"] == "ok":
            b.metric("Speakers found", dia["n_speakers"])
            if dia["segments"]:
                st.pyplot(plots.timeline(dia["segments"], info["duration_s"]))
                with st.expander("Speaker segments"):
                    st.dataframe(pd.DataFrame(dia["segments"]), width="stretch", hide_index=True)
            else:
                b.write("No speech was found.")
        else:
            b.write("Diarization is switched off (`diarizer: null` in the settings).")
