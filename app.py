from io import BytesIO

import streamlit as st

from backend.classifier import Classifier
from backend.config import ARTIFACTS, DATA, LABEL_TITLES

st.set_page_config(page_title="Entrance Monitor", page_icon="🎧", layout="centered")
st.markdown("""
<style>
.block-container { max-width: 49rem; padding-top: 2.7rem; padding-bottom: 3rem; }
.hero { padding: 1.6rem max(1rem, 4vw); margin-bottom: 1.35rem; border: 1px solid #32444d;
  border-radius: 1.35rem; background: linear-gradient(125deg, #1c3839, #17222e 75%); }
.hero h1 { margin: .45rem 0 .25rem; font-size: clamp(1.8rem, 6vw, 2.7rem); padding: 0; }
.hero p { margin: 0; color: #c2d4dc; }
.model-status { display: flex; align-items: center; gap: .55rem; color: #9af1cf; font-size: .9rem; }
.model-status span { width: .55rem; height: .55rem; border-radius: 50%; background: currentColor; }
[data-testid="stMetric"] { padding: .75rem .9rem; border: 1px solid #334052; border-radius: .85rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_classifier(model_stamp, settings_stamp):
    return Classifier()


model = ARTIFACTS / "entrance_int8.tflite"
settings = ARTIFACTS / "model.json"
ready = model.is_file() and settings.is_file()
status = f"INT8 model ready · {model.stat().st_size / 1024:.1f} KiB" if ready else "Model setup required"
st.markdown(f"""
<section class="hero"><div class="model-status"><span></span>{status}</div>
<h1>Entrance Monitor</h1>
<p>Find door knocks and footsteps in a microphone recording or audio file.</p></section>
""", unsafe_allow_html=True)

if not ready:
    st.warning("Run `python -m backend.train` to generate the model, then reload this page.")
    st.stop()


def time_label(seconds):
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remainder:04.1f}"


st.subheader("Listen to a clip")
mode = st.radio("Audio source", ("Sample clip", "Record", "Upload"), horizontal=True,
                label_visibility="collapsed")
source = None
source_key = None
if mode == "Sample clip":
    sample_options = {
        "Door knock": DATA / "samples/door_knock.wav",
        "Footsteps": DATA / "samples/footsteps.wav",
        "Other sound": DATA / "samples/background.wav",
    }
    selected = st.selectbox("Example", sample_options)
    sample_path = sample_options[selected]
    if sample_path.is_file():
        source = sample_path.read_bytes()
        source_key = (mode, selected)
        st.audio(source, format="audio/wav")
        st.caption("Held-out ESC-50 example.")
    else:
        st.info("Use a WAV file or the microphone to supply audio.")
elif mode == "Record":
    recording = st.audio_input("Record near the entrance", sample_rate=16_000)
    st.caption("On a phone, use an HTTPS URL to give the browser microphone access.")
    if recording:
        source = recording.getvalue()
        source_key = (mode, recording.file_id)
else:
    upload = st.file_uploader("Audio file", type=("wav", "flac", "ogg", "mp3"),
                              help="Up to five minutes of audio.")
    if upload:
        source = upload.getvalue()
        source_key = (mode, upload.file_id)

if st.button("Analyze sound", width="stretch", type="primary", disabled=source is None):
    try:
        with st.spinner("Analyzing audio…"):
            classifier = load_classifier(model.stat().st_mtime_ns, settings.stat().st_mtime_ns)
            duration, events = classifier.analyze(BytesIO(source))
        st.session_state["analysis"] = (source_key, duration, events)
    except (OSError, RuntimeError, ValueError) as error:
        st.session_state.pop("analysis", None)
        st.error(f"Could not analyze this clip. {error}")

result = st.session_state.get("analysis")
if result and result[0] == source_key:
    _, duration, events = result
    st.subheader("Detected activity")
    knocks = sum(event.label == "door_knock" for event in events)
    steps = sum(event.label == "footsteps" for event in events)
    indicators = st.columns(2)
    indicators[0].metric("Door knock events", knocks)
    indicators[1].metric("Footstep events", steps)
    if knocks:
        st.warning("Door knock detected")
    if events:
        st.table([
            {"Sound": LABEL_TITLES[event.label], "Time window": f"{time_label(event.start)} – {time_label(event.end)}",
             "Confidence": f"{event.confidence:.0%}"}
            for event in events
        ])
    else:
        st.info("No door knocks or footsteps detected in this clip.")
    st.caption(f"Analyzed {duration:.1f} seconds. The displayed time range combines overlapping detections.")

with st.expander("How this demo runs"):
    st.write("The browser sends your clip to the Python process for inference. Use the Android app "
             "for continuous listening with all audio processed on the phone.")
