from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
ANDROID_ASSETS = ROOT / "android/app/src/main/assets"

LABELS = ("background", "door_knock", "footsteps")
LABEL_TITLES = {"background": "Other sound", "door_knock": "Door knock", "footsteps": "Footsteps"}
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 2 * SAMPLE_RATE
STEP_SAMPLES = SAMPLE_RATE // 2
FRAME = 400
HOP = 320
FFT = 512
MELS = 32
FRAMES = 1 + (WINDOW_SAMPLES - FRAME) // HOP
INPUT_SHAPE = (FRAMES, MELS, 1)
MAX_SECONDS = 300
