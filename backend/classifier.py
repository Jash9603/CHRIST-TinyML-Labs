"""Shared TensorFlow Lite inference for files and the Streamlit interface."""
from dataclasses import dataclass
import json
from pathlib import Path
from threading import Lock

import numpy as np

from backend.audio import log_mel, read_audio
from backend.config import ARTIFACTS, INPUT_SHAPE, LABELS, MAX_SECONDS, SAMPLE_RATE, STEP_SAMPLES, WINDOW_SAMPLES


class LiteModel:
    def __init__(self, path):
        from tensorflow import lite

        self.interpreter = lite.Interpreter(model_path=str(path), num_threads=2)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if tuple(self.input["shape"]) != (1, *INPUT_SHAPE) or tuple(self.output["shape"]) != (1, len(LABELS)):
            raise ValueError("This model has an unexpected input or output shape.")
        self.lock = Lock()

    def run(self, features):
        inputs = features.reshape(1, *INPUT_SHAPE)
        if self.input["dtype"] == np.int8:
            scale, zero = self.input["quantization"]
            inputs = np.clip(np.floor(inputs / scale + zero + 0.5), -128, 127).astype(np.int8)
        with self.lock:
            self.interpreter.set_tensor(self.input["index"], inputs)
            self.interpreter.invoke()
            scores = self.interpreter.get_tensor(self.output["index"])[0].astype(np.float32)
        if self.output["dtype"] == np.int8:
            scale, zero = self.output["quantization"]
            scores = (scores - zero) * scale
        return scores


def pick_label(scores, thresholds):
    index = int(np.argmax(scores))
    return index if index == 0 or scores[index] >= thresholds[LABELS[index]] else 0


@dataclass
class Event:
    label: str
    start: float
    end: float
    confidence: float


class Classifier:
    def __init__(self, artifacts: Path = ARTIFACTS, model_name="entrance_int8.tflite"):
        self.settings = json.loads((artifacts / "model.json").read_text(encoding="utf-8"))
        if tuple(self.settings["labels"]) != LABELS:
            raise ValueError("Model labels differ from the app configuration.")
        thresholds = self.settings.get("confidence_thresholds")
        if thresholds is None:
            thresholds = dict.fromkeys(LABELS[1:], self.settings["confidence"])
        self.thresholds = {label: float(thresholds[label]) for label in LABELS[1:]}
        if not all(0 <= value <= 1 for value in self.thresholds.values()):
            raise ValueError("Confidence thresholds must be between 0 and 1.")
        self.model = LiteModel(artifacts / model_name)
        if self.model.input["dtype"] != np.int8 or self.model.output["dtype"] != np.int8:
            raise ValueError("The app requires the exported INT8 model.")

    def score_windows(self, samples, *, live=False):
        if live:
            starts = range(0, len(samples) - WINDOW_SAMPLES + 1, STEP_SAMPLES)
        elif len(samples) <= WINDOW_SAMPLES:
            starts = [0]
            samples = np.pad(samples, (0, WINDOW_SAMPLES - len(samples)))
        else:
            last = len(samples) - WINDOW_SAMPLES
            starts = list(range(0, last + 1, STEP_SAMPLES))
            if starts[-1] != last:
                starts.append(last)
        for start in starts:
            features = log_mel(samples[start:start + WINDOW_SAMPLES])
            yield start, self.model.run(features)

    def analyze(self, source):
        samples = read_audio(source, max_seconds=MAX_SECONDS)
        return self.analyze_samples(samples)

    def analyze_samples(self, samples):
        duration = len(samples) / SAMPLE_RATE
        events = []
        by_label = {}
        for start, scores in self.score_windows(samples):
            index = pick_label(scores, self.thresholds)
            if index == 0:
                continue
            label = LABELS[index]
            begin = start / SAMPLE_RATE
            end = min(duration, (start + WINDOW_SAMPLES) / SAMPLE_RATE)
            previous = by_label.get(label)
            if previous is not None and begin < previous.end:
                previous.end = end
                previous.confidence = max(previous.confidence, float(scores[index]))
                continue
            event = Event(label, begin, end, float(scores[index]))
            events.append(event)
            by_label[label] = event
        return duration, events
