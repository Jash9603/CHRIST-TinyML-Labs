"""Evaluate live alerts on reproducible continuous mixtures of ESC-50 audio."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from backend.audio import read_audio, strongest_window
from backend.augmentation import match_level, rms
from backend.classifier import Classifier, Event
from backend.config import ARTIFACTS, DATA, LABELS, SAMPLE_RATE
from backend.evaluate_session import MODELS, android_events, summarize
from backend.train import read_recordings


def taper(samples):
    samples = samples.copy()
    length = min(SAMPLE_RATE // 50, len(samples) // 2)
    if length:
        fade = np.linspace(0, 1, length, dtype=np.float32)
        samples[:length] *= fade
        samples[-length:] *= fade[::-1]
    return samples


def simulated_room(samples):
    low_pass = butter(2, 2800, fs=SAMPLE_RATE, output="sos")
    filtered = sosfilt(low_pass, samples)
    echoed = filtered.copy()
    for milliseconds, gain in ((23, 0.35), (47, -0.23), (84, 0.18), (125, 0.10)):
        delay = SAMPLE_RATE * milliseconds // 1000
        echoed[delay:] += gain * filtered[:-delay]
    return taper(echoed)


def build_sessions(rows, seed):
    rng = np.random.default_rng(seed)
    background = [row for row in rows if row.label == 0]
    foreground = [row for row in rows if row.label != 0]
    rng.shuffle(background)
    rng.shuffle(foreground)
    bed = np.concatenate([match_level(taper(read_audio(row.path)), 0.008) for row in background])
    duration = 8 * len(foreground) * SAMPLE_RATE
    if len(bed) < duration:
        raise ValueError("The split needs eight seconds of background per foreground clip.")

    quiet = np.zeros(duration, dtype=np.float32)
    noisy = bed[:duration].copy()
    echo = noisy.copy()
    annotations = []
    for index, row in enumerate(foreground):
        start = int((index * 8 + 3 + rng.uniform(0, 0.8)) * SAMPLE_RATE)
        event = taper(strongest_window(read_audio(row.path)))
        end = start + len(event)
        segment = slice(start, end)
        level = rms(bed[segment])
        quiet[segment] += match_level(event, 0.025)
        noisy[segment] += match_level(event, level * np.sqrt(10))
        echo[segment] += match_level(simulated_room(event), level)
        annotations.append(Event(LABELS[row.label], start / SAMPLE_RATE, end / SAMPLE_RATE, 1))
    return {
        "quiet": (quiet, annotations),
        "10_db": (noisy, annotations),
        "0_db_with_room_effects": (echo, annotations),
        "background_only": (bed, []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=1201)
    args = parser.parse_args()
    rows = [row for row in read_recordings(args.data_dir, None) if row.split == args.split]
    sessions = build_sessions(rows, args.seed)
    report = {}
    for name, filename in MODELS.items():
        classifier = Classifier(args.artifacts, filename)
        report[name] = {
            condition: summarize(len(samples) / SAMPLE_RATE, annotations, android_events(classifier, samples))
            for condition, (samples, annotations) in sessions.items()
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
