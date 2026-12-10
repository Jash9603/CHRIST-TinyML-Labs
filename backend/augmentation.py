"""Simulate quiet and noisy microphone windows with split-local recordings."""

import numpy as np
from scipy.signal import lfilter

from backend.config import SAMPLE_RATE, WINDOW_SAMPLES


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def match_level(samples, level):
    return samples * (level / max(rms(samples), 1e-7))


def room_effect(samples, rng):
    smoothing = rng.uniform(0.1, 0.75)
    filtered = lfilter([1 - smoothing], [1, -smoothing], samples)
    reflected = filtered.copy()
    for delay_ms in rng.uniform(12, 130, size=4):
        delay = round(delay_ms * SAMPLE_RATE / 1000)
        reflected[delay:] += rng.uniform(-0.35, 0.35) * filtered[:-delay]
    return reflected


def shift_event(samples, rng):
    frame = SAMPLE_RATE // 10
    peak = np.square(samples).reshape(-1, frame).mean(axis=1).argmax() * frame
    max_shift = SAMPLE_RATE
    shift = rng.integers(max(-peak, -max_shift), min(WINDOW_SAMPLES - frame - peak, max_shift) + 1)
    shifted = np.roll(samples, shift)
    if shift > 0:
        shifted[:shift] = 0
    elif shift < 0:
        shifted[shift:] = 0
    return shifted


def augment(windows, labels, *, seed, copies):
    rng = np.random.default_rng(seed)
    backgrounds = windows[labels == 0]
    augmented = []
    targets = []
    for window, label in zip(windows, labels):
        augmented.append(window)
        targets.append(label)
        for _ in range(copies):
            signal = room_effect(shift_event(window, rng) if label else window, rng)
            level = 10 ** rng.uniform(-2.65, -1.3)
            mixed = match_level(signal, level)
            if rng.random() < 0.85:
                noise = backgrounds[rng.integers(len(backgrounds))]
                noise = np.roll(noise, rng.integers(WINDOW_SAMPLES))
                ratio = 10 ** (rng.uniform(-8, 20) / 20)
                mixed += match_level(noise, level / ratio)
            mixed += rng.normal(0, rng.uniform(0.00005, 0.0008), WINDOW_SAMPLES)
            augmented.append(np.clip(mixed, -1, 1))
            targets.append(label)
    return np.asarray(augmented, dtype=np.float32), np.asarray(targets)
