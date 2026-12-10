from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from scipy.signal import resample_poly

from backend.config import FFT, FRAME, HOP, MELS, SAMPLE_RATE, WINDOW_SAMPLES

HANN = np.hanning(FRAME).astype(np.float32)


def make_mel_bank():
    frequencies = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    limits = 2595 * np.log10(1 + np.array([60, 7600]) / 700)
    points = 700 * (10 ** (np.linspace(*limits, MELS + 2) / 2595) - 1)
    left = (frequencies[None, :] - points[:-2, None]) / np.diff(points)[:-1, None]
    right = (points[2:, None] - frequencies[None, :]) / np.diff(points)[1:, None]
    return np.maximum(0, np.minimum(left, right)).astype(np.float32)


MEL_BANK = make_mel_bank()


def read_audio(source, max_seconds=None):
    if isinstance(source, Path):
        source = str(source)
    with sf.SoundFile(source) as audio:
        duration = audio.frames / audio.samplerate
        if max_seconds is not None and duration > max_seconds:
            raise ValueError(f"Use audio of up to {max_seconds} seconds.")
        samples = audio.read(dtype="float32", always_2d=True).mean(axis=1)
        rate = audio.samplerate
    if not len(samples):
        raise ValueError("This audio file is empty.")
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    return np.clip(np.nan_to_num(samples), -1, 1).astype(np.float32)


def strongest_window(samples):
    """Pick the highest-energy 2 s from a weakly labeled source clip."""
    if len(samples) <= WINDOW_SAMPLES:
        return np.pad(samples, (0, WINDOW_SAMPLES - len(samples)))
    starts = np.r_[np.arange(0, len(samples) - WINDOW_SAMPLES, SAMPLE_RATE // 10),
                   len(samples) - WINDOW_SAMPLES]
    integral = np.r_[0, np.cumsum(np.square(samples), dtype=np.float64)]
    start = starts[np.argmax(integral[starts + WINDOW_SAMPLES] - integral[starts])]
    return samples[start:start + WINDOW_SAMPLES]


def log_mel(window):
    frames = np.lib.stride_tricks.sliding_window_view(window, FRAME)[::HOP]
    power = np.abs(rfft(frames * HANN, n=FFT, axis=-1)) ** 2 / FFT
    mel = power @ MEL_BANK.T
    return np.log1p(100 * mel)[..., None].astype(np.float32)
