package com.example.entrancemonitor;

import java.util.Arrays;

final class LogMel {
    static final int RATE = 16000;
    static final int WINDOW = 32000;
    static final int STEP = 8000;
    static final int FRAME = 400;
    static final int HOP = 320;
    static final int FFT_SIZE = 512;
    static final int BINS = FFT_SIZE / 2 + 1;
    static final int MELS = 32;
    static final int FRAMES = 1 + (WINDOW - FRAME) / HOP;

    private final float[] bank;
    private final double[] hann = new double[FRAME];
    private final double[] real = new double[FFT_SIZE];
    private final double[] imaginary = new double[FFT_SIZE];
    private final double[] power = new double[BINS];
    private final double[] cosine = new double[FFT_SIZE / 2];
    private final double[] sine = new double[FFT_SIZE / 2];
    private final int[] reversed = new int[FFT_SIZE];

    LogMel(float[] bank) {
        if (bank.length != MELS * BINS) {
            throw new IllegalArgumentException("Unexpected mel filter dimensions.");
        }
        this.bank = bank;
        for (int i = 0; i < FRAME; i++) {
            hann[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FRAME - 1));
        }
        int bits = Integer.numberOfTrailingZeros(FFT_SIZE);
        for (int i = 0; i < FFT_SIZE; i++) {
            reversed[i] = Integer.reverse(i) >>> (32 - bits);
        }
        for (int i = 0; i < cosine.length; i++) {
            double angle = -2 * Math.PI * i / FFT_SIZE;
            cosine[i] = Math.cos(angle);
            sine[i] = Math.sin(angle);
        }
    }

    void compute(short[] pcm, float[] output) {
        if (pcm.length != WINDOW || output.length != FRAMES * MELS) {
            throw new IllegalArgumentException("Unexpected waveform or feature dimensions.");
        }
        for (int frame = 0; frame < FRAMES; frame++) {
            Arrays.fill(real, 0);
            Arrays.fill(imaginary, 0);
            for (int i = 0; i < FRAME; i++) {
                real[reversed[i]] = (pcm[frame * HOP + i] / 32768.0) * hann[i];
            }
            transform();
            for (int i = 0; i < BINS; i++) {
                power[i] = (real[i] * real[i] + imaginary[i] * imaginary[i]) / FFT_SIZE;
            }
            for (int mel = 0; mel < MELS; mel++) {
                double energy = 0;
                for (int bin = 0; bin < BINS; bin++) {
                    energy += power[bin] * bank[mel * BINS + bin];
                }
                output[frame * MELS + mel] = (float) Math.log1p(100 * energy);
            }
        }
    }

    private void transform() {
        for (int size = 2; size <= FFT_SIZE; size *= 2) {
            int half = size / 2;
            int stride = FFT_SIZE / size;
            for (int start = 0; start < FFT_SIZE; start += size) {
                for (int i = 0; i < half; i++) {
                    int low = start + i;
                    int high = low + half;
                    double cos = cosine[i * stride];
                    double sin = sine[i * stride];
                    double r = real[high] * cos - imaginary[high] * sin;
                    double im = real[high] * sin + imaginary[high] * cos;
                    real[high] = real[low] - r;
                    imaginary[high] = imaginary[low] - im;
                    real[low] += r;
                    imaginary[low] += im;
                }
            }
        }
    }
}
