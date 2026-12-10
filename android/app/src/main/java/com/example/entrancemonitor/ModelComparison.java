package com.example.entrancemonitor;

import java.util.Locale;

final class ModelComparison {
    private final EventGate ptqGate = new EventGate();
    private final EventGate qatGate = new EventGate();
    private final StringBuilder windows = new StringBuilder();
    private int count;
    private int disagreements;
    private long ptqTime;
    private long qatTime;

    void add(long endMillis, SoundModel.Prediction ptq, SoundModel.Prediction qat) {
        boolean ptqEvent = ptqGate.accepts(ptq.label(), endMillis);
        boolean qatEvent = qatGate.accepts(qat.label(), endMillis);
        count++;
        if (!ptq.label().equals(qat.label())) disagreements++;
        ptqTime += ptq.inferenceNanos();
        qatTime += qat.inferenceNanos();
        windows.append(String.format(Locale.ROOT, "\n%.1fs  PTQ %s\n       QAT %s",
                endMillis / 1000.0, describe(ptq, ptqEvent), describe(qat, qatEvent)));
    }

    String format() {
        return String.format(Locale.ROOT,
                "%d of %d windows disagreed\nMean inference · PTQ %.2f ms / QAT %.2f ms\n"
                        + "Window end · knock / footsteps · * event\n%s",
                disagreements, count, ptqTime / (count * 1e6), qatTime / (count * 1e6), windows);
    }

    private static String describe(SoundModel.Prediction prediction, boolean event) {
        return String.format(Locale.ROOT, "%s (%d%% / %d%%)%s", prediction.label(),
                Math.round(prediction.knockScore() * 100), Math.round(prediction.footstepScore() * 100), event ? " *" : "");
    }
}
