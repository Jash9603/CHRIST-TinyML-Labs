package com.example.entrancemonitor;

import java.util.HashMap;
import java.util.Map;

final class EventGate {
    private static final long COOLDOWN_MS = 2000;
    private final Map<String, Long> lastAlerts = new HashMap<>();
    private String previous = "background";

    boolean accepts(String label, long audioMillis) {
        boolean changed = !label.equals(previous);
        previous = label;
        if (label.equals("background") || !changed
                || audioMillis - lastAlerts.getOrDefault(label, -COOLDOWN_MS) < COOLDOWN_MS) {
            return false;
        }
        lastAlerts.put(label, audioMillis);
        return true;
    }
}
