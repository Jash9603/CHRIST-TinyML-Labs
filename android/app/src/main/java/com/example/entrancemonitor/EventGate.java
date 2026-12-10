package com.example.entrancemonitor;

import java.util.HashMap;
import java.util.Map;

final class EventGate {
    private static final long COOLDOWN_MS = 2000;
    private final Map<String, Long> lastAlerts = new HashMap<>();
    private int consecutive;
    private String previous = "background";

    boolean accepts(String label, long audioMillis) {
        int required = label.equals("footsteps") ? 2 : 1;
        consecutive = label.equals(previous) ? Math.min(consecutive + 1, required + 1) : 1;
        previous = label;
        if (label.equals("background") || consecutive != required
                || audioMillis - lastAlerts.getOrDefault(label, -COOLDOWN_MS) < COOLDOWN_MS) {
            return false;
        }
        lastAlerts.put(label, audioMillis);
        return true;
    }
}
