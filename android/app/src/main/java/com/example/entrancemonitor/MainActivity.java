package com.example.entrancemonitor;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.Spinner;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int REQUEST_MIC = 100;
    private static final int COMPARE_MIC = 101;
    private static final int COMPARISON_SECONDS = 12;
    private static final String[] MODEL_ASSETS = {"entrance_int8.tflite", "entrance_qat_int8.tflite"};
    private static final String[] MODEL_NAMES = {"INT8 · PTQ", "INT8 · QAT"};
    private static final int INK = Color.rgb(237, 244, 251);
    private static final int MUTED = Color.rgb(177, 197, 207);
    private static final int MINT = Color.rgb(97, 227, 179);
    private final ExecutorService listener = Executors.newSingleThreadExecutor();
    private volatile int generation;
    private boolean listening;
    private TextView status;
    private TextView empty;
    private LinearLayout eventList;
    private Button toggle;
    private Button compareButton;
    private Spinner selector;
    private TextView comparison;

    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(Color.rgb(16, 21, 28));
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setPadding(dp(22), dp(28), dp(22), dp(24));
        scroll.setOnApplyWindowInsetsListener((view, insets) -> {
            panel.setPadding(dp(22) + insets.getSystemWindowInsetLeft(),
                    dp(28) + insets.getSystemWindowInsetTop(),
                    dp(22) + insets.getSystemWindowInsetRight(),
                    dp(24) + insets.getSystemWindowInsetBottom());
            return insets.consumeSystemWindowInsets();
        });
        scroll.addView(panel);
        setContentView(scroll);

        status = text("Ready to listen", 15, MINT);
        panel.addView(status);
        TextView title = text("Entrance Monitor", 34, INK);
        title.setTypeface(null, Typeface.BOLD);
        add(panel, title, 10);
        add(panel, text("Listen for door knocks and footsteps using this phone’s microphone.", 16, MUTED), 5);

        add(panel, text("Model for live listening", 15, MUTED), 16);
        selector = new Spinner(this);
        ArrayAdapter<String> models = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, MODEL_NAMES);
        models.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        selector.setAdapter(models);
        selector.setSelection(1);
        add(panel, selector, 4);

        toggle = new Button(this);
        toggle.setAllCaps(false);
        toggle.setTextSize(16);
        toggle.setTextColor(Color.rgb(10, 32, 25));
        toggle.setBackgroundTintList(ColorStateList.valueOf(MINT));
        toggle.setText("Start listening");
        toggle.setOnClickListener(view -> {
            if (listening) stopListening();
            else requestMicrophone(false);
        });
        add(panel, toggle, 12);

        compareButton = new Button(this);
        compareButton.setAllCaps(false);
        compareButton.setText("Compare both models for 12 seconds");
        compareButton.setOnClickListener(view -> requestMicrophone(true));
        add(panel, compareButton, 8);
        comparison = text("", 14, MUTED);
        comparison.setTypeface(Typeface.MONOSPACE);
        add(panel, comparison, 8);

        TextView activity = text("Recent activity", 23, INK);
        activity.setTypeface(null, Typeface.BOLD);
        add(panel, activity, 28);
        empty = text("Detected sounds will appear here.", 15, MUTED);
        add(panel, empty, 12);
        eventList = new LinearLayout(this);
        eventList.setOrientation(LinearLayout.VERTICAL);
        panel.addView(eventList);
    }

    private void requestMicrophone(boolean compare) {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, compare ? COMPARE_MIC : REQUEST_MIC);
            return;
        }
        startListening(compare);
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request != REQUEST_MIC && request != COMPARE_MIC) return;
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            startListening(request == COMPARE_MIC);
        }
        else status.setText("Allow microphone access to listen.");
    }

    private void startListening(boolean compare) {
        if (listening) return;
        int token = ++generation;
        listening = true;
        status.setText("Starting microphone…");
        toggle.setText(compare ? "Cancel comparison" : "Stop listening");
        selector.setEnabled(false);
        compareButton.setEnabled(false);
        if (compare) comparison.setText("");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        int selection = selector.getSelectedItemPosition();
        listener.execute(() -> listen(token, selection, compare));
    }

    private void stopListening() {
        if (!listening) return;
        ++generation;
        listening = false;
        status.setText("Stopped");
        selector.setEnabled(true);
        compareButton.setEnabled(true);
        toggle.setText("Start listening");
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private void listen(int token, int selection, boolean compare) {
        AudioRecord recorder = null;
        int primary = compare ? 0 : selection;
        try (SoundModel model = new SoundModel(getAssets(), MODEL_ASSETS[primary]);
             SoundModel qat = compare ? new SoundModel(getAssets(), MODEL_ASSETS[1]) : null) {
            LogMel logMel = SoundModel.loadLogMel(getAssets());
            float[] features = new float[LogMel.FRAMES * LogMel.MELS];
            if (generation != token) return;
            int minBytes = AudioRecord.getMinBufferSize(
                    LogMel.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            if (minBytes <= 0) throw new IllegalStateException("16 kHz microphone capture is unavailable.");
            AudioFormat format = new AudioFormat.Builder().setSampleRate(LogMel.RATE)
                    .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build();
            recorder = new AudioRecord.Builder().setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                    .setAudioFormat(format).setBufferSizeInBytes(Math.max(minBytes, LogMel.WINDOW * 2)).build();
            if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                throw new IllegalStateException("Could not initialize microphone capture.");
            }
            recorder.startRecording();
            if (recorder.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                throw new IllegalStateException("The microphone did not start.");
            }
            update(token, () -> status.setText(compare ? "Comparing the same microphone audio…"
                    : "Listening · " + MODEL_NAMES[primary]));
            short[] pcm = new short[LogMel.WINDOW];
            int filled = 0;
            int samples = 0;
            EventGate liveGate = new EventGate();
            ModelComparison report = compare ? new ModelComparison() : null;
            while (generation == token) {
                int count = recorder.read(pcm, filled, Math.min(LogMel.STEP, pcm.length - filled),
                        AudioRecord.READ_BLOCKING);
                if (count <= 0) throw new IllegalStateException("Microphone read failed (" + count + ").");
                filled += count;
                samples += count;
                if (filled < pcm.length) continue;
                long audioMillis = samples * 1000L / LogMel.RATE;
                logMel.compute(pcm, features);
                SoundModel.Prediction prediction = model.predict(features);
                if (report != null) {
                    report.add(audioMillis, prediction, qat.predict(features));
                    if (samples >= COMPARISON_SECONDS * LogMel.RATE) {
                        String results = report.format();
                        update(token, () -> {
                            stopListening();
                            status.setText("Comparison complete");
                            comparison.setText(results);
                        });
                        break;
                    }
                } else if (liveGate.accepts(prediction.label(), audioMillis)) {
                    update(token, () -> addEvent(prediction));
                }
                System.arraycopy(pcm, LogMel.STEP, pcm, 0, pcm.length - LogMel.STEP);
                filled = pcm.length - LogMel.STEP;
            }
        } catch (Exception | LinkageError error) {
            android.util.Log.e("EntranceMonitor", "Could not monitor audio", error);
            update(token, () -> {
                stopListening();
                status.setText("Listening unavailable. " + error.getLocalizedMessage());
            });
        } finally {
            if (recorder != null) {
                try {
                    if (recorder.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) recorder.stop();
                } finally {
                    recorder.release();
                }
            }
        }
    }

    private void update(int token, Runnable action) {
        runOnUiThread(() -> {
            if (generation == token) action.run();
        });
    }

    private void addEvent(SoundModel.Prediction event) {
        boolean knock = event.label().equals("door_knock");
        String label = knock ? "Door knock detected" : "Footsteps detected";
        String stamp = android.text.format.DateFormat.getTimeFormat(this).format(new java.util.Date());
        TextView item = text(label + "\n" + stamp + "  ·  " + Math.round(event.confidence() * 100) + "% confidence",
                16, knock ? MINT : INK);
        item.setPadding(dp(14), dp(12), dp(14), dp(12));
        GradientDrawable background = new GradientDrawable();
        background.setColor(Color.rgb(27, 36, 48));
        background.setCornerRadius(dp(12));
        item.setBackground(background);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = dp(8);
        eventList.addView(item, 0, params);
        if (eventList.getChildCount() > 30) eventList.removeViewAt(30);
        empty.setVisibility(View.GONE);
        if (knock) Toast.makeText(this, label, Toast.LENGTH_SHORT).show();
    }

    private TextView text(String content, int size, int color) {
        TextView view = new TextView(this);
        view.setText(content);
        view.setTextColor(color);
        view.setTextSize(size);
        return view;
    }

    private void add(LinearLayout panel, View child, int top) {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = dp(top);
        panel.addView(child, params);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onStop() {
        stopListening();
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        listener.shutdownNow();
        super.onDestroy();
    }
}
