package com.example.entrancemonitor;

import android.content.res.AssetManager;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

final class SoundModel implements AutoCloseable {
    static final class Prediction {
        private final String label;
        private final float confidence;
        private final float knockScore;
        private final float footstepScore;
        private final long inferenceNanos;

        Prediction(String label, float confidence, float knockScore, float footstepScore, long inferenceNanos) {
            this.label = label;
            this.confidence = confidence;
            this.knockScore = knockScore;
            this.footstepScore = footstepScore;
            this.inferenceNanos = inferenceNanos;
        }

        String label() { return label; }
        float confidence() { return confidence; }
        float knockScore() { return knockScore; }
        float footstepScore() { return footstepScore; }
        long inferenceNanos() { return inferenceNanos; }
    }

    private static final String[] LABELS = {"background", "door_knock", "footsteps"};
    private final Interpreter interpreter;
    private final float[] thresholds = new float[LABELS.length];
    private final Tensor.QuantizationParams inputQuantization;
    private final Tensor.QuantizationParams outputQuantization;
    private final ByteBuffer input = ByteBuffer.allocateDirect(LogMel.FRAMES * LogMel.MELS).order(ByteOrder.nativeOrder());
    private final ByteBuffer output = ByteBuffer.allocateDirect(LABELS.length).order(ByteOrder.nativeOrder());

    SoundModel(AssetManager assets, String modelAsset) throws IOException, JSONException {
        JSONObject config = new JSONObject(new String(
                readAsset(assets, "model.json"), StandardCharsets.UTF_8));
        JSONArray labels = config.getJSONArray("labels");
        if (labels.length() != LABELS.length) {
            throw new IOException("Model label count does not match the application.");
        }
        for (int i = 0; i < LABELS.length; i++) {
            if (!LABELS[i].equals(labels.getString(i))) {
                throw new IOException("Model label order does not match the application.");
            }
        }
        JSONObject classThresholds = config.optJSONObject("confidence_thresholds");
        for (int i = 1; i < LABELS.length; i++) {
            double threshold = classThresholds == null
                    ? config.getDouble("confidence") : classThresholds.getDouble(LABELS[i]);
            if (!(threshold >= 0 && threshold <= 1)) {
                throw new IOException("Confidence thresholds must be between 0 and 1.");
            }
            thresholds[i] = (float) threshold;
        }
        if (config.getInt("sample_rate") != LogMel.RATE || config.getInt("window_samples") != LogMel.WINDOW) {
            throw new IOException("Model audio settings do not match the application.");
        }

        byte[] bytes = readAsset(assets, modelAsset);
        ByteBuffer model = ByteBuffer.allocateDirect(bytes.length).order(ByteOrder.nativeOrder());
        model.put(bytes).rewind();
        interpreter = new Interpreter(model, new Interpreter.Options().setNumThreads(2));
        Tensor inputTensor = interpreter.getInputTensor(0);
        Tensor outputTensor = interpreter.getOutputTensor(0);
        if (inputTensor.dataType() != DataType.INT8 || outputTensor.dataType() != DataType.INT8
                || !Arrays.equals(inputTensor.shape(), new int[]{1, LogMel.FRAMES, LogMel.MELS, 1})
                || !Arrays.equals(outputTensor.shape(), new int[]{1, LABELS.length})) {
            interpreter.close();
            throw new IOException("Expected an INT8 model with the exported input and output shapes.");
        }
        inputQuantization = inputTensor.quantizationParams();
        outputQuantization = outputTensor.quantizationParams();
    }

    static LogMel loadLogMel(AssetManager assets) throws IOException {
        byte[] bankBytes = readAsset(assets, "mel_bank.bin");
        float[] bank = new float[bankBytes.length / Float.BYTES];
        ByteBuffer.wrap(bankBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(bank);
        return new LogMel(bank);
    }

    Prediction predict(float[] features) {
        input.clear();
        for (float feature : features) {
            int value = Math.round(feature / inputQuantization.getScale() + inputQuantization.getZeroPoint());
            input.put((byte) Math.max(-128, Math.min(127, value)));
        }
        input.rewind();
        output.clear();
        long start = System.nanoTime();
        interpreter.run(input, output);
        long elapsed = System.nanoTime() - start;
        int best = 0;
        for (int i = 1; i < LABELS.length; i++) {
            if (output.get(i) > output.get(best)) {
                best = i;
            }
        }
        float probability = score(best);
        return new Prediction(LABELS[probability >= thresholds[best] ? best : 0],
                probability, score(1), score(2), elapsed);
    }

    private float score(int label) {
        return (output.get(label) - outputQuantization.getZeroPoint()) * outputQuantization.getScale();
    }

    private static byte[] readAsset(AssetManager assets, String name) throws IOException {
        try (InputStream stream = assets.open(name); ByteArrayOutputStream bytes = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int count;
            while ((count = stream.read(buffer)) != -1) {
                bytes.write(buffer, 0, count);
            }
            return bytes.toByteArray();
        }
    }

    @Override
    public void close() {
        interpreter.close();
    }
}
