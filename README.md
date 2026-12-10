# Entrance Monitor

Entrance Monitor detects **door knocks**, **footsteps**, and **other sounds**. The Streamlit app analyzes a recording or upload. The Android app listens in the foreground and runs either INT8 model on the phone. A knock produces an in-app alert and an activity entry. Footsteps produce an activity entry.

## What’s included

| Area | Files |
| --- | --- |
| Data | `data/audio/` holds 320 curated 16 kHz mono ESC-50 recordings after the dataset download. `data/manifest.csv` contains labels, splits, and source URLs. `data/samples/` has three short demo recordings. |
| Python backend | `backend/audio.py` cleans and resamples audio. `backend/train.py` trains, evaluates, quantizes, and exports the model. `backend/classifier.py` runs inference from the Python app. |
| Frontends | `app.py` is the mobile-friendly Streamlit app. `android/` contains the native Android project for offline monitoring. |
| Model | `artifacts/entrance_float.tflite`, `artifacts/entrance_int8.tflite` (PTQ), `artifacts/entrance_qat_int8.tflite` (QAT), `artifacts/entrance_model.h`, and `artifacts/metrics.json`. |

## Run the browser demo

Open a terminal at the root of this Git checkout.

**Windows PowerShell** with Python 3.11 installed

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux** with Python 3.11 installed

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open `http://localhost:8501`. Pick a sample and select **Analyze sound**. You can also upload audio up to five minutes or use **Record**. The project includes already-trained models.

### Open it on an Android phone or iPhone

**Same Wi-Fi.** Run Streamlit with `--server.address 0.0.0.0` appended to the launch command. Find your computer’s Wi-Fi IPv4 address with `ipconfig` on Windows, then open `http://<computer-ip>:8501` on your phone. For example, `http://192.168.1.20:8501`. If Windows Firewall prompts for access, use the private-network option. Choose **Sample clip** or **Upload** over a regular HTTP connection.

**Hosted browser demo with microphone access.** Put the project in a GitHub repository, including `app.py`, `backend/`, `requirements.txt`, `.streamlit/`, `artifacts/model.json`, `artifacts/entrance_int8.tflite` and `data/samples/`. Preserve the dataset attribution files if you include demo recordings. In Streamlit Community Cloud select that repository, set the main file to `app.py`, and choose Python 3.11 in **Advanced settings**. Open the resulting HTTPS link on your phone and grant microphone access. Streamlit sends the audio to the Python process for analysis. [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Streamlit HTTPS](https://docs.streamlit.io/develop/concepts/configuration/https-support)

## Use the model on an Android phone, offline

The packaged APK requires Android 8.0 (API 26) or later and a 64-bit Android system (ARM64 or x86-64). It operates while the app is visible, keeps recent events in memory, and processes microphone samples on the phone.

Download the `entrance-monitor-debug` artifact from the GitHub Actions run, extract its APK, and open the APK from Files on your phone. Android may ask you to allow that installation source. If you already use ADB, run `adb install -r app-debug.apk` from the folder containing the APK. Open the app and tap **Start listening**.

To build or edit the Android app from source:

1. Open the project’s `android/` folder in a current Android Studio release. Use JDK 21 or a compatible JDK 21 bundled with Android Studio and let Gradle sync. Install Android SDK Platform 35 and Android SDK Build-Tools 36.0.0 if prompted.
2. On the phone, enable Developer options and USB debugging, connect it by USB, and accept the debugging prompt.
3. Choose the phone in Android Studio and press **Run**. Open **Entrance Monitor**, tap **Start listening**, and grant microphone permission.
4. Set the phone near the entrance. Walk, knock on the door, then try a clap or table tap. Try airplane mode to check the offline path.
5. To create a shareable debug APK, run `.\gradlew.bat assembleDebug` in `android/` on Windows or `bash gradlew assembleDebug` on macOS/Linux. The APK is written to `android/app/build/outputs/apk/debug/app-debug.apk`. If you already have an APK and ADB, use `adb install -r path/to/entrance-monitor-debug.apk`.

Select **INT8 · PTQ** or **INT8 · QAT** before starting live listening. The app starts with QAT selected because it produced fewer false knock alerts in the simulated noise test. Tap **Compare both models for 12 seconds** to feed the same microphone windows and log-mel features to both models. The report shows each window's end time, decision, knock and footstep scores, whether the alert rules would emit an event (`*`), and mean interpreter time. The report is kept in memory, and raw audio is not saved.

Both full-INT8 models, the per-class confidence settings shared by both models, and the mel filter bank are generated together in `android/app/src/main/assets/`. Build again after retraining. The `.h` contains the PTQ model bytes for the course’s C/C++ step. A microcontroller would also need the same log-mel preprocessing, an inference runtime, and enough memory. [Run Android apps on a device](https://developer.android.com/studio/run/device) · [LiteRT for Android](https://developers.google.com/edge/litert/android) · [C-array export](https://developers.google.com/edge/litert/microcontrollers/build_convert)

## Retrain and evaluate

After activating the virtual environment, run the following from the project root. On Windows you can also replace each `python` with `.\.venv\Scripts\python.exe`.

```bash
python -m pip install -r requirements-training.txt
python -m backend.train
```

If you need to recover the recordings, run `python -m backend.download_data`. To fetch the exact dataset revision supplied with the project, use the commit SHA in `data/esc50-source.txt` with `--revision`.

The pipeline resamples to 16 kHz mono, uses two-second windows, creates 32-band log-mel features, and fits a 70,971-parameter CNN. Training uses public folds 1–3 and varies event timing, audio level, background overlap, and simulated room reflections using material from that split. Fold 4 tunes the sound-level and transient-count rules. Fold 5 is held out. Full-integer calibration uses training windows. For QAT, the script fine-tunes a copy of the trained CNN with simulated quantization and then exports it as full INT8. Both models default to **85% for door knocks** and **75% for footsteps**. If the top prediction falls below its class cutoff, the app treats that window as background. Android requires two consecutive qualifying footstep windows before logging a footstep event. Training accepts `--knock-threshold` and `--footstep-threshold` to set the cutoffs independently. The report lists macro-F1, knock recall, false knock clips, confusion matrices, and the model sizes.

### Add recordings from your own entrance

1. Record short, labeled clips from a few people at different distances and on different surfaces. Include quiet recordings and hard negatives such as claps, table taps, door closing, and ordinary indoor noise.
2. Put the files in `data/local/` and copy `data/local_manifest.example.csv` to `data/local_manifest.csv`. Use paths relative to that CSV. Assign each recording session to one split. Reserve an entire entrance for the test split where possible.
3. Run `python -m backend.train --local-manifest data/local_manifest.csv`. Rebuild Android to use the new model assets.
4. Record a separate continuous session of up to five minutes. Mark each real event’s time range using the columns in `data/session_annotations.example.csv`. Run `python -m backend.evaluate_session your-session.wav your-annotations.csv --model both --android-alerts` to compare event recall and unmatched alerts per monitored hour using the Android alert rules on both models. Collect multiple sessions for a more representative estimate.

### Results for the packaged models

See `artifacts/metrics.json` for the clip benchmark. The INT8 files are about 80 KiB each. To reproduce the simulated monitoring test, run the following after downloading the pinned dataset:

```bash
python -m backend.evaluate_noise
```

| Simulated session | PTQ knock recall | QAT knock recall |
| --- | ---: | ---: |
| Quiet | 8/8 | 8/8 |
| Events 10 dB above background | 7/8 | 6/8 |
| Equal levels with simulated room effects | 5/8 | 3/8 |
| Total across the three mixes | 20/24 | 17/24 |

The three mixes reuse the same eight held-out knock recordings and eight footstep recordings. In the separate four-minute background-only session, PTQ produced five knock alerts and one footstep alert. QAT produced zero knock alerts and three footstep alerts. Footstep recall at +10 dB was 2/8 for PTQ and 3/8 for QAT.

To measure real monitoring performance, annotate continuous sessions at your entrance. Keep those sessions out of training and validation. The session evaluator approximates Android’s alert logic using the provided audio; running the app also exercises the phone’s microphone.

## Git and Android builds

The Entrance Monitor workflow checks both bundled models and builds a debug APK on every push and pull request. Open the workflow run in GitHub Actions and download the `entrance-monitor-debug` artifact. After retraining, commit the regenerated files in `artifacts/` and `android/app/src/main/assets/` together. Use the pinned dataset revision in `data/esc50-source.txt` to recover the training audio. Keep your own recordings in the ignored `data/local/` directory.

## Audio attribution

The packaged recordings come from ESC-50 by Karol J. Piczak and the Freesound contributors. The curated copy converts the selected source WAVs to mono 16 kHz FLAC. The training data and demos are for noncommercial educational use under the ESC-50 collection terms. Source URLs and original names are in the manifests. [ESC-50 dataset](https://github.com/karolpiczak/ESC-50) · [License and individual credits](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE)
