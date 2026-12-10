"""Score PTQ and QAT detections against time ranges in a continuous held-out clip."""
import argparse
import csv
import json
from pathlib import Path

from backend.audio import read_audio
from backend.classifier import Classifier, Event, pick_label
from backend.config import LABELS, MAX_SECONDS, SAMPLE_RATE, WINDOW_SAMPLES

EVENT_LABELS = LABELS[1:]
MODELS = {"ptq": "entrance_int8.tflite", "qat": "entrance_qat_int8.tflite"}


def load_annotations(path, duration):
    annotations = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            start, end = float(row["start_seconds"]), float(row["end_seconds"])
            if row["label"] not in EVENT_LABELS or not 0 <= start < end <= duration + 0.01:
                raise ValueError(f"Invalid annotation: {row}")
            annotations.append(Event(row["label"], start, end, 1))
    return annotations


def count_matches(expected, detected):
    pairs = []
    for left, truth in enumerate(expected):
        for right, event in enumerate(detected):
            overlap = min(truth.end, event.end) - max(truth.start, event.start)
            if truth.label == event.label and overlap > 0:
                pairs.append((overlap, left, right))
    seen_truth, seen_predictions = set(), set()
    for _, left, right in sorted(pairs, reverse=True):
        if left not in seen_truth and right not in seen_predictions:
            seen_truth.add(left)
            seen_predictions.add(right)
    return len(seen_truth)


def android_events(classifier, samples):
    """Apply Android's consecutive-window and cooldown rules on the sample clock."""
    events = []
    previous = 0
    consecutive = 0
    last_alert = {}
    for start, scores in classifier.score_windows(samples, live=True):
        index = pick_label(scores, classifier.thresholds)
        consecutive = 1 if index != previous else consecutive + 1
        previous = index
        required = 2 if LABELS[index] == "footsteps" else 1
        if index == 0 or consecutive != required or start - last_alert.get(index, -WINDOW_SAMPLES) < WINDOW_SAMPLES:
            continue
        last_alert[index] = start
        events.append(Event(LABELS[index], start / SAMPLE_RATE,
                            (start + WINDOW_SAMPLES) / SAMPLE_RATE, float(scores[index])))
    return events


def summarize(duration, truth, events):
    summary = {"duration_seconds": round(duration, 3)}
    for label in EVENT_LABELS:
        expected = [item for item in truth if item.label == label]
        predicted = [item for item in events if item.label == label]
        matches = count_matches(expected, predicted)
        summary[label] = {
            "annotated_events": len(expected),
            "detected_events": len(predicted),
            "matched_events": matches,
            "recall": matches / len(expected) if expected else None,
            "false_events_per_monitored_hour": round((len(predicted) - matches) * 3600 / duration, 2),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--model", choices=(*MODELS, "both"), default="ptq")
    parser.add_argument("--android-alerts", action="store_true",
                        help="Use Android's full windows, event confirmation and cooldown")
    args = parser.parse_args()
    samples = read_audio(args.audio, max_seconds=MAX_SECONDS)
    duration = len(samples) / SAMPLE_RATE
    truth = load_annotations(args.annotations, duration)
    report = {}
    for name in MODELS if args.model == "both" else (args.model,):
        classifier = Classifier(model_name=MODELS[name])
        if args.android_alerts:
            events = android_events(classifier, samples)
        else:
            _, events = classifier.analyze_samples(samples)
        report[name] = summarize(duration, truth, events)
    print(json.dumps(report if args.model == "both" else report[args.model], indent=2))


if __name__ == "__main__":
    main()
