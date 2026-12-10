"""Fetch the curated public dataset as 16 kHz lossless FLAC files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO, StringIO
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import soundfile as sf

from backend.audio import read_audio
from backend.config import DATA, SAMPLE_RATE

ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50"
BACKGROUND = {"clapping", "keyboard_typing", "door_wood_creaks", "clock_tick", "mouse_click", "coughing"}
TARGETS = {"door_wood_knock": "door_knock", "footsteps": "footsteps"}


def fetch(url):
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "entrance-sound-monitor-course-project"})
            with urlopen(request, timeout=25) as response:
                return response.read()
        except (OSError, URLError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--revision", default="master", help="ESC-50 Git ref or commit SHA")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    source = f"{ESC}/{args.revision}"
    data = args.data_dir
    data.mkdir(parents=True, exist_ok=True)
    audio_dir = data / "audio"
    audio_dir.mkdir(exist_ok=True)
    metadata = fetch(f"{source}/meta/esc50.csv")
    rows = list(csv.DictReader(StringIO(metadata.decode("utf-8"))))
    selected = [row for row in rows if row["category"] in BACKGROUND or row["category"] in TARGETS]
    if not selected:
        raise RuntimeError("No expected ESC-50 classes were present in the source metadata.")

    def download(row):
        destination = audio_dir / Path(row["filename"]).with_suffix(".flac").name
        if not destination.exists() or not destination.stat().st_size:
            temporary = destination.with_suffix(".part")
            waveform = read_audio(BytesIO(fetch(f"{source}/audio/{row['filename']}")))
            sf.write(temporary, waveform, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            temporary.replace(destination)
        return {
            "path": destination.relative_to(data).as_posix(),
            "label": TARGETS.get(row["category"], "background"),
            "category": row["category"],
            "fold": row["fold"],
            "source_id": row["src_file"],
            "source_url": f"https://freesound.org/s/{row['src_file']}/",
            "original_filename": row["filename"],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        manifest = []
        for clip in pool.map(download, selected):
            manifest.append(clip)
            if len(manifest) % 40 == 0:
                print(f"Prepared {len(manifest)}/{len(selected)} clips", flush=True)

    with (data / "manifest.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (data / "esc50-LICENSE.txt").write_bytes(fetch(f"{source}/LICENSE"))
    (data / "esc50-source.txt").write_text(
        f"{source}/meta/esc50.csv\n{source}/LICENSE\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
