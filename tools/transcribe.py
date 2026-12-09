"""Independent local ASR. Keep timestamps so disagreements can be inspected."""
import argparse
import json
from pathlib import Path

from faster_whisper import WhisperModel

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=".cache/asr-base-en")
    parser.add_argument("--folder", type=Path, default=Path("Dataset/Dataset"))
    parser.add_argument("--out", type=Path, default=Path("data/asr"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=4)
    files = sorted(args.folder.glob("*.mp3"), key=lambda f: (int(f.stem.split("_")[0]) not in (1,37,42), int(f.stem.split("_")[0])))
    for path in files:
        dest = args.out / (path.stem.split("_")[0] + ".json")
        if dest.exists():
            continue
        segments, _ = model.transcribe(str(path), language="en", word_timestamps=True,
                                       beam_size=3, condition_on_previous_text=False)
        words = [{"text": w.word.strip(), "start": w.start, "end": w.end}
                 for segment in segments for w in segment.words]
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dest)
        print(path.name, len(words), flush=True)

