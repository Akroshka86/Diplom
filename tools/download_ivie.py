"""Fetch the controlled-sentence pilot from the Oxford IViE public catalogue."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import urlopen

BASE = "https://www.phon.ox.ac.uk/files/apps/IViE/"
CACHE = Path(__file__).resolve().parents[1] / ".cache/ivie"
NOTICE = "https://www.phon.ox.ac.uk/files/apps/old_IViE/search_trans.html"


def fetch(relative):
    dest = CACHE / relative
    if dest.exists() and dest.stat().st_size:
        return
    for attempt in range(3):
        try:
            with urlopen(BASE + relative, timeout=30) as response:
                body = response.read()
            if not body or b"<html" in body[:200].lower():
                raise ValueError(f"Unexpected content at {relative}")
            if relative.endswith(".wav") and body[:4] != b"RIFF":
                raise ValueError(f"Missing WAV header at {relative}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_suffix(".part")
            pending.write_bytes(body)
            pending.replace(dest)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with urlopen(NOTICE, timeout=30) as response:
        (CACHE / "conditions.html").write_bytes(response.read())
    query = {"labonly": "labonly", "task[1]": "s", "gender[1]": "m", "gender[2]": "f",
             "variety[1]": "Belfast", "variety[3]": "Cambridge", "variety[5]": "Leeds"}
    query.update({f"subtask[{i}]": value for i, value in enumerate("sciqw", 1)})
    with urlopen(BASE + "results.php", data=urlencode(query).encode(), timeout=45) as response:
        catalogue = response.read().decode("latin1")
    links = set(re.findall(r'href="((?:audio|labels)/[\w-]+\.(?:wav|pms))"', catalogue))
    ids = sorted(Path(s).stem for s in links if s.endswith(".wav") and
                 f"labels/{Path(s).stem}.pms" in links)
    if len(ids) != 396:
        raise ValueError(f"Oxford catalogue has changed: found {len(ids)} matched pairs")
    paths = [path for file in ids for path in (f"labels/{file}.pms", f"audio/{file}.wav")]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, _ in enumerate(pool.map(fetch, paths), 1):
            if i % 100 == 0:
                print(i, "of", len(paths), flush=True)
    (CACHE / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(len(ids), "pairs ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tones", action="store_true", help="Fetch the tone tier for previously accepted sentences")
    if parser.parse_args().tones:
        manifest = CACHE.parents[1] / "data/ivie/manifest.json"
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        paths = [f"labels/{key}.tns" for key, value in files.items() if value["rows"]]
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(fetch, paths))
        print(len(paths), "tone tiers ready")
    else:
        main()
