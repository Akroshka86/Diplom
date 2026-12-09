"""Text supplies timing anchors. Only measurements of the audio enter the classifiers."""
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyphen
import soundfile as sf
from pocketsphinx import Decoder
from scipy.signal import correlate, find_peaks, resample_poly

ROOT = Path(__file__).resolve().parent
RATE = 16000
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
SYLLABLE_FEATURES = ("duration", "energy", "pitch", "range", "slope", "voicing",
                     "relative_duration", "relative_energy", "relative_pitch")
PAUSE_FEATURES = ("gap", "duration", "relative_duration", "energy_change", "pitch_change")
PAUSE_CONTEXT_FEATURES = PAUSE_FEATURES + (
    "log_gap", "between_vowels", "quiet_time", "energy_dip", "final_pitch_movement",
    "following_duration", "following_relative_energy",
)

def tokenize(text):
    if re.search(r"\d", text):
        raise ValueError("Spell out numbers as spoken, e.g. 'nineteen fifty'.")
    return [{"text": m.group(), "key": m.group().lower().replace("’", "'"),
             "offset": m.start()} for m in WORD.finditer(text)]


def read_audio(path):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Empty or invalid audio: {path}")
    signal = samples.mean(axis=1)
    if sr != RATE:
        divisor = math.gcd(sr, RATE)
        signal = resample_poly(signal, RATE // divisor, sr // divisor)
    return signal


def align(signal, words, start=0.0, end=None):
    if not words:
        raise ValueError("Transcript contains no English words.")
    decoder = Decoder(lm=None, loglevel="ERROR", frate=100, bestpath=False)
    for row in (ROOT / "data/pronunciations.txt").read_text().splitlines():
        if not row.strip():
            continue
        spelling, phones = row.split(maxsplit=1)
        if not decoder.lookup_word(spelling):
            decoder.add_word(spelling, phones)
    missing = sorted({w["key"] for w in words if not decoder.lookup_word(w["key"])})
    if missing:
        raise ValueError("Add pronunciations to data/pronunciations.txt for: " + ", ".join(missing))
    first = max(0, round(start * RATE))
    last = len(signal) if end is None else min(len(signal), round(end * RATE))
    pcm = (np.clip(signal[first:last], -1, 1) * 32767).astype("<i2").tobytes()
    decoder.set_align_text(" ".join(w["key"] for w in words))
    for phase in range(2):
        if phase:
            decoder.set_alignment()
        decoder.start_utt()
        decoder.process_raw(pcm, full_utt=True)
        decoder.end_utt()
    alignment = decoder.get_alignment()
    if alignment is None:
        raise ValueError("Acoustic alignment failed. Check transcript and audio interval.")
    def bounds(entry):
        return {"start": round(first / RATE + entry.start / 100, 4),
                "end": round(min(last / RATE, first / RATE + (entry.start + entry.duration) / 100), 4)}
    # Native entries are valid only while their iterator is on the current item.
    index = 0
    for entry in alignment:
        if entry.name.startswith(("<", "[")):
            continue
        if index >= len(words) or re.sub(r"\(\d+\)$", "", entry.name) != words[index]["key"]:
            raise ValueError("Incomplete word alignment. Check transcript and audio interval.")
        words[index].update(bounds(entry))
        words[index]["nuclei"] = [dict(phone=p.name, **bounds(p)) for p in entry if p.name in VOWELS]
        index += 1
    if index != len(words):
        raise ValueError("Incomplete word alignment.")
    return words


@lru_cache(maxsize=1)
def spellings():
    chunks = (ROOT / "data/syllables.txt").read_text().split()
    return {s.replace("-", ""): s.split("-") for s in chunks}


@lru_cache(maxsize=1)
def hyphenator():
    return pyphen.Pyphen(lang="en_US", left=1, right=1)


def syllable_offsets(word, count):
    if count == 1:
        return [0]
    for parts in (spellings().get(word, []), hyphenator().inserted(word).split("-")):
        if len(parts) == count and "".join(parts) == word:
            return [sum(map(len, parts[:i])) for i in range(count)]
    return []


def pitch_track(signal):
    # 40 ms frames, 10 ms hop. Prefer the shortest strong autocorrelation peak.
    size, hop = 640, 160
    if len(signal) < size:
        signal = np.pad(signal, (0, size - len(signal)))
    times, freqs, levels = [], [], []
    for pos in range(0, len(signal) - size + 1, hop):
        x = signal[pos:pos + size].astype(float)
        x -= x.mean()
        times.append((pos + size / 2) / RATE)
        levels.append(10 * np.log10(np.mean(x*x) + 1e-12))
        freq = np.nan
        if levels[-1] > -60:
            ac = correlate(x, x, mode="full", method="fft")[size-1:size+247]
            power = np.concatenate(([0.0], np.cumsum(x*x)))
            lags = np.arange(len(ac))
            denom = np.sqrt(np.maximum(power[size-lags] * (power[-1]-power[lags]), 1e-16))
            scores = ac / denom
            peaks = find_peaks(scores)[0]
            peaks = peaks[(peaks >= 36) & (peaks <= 246)]
            if len(peaks):
                strong = peaks[scores[peaks] >= max(0.58, 0.92 * max(scores[peaks]))]
                if len(strong):
                    freq = RATE / strong[0]
        freqs.append(freq)
    return np.array(times), np.array(freqs), np.array(levels)


def extract(signal, words, *, extended=False, contours=False):
    lo = max(0, round((words[0]["start"] - .04)*RATE))
    hi = min(len(signal), round((words[-1]["end"] + .04)*RATE))
    times, hz, energy = pitch_track(signal[lo:hi])
    times += lo / RATE
    voiced = hz[np.isfinite(hz)]
    center = np.median(voiced) if len(voiced) else 150.0
    pitch = 12 * np.log2(hz / center)
    all_syllables = []
    for w in words:
        offsets = syllable_offsets(w["key"], len(w["nuclei"]))
        for i, n in enumerate(w["nuclei"]):
            frames = (times >= n["start"]) & (times < n["end"])
            if not frames.any():
                frames[np.argmin(abs(times - (n["start"] + n["end"])/2))] = True
            f = pitch[frames]
            valid = f[np.isfinite(f)]
            if contours:
                # Time thirds (including unvoiced frames) preserve the order of pitch movement.
                thirds = [part[np.isfinite(part)] for part in np.array_split(f, 3)]
                levels = [float(np.median(part)) if len(part) else None for part in thirds]
                n["early_move"] = levels[1]-levels[0] if None not in levels[:2] else 0.
                n["late_move"] = levels[2]-levels[1] if None not in levels[1:] else 0.
                n["complete_contour"] = int(None not in levels)
            n.update(char=offsets[i] if offsets else None, duration=round(n["end"]-n["start"], 4),
                     energy=float(np.median(energy[frames])), pitch=float(np.median(valid)) if len(valid) else 0.,
                     range=float(np.ptp(valid)) if len(valid) else 0.,
                     slope=float(valid[-1]-valid[0]) if len(valid) else 0.,
                     voicing=len(valid)/len(f))
            all_syllables.append(n)
    for i, n in enumerate(all_syllables):
        local = all_syllables[max(0,i-3):i+4]
        for field in ("duration", "energy", "pitch"):
            values = [s[field] for s in local if field != "pitch" or s["voicing"]]
            n["relative_" + field] = n[field] - float(np.median(values)) if values else 0.
    for left, right in zip(words, words[1:]):
        if not left["nuclei"] or not right["nuclei"]:
            continue
        a, b = left["nuclei"][-1], right["nuclei"][0]
        gap = max(0., right["start"]-left["end"])
        # A forced aligner can assign silence to a consonant. Measure the sound
        # between the aligned vowel nuclei independently of the word boundary.
        between = energy[np.searchsorted(times, a["end"]):np.searchsorted(times, b["start"])]
        reference_level = min(a["energy"], b["energy"])
        level_drop = max(0., reference_level-float(np.percentile(between, 10))) if len(between) else 0.
        left["boundary"] = dict(gap=gap, duration=a["duration"],
                                relative_duration=a["relative_duration"], energy_change=b["energy"]-a["energy"],
                                pitch_change=b["pitch"]-a["pitch"] if a["voicing"] and b["voicing"] else 0.,
                                log_gap=math.log1p(100*gap), between_vowels=max(0., b["start"]-a["end"]),
                                quiet_time=float(np.count_nonzero(between < reference_level-18))*.01,
                                energy_dip=level_drop, final_pitch_movement=a["slope"],
                                following_duration=b["duration"], following_relative_energy=b["relative_energy"])
    if extended:
        from word_features import measure_segment
        measure_segment(words, times, hz, energy)
    if contours:
        # A stepping head extends over successive stressed syllables. Start a new
        # candidate group at an audible inter-word gap, never at a pitch dip alone.
        from prosody_marks import flag_descending_steps
        flag_descending_steps(words)
        for i, n in enumerate(all_syllables):
            for name, idx in (("before", i-1), ("after", i+1)):
                other = all_syllables[idx] if 0 <= idx < len(all_syllables) else None
                n[name+"_gap"] = max(0., (n["start"]-other["end"] if idx<i else other["start"]-n["end"])) if other else 0.
                n[name+"_pitch"] = other["pitch"]-n["pitch"] if other and other["voicing"] and n["voicing"] else 0.
    return words

