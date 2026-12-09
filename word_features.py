"""Word and boundary measurements shared by corpus preparation and inference."""
from collections import defaultdict

import numpy as np


LOCAL_FIELDS = ("word_duration", "word_energy", "word_pitch_span", "word_pitch_move",
                "word_voicing", "local_nucleus_length", "local_level", "local_pitch", "local_move")
ROLE_FIELDS = ("role_pitch_position", "role_pitch_move", "role_level", "role_nucleus_length")
WORD_FIELDS = LOCAL_FIELDS + ROLE_FIELDS
BOUNDARY_FIELDS = ("longest_quiet", "preceding_lengthening", "restart_pitch", "speaker_change")


def median(values):
    return float(np.median(values)) if len(values) else None


def difference(value, reference):
    return None if value is None or reference is None else value-reference


def longest_quiet(mask):
    # Each decision represents one 10-ms hop, as in the original quiet_time.
    edges = np.diff(np.r_[False, mask, False].astype(int))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(max(runs, default=0)) * .01


def measure_segment(words, times, hz, energy):
    nuclei = [n for w in words for n in w["nuclei"]]
    for idx, n in enumerate(nuclei):
        n["_order"] = idx
        i, j = np.searchsorted(times, (n["start"], n["end"]))
        valid = hz[i:j][np.isfinite(hz[i:j])]
        pitch = 12*np.log2(valid)
        n["absolute_st"] = median(pitch)
        n["onset_st"] = median(pitch[:3])
        n["offset_st"] = median(pitch[-3:])
    index = 0
    for w in words:
        ns = w["nuclei"]
        left = nuclei[max(0, index-3):index]
        index += len(ns)
        near = left + nuclei[index:index+3]
        i, j = np.searchsorted(times, (w["start"], w["end"]))
        frames = hz[i:j]
        valid = 12*np.log2(frames[np.isfinite(frames)])
        pitch = median(valid)
        edge_frames = min(3, len(valid)//2)
        move = difference(median(valid[-edge_frames:]), median(valid[:edge_frames])) if edge_frames else None
        level = median(energy[i:j])
        length = median([n["duration"] for n in ns])
        w["absolute_st"] = pitch
        w["nucleus_length"] = length
        w["measurements"] = dict(word_duration=w["end"]-w["start"], word_energy=level,
            word_pitch_span=float(np.ptp(valid)) if len(valid) >= 2 else None, word_pitch_move=move,
            word_voicing=len(valid)/len(frames) if len(frames) else None,
            local_nucleus_length=difference(length, median([n["duration"] for n in near])),
            local_level=difference(level, median([n["energy"] for n in near])),
            local_pitch=difference(pitch, median([n["absolute_st"] for n in near if n["absolute_st"] is not None])),
            local_move=difference(move, median([n["slope"] for n in near if n["voicing"] > 0])))
    for left, right in zip(words, words[1:]):
        if "boundary" not in left:
            continue
        a, b = left["nuclei"][-1], right["nuclei"][0]
        i, j = np.searchsorted(times, (a["end"], b["start"]))
        # Compare with preceding nuclei in the same segment, excluding the target.
        a_index = a["_order"]
        prev = nuclei[max(0, a_index-3):a_index]
        left["boundary"].update(longest_quiet=longest_quiet(energy[i:j] < min(a["energy"],b["energy"])-18),
            preceding_lengthening=difference(a["duration"], median([n["duration"] for n in prev])),
            restart_pitch=difference(b["onset_st"], a["offset_st"]), speaker_change=None)
        if left.get("role_id") and right.get("role_id") and not right.get("gap_before"):
            left["boundary"]["speaker_change"] = int(left["role_id"] != right["role_id"])


def apply_role_profiles(words):
    """Pool within the caller's recording, excluding all nuclei of the current word."""
    refs = defaultdict(list)
    for w in words:
        if w.get("role_id") and not w.get("issues"):
            refs[w["role_id"]].extend((w, n) for n in w["nuclei"]
                if n["voicing"] >= .5 and n["absolute_st"] is not None)
    for w in words:
        values = w["measurements"]
        others = [n for other, n in refs.get(w.get("role_id"), []) if other is not w]
        values.update(dict.fromkeys(ROLE_FIELDS))
        if len(others) >= 5:
            lo, mid, hi = np.percentile([n["absolute_st"] for n in others], (10, 50, 90))
            if hi-lo >= 1:
                if w["absolute_st"] is not None:
                    values["role_pitch_position"] = float((w["absolute_st"]-mid)/(hi-lo))
                if values["word_pitch_move"] is not None:
                    values["role_pitch_move"] = float(values["word_pitch_move"]/(hi-lo))
            values["role_level"] = difference(values["word_energy"], median([n["energy"] for n in others]))
            values["role_nucleus_length"] = difference(w["nucleus_length"], median([n["duration"] for n in others]))
        for n in w["nuclei"]:
            n.update(values)
