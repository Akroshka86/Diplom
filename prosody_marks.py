"""Normalized, unambiguous text notation for the phonetic source pages."""
from acoustics import SYLLABLE_FEATURES

FEATURES = SYLLABLE_FEATURES + ("early_move", "late_move", "complete_contour",
                                "before_gap", "after_gap", "before_pitch", "after_pitch")
MARKS = {
    "S": "ˈ", "H": "ˌ", "FR": "∨", "RF": "∧", "LV": ">",
    "SL": "ﻻ", "SC": "⤻", "UP": "↑", "PRE": "⁻", "DESC": "↘",
    "ASC": "↗", "ASC+SL": "↗ﻻ", "P1": "¦", "P2": "|", "P3": "||", "none": "",
}
for prefix, glyph in (("F", "\\"), ("R", "/"), ("A", "→")):
    for level, suffix in (("L", "ₗ"), ("M", "ₘ"), ("H", "ₕ")):
        MARKS[prefix + level] = glyph + suffix

REGISTERED = {f+l for f in "FRA" for l in "LMH"}
REGISTER_FEATURES = FEATURES + ("is_fall", "is_rise")
LEGEND = ("ˈ ударение · ˌ полуударение · \\ падение · / подъём · ∨ падение–подъём · "
          "∧ подъём–падение · > ровный тон · → ровная шкала · ₗ низкий, ₘ средний, ₕ высокий регистр · "
          "ﻻ скользящая шкала · ⤻ скандентная шкала · ↗ восходящая шкала · ↘ ступенчатое снижение (правило) · ↑ случайный подъём · "
          "⁻ высокий предтакт · ¦ короткая, | средняя, || долгая пауза")


def flag_descending_steps(words):
    """Conservative fallback for the separate descending arrow absent from training labels."""
    candidates = []
    previous_end = None
    for w in words:
        if previous_end is not None and w["start"]-previous_end >= .20:
            candidates.clear()
        previous_end = w["end"]
        for n in w["nuclei"]:
            n["descending_steps"] = False
            if len(candidates) >= 3 or n["voicing"] < .6 or n["relative_energy"] < 0:
                continue
            if n["duration"] < .06 or n["relative_duration"] < 0:
                continue
            candidates.append(n)
            if len(candidates) == 3:
                a, b, c = candidates
                a["descending_steps"] = (a["pitch"]-b["pitch"] >= 1 and b["pitch"]-c["pitch"] >= 1
                                         and a["pitch"]-c["pitch"] >= 3 and c["end"]-a["start"] <= 2)


def choose(head, row):
    features = [(row[f]-m)/s for f,m,s in zip(head["features"], head["mean"], head["scale"], strict=True)]
    scores = [bias + sum(w*x for w,x in zip(weights, features, strict=True))
              for weights, bias in zip(head["coef"], head["intercept"], strict=True)]
    if len(scores) == 1:  # scikit-learn binary decision function
        return head["classes"][int(scores[0] > 0)]
    return head["classes"][max(range(len(scores)), key=scores.__getitem__)]


def syllable_mark(heads, row):
    if choose(heads["presence"], row) == "none":
        return "none"
    family = choose(heads["syllable"], row)
    if family == "S" and row["descending_steps"]:
        return "DESC"
    if family in ("F", "R", "A"):
        return family + choose(heads["register"], register_row(row, family))
    return family


def register_row(row, family):
    return dict(row, is_fall=int(family=="F"), is_rise=int(family=="R"))
