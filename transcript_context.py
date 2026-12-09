"""Features available from a plain English transcript at annotation time."""
from functools import lru_cache
import cmudict

from acoustics import syllable_offsets

GROUPS = (
    "a an the this these that those my mine your yours our ours his her their its",
    "i me you he she him her it we us they them myself yourself himself herself",
    "am is are was were be been being have has had do does did",
    "will would shall should might may must can could",
    "at to of by in on from as with for into about out up off than over through",
    "and or but if when because until while so then",
    "what which how why where who whose when",
    "no not never don't doesn't didn't isn't aren't won't can't",
    "yes no oh well thanks hello hi bye mm really please",
    "one two three four five six seven eight nine ten first last",
)
GROUPS = tuple(set(group.split()) for group in GROUPS)
FUNCTION = set.union(*GROUPS[:7])
PAUSE_TEXT_FIELDS = ('pause_phrase_right', 'pause_sentence_right', 'pause_question', 'pause_comma')
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st"}


def pause_context(context):
    return dict(zip(PAUSE_TEXT_FIELDS, (context['phrase_right'], context['sentence_right'],
                                       context['sentence_question'], context['phrase_comma'])))


@lru_cache(maxsize=1)
def lexicon():
    return cmudict.dict()


@lru_cache(maxsize=None)
def stress_positions(key):
    for phones in lexicon().get(key, []):
        stress = [int(p[-1]) for p in phones if p[-1].isdigit()]
        offsets = syllable_offsets(key, len(stress))
        if offsets:
            return dict(zip(offsets, stress))
    return {}


def word_context(text, words):
    """Derive phrase position and clause type solely from words and punctuation."""
    keys = [w["key"] for w in words]
    marks = []
    for i, w in enumerate(words):
        stop = words[i+1]["offset"] if i+1 < len(words) else len(text)
        gap = text[w["offset"]+len(w["text"]):stop]
        if w["key"] in ABBREVIATIONS:
            gap = gap.replace(".", "", 1)
        marks.append(next((c for c in "?!…,;:." if c in gap), ""))
    contexts = [{} for _ in words]
    for prefix, delimiters in (("sentence", ".!?…"), ("phrase", ".!?,:;…")):
        start = 0
        for end, mark in enumerate(marks):
            if not (mark and mark in delimiters) and end+1 < len(words):
                continue
            content = [j for j in range(start, end+1) if keys[j] not in FUNCTION]
            for i in range(start, end+1):
                row = contexts[i]
                row[prefix+"_left"] = i-start
                row[prefix+"_right"] = end-i
                row[prefix+"_last_content_distance"] = (content[-1]-i) if content else 0
                row[prefix+"_content_after"] = sum(j > i for j in content)
                row[prefix+"_question"] = int(mark == "?")
                row[prefix+"_exclamation"] = int(mark == "!")
                row[prefix+"_comma"] = int(mark == ",")
                row[prefix+"_starts_wh"] = int(keys[start] in GROUPS[6])
            start = end+1
    for i, (w, row) in enumerate(zip(words, contexts, strict=True)):
        row["_word_id"] = i
        row["letters"] = len(w["key"])
        row["capitalized"] = int(w["text"][0].isupper() and row["sentence_left"] > 0)
        for shift, side in ((-1,"prev"), (0,"word"), (1,"next")):
            key = keys[i+shift] if 0 <= i+shift < len(keys) else ""
            for number, group in enumerate(GROUPS):
                row[f"{side}_group_{number}"] = int(key in group)
        window = marks[max(0,i-35):i+36]
        row["questions_nearby"] = window.count("?") / len(window)
        row["commas_nearby"] = window.count(",") / len(window)
        row["stops_nearby"] = sum(c in {".","!","?"} for c in window) / len(window)
    return contexts


def contextualize(row, key, char, context):
    stresses = stress_positions(key)
    return dict(row, **context, lexical_stress=stresses.get(char,-1),
                syllables_in_word=len(stresses), letters_before=char,
                letters_after=len(key)-char, initial_syllable=int(char == 0))
