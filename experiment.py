"""Build the acoustic training set from page transcriptions and independent ASR anchors."""
import difflib
import csv
import json
import re
from collections import Counter
from html import escape
from urllib.parse import quote

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acoustics import ROOT, RATE, PAUSE_FEATURES, PAUSE_CONTEXT_FEATURES, SYLLABLE_FEATURES, align, extract, read_audio, tokenize

# Chosen by recording number before fitting. Reserve dialogues and one PDF talk.
TEST = {5, 10, 15, 20, 25, 30, 35, 40, 45}
OUT = ROOT / "results"


def read_reference(filename="reference.txt"):
    text = (ROOT / "data" / filename).read_text(encoding="utf-8")
    fields = re.split(r"^\[(\d+)\]\s*\n", text.strip(), flags=re.M)
    return {int(i): page.strip() for i, page in zip(fields[1::2], fields[2::2])}


def parse(page):
    plain, events = [], []
    for c in page:
        if c in "*~|":
            events.append((len(plain), c))
        else:
            plain.append(c)
    text = "".join(plain)
    words = tokenize(text)
    for i, w in enumerate(words):
        after = words[i+1]["offset"] if i+1 < len(words) else len(text)
        w.update(marks={}, pause=False, endline="\n" in text[w["offset"]:after])
    for offset, event in events:
        if event == "|":
            previous = [w for w in words if w["offset"] + len(w["text"]) <= offset]
            previous[-1]["pause"] = True
        else:
            word = next(w for w in words if w["offset"] <= offset < w["offset"] + len(w["text"]))
            word["marks"][offset-word["offset"]] = event
    return text, words


ALIASES = {"mrs":"missus", "mr":"mister", "marvellous":"marvelous", "programs":"programmes"}
NUMBERS = {"400":"four hundred", "10":"ten", "2":"two", "8":"eight", "5":"five"}


def anchors(words, asr):
    candidates = []
    for w in asr:
        raw = w["text"].lower().replace("’", "'")
        raw = NUMBERS.get(raw.strip(".,!?"), raw)
        for part in re.findall(r"[a-z]+(?:'[a-z]+)*|\d+", raw):
            candidates.append((ALIASES.get(part, part), w["start"], w["end"]))
    keys = [ALIASES.get(w["key"], w["key"]) for w in words]
    seq = difflib.SequenceMatcher(None, keys, [w[0] for w in candidates], autojunk=False)
    mapping = {}
    for block in seq.get_matching_blocks():
        for j in range(block.size):
            mapping[block.a+j] = block.b+j
    if len(mapping) < max(2, len(words)*0.45):
        raise ValueError(f"Too few matching ASR anchors: {len(mapping)}/{len(words)}")
    a, b = min(mapping), max(mapping)
    left, right = mapping[a], mapping[b]
    # Include uncertain edge words, but exclude the spoken exercise title where possible.
    start = max(0., candidates[left][1] - .45 - .45*a)
    end = candidates[right][2] + .45 + .45*(len(words)-1-b)
    return candidates, mapping, start, end


def make_record(n, page, after=0.):
    audio = next((ROOT / "Dataset/Dataset").glob(f"{n}_*.mp3"))
    x = read_audio(audio)
    text, words = parse(page)
    asr = json.loads((ROOT / f"data/asr/{n}.json").read_text(encoding="utf-8"))
    asr = [word for word in asr if word["end"] > after]
    candidates, mapping, start, end = anchors(words, asr)
    start = max(start, after)
    try:
        align(x, words, start, end)
    except RuntimeError:
        # ASR timestamps may clip speech at the edges of an excerpt.
        start, end = max(after, start-.35), min(len(x)/RATE, end+.35)
        align(x, words, start, end)
    extract(x, words)
    for i, w in enumerate(words):
        j = mapping.get(i)
        issues = []
        if j is None:
            issues.append("ASR differs")
        else:
            _, s, e = candidates[j]
            w["asr_interval"] = [s,e]
            if abs((s+e-w["start"]-w["end"])/2) > .65:
                issues.append("timing differs")
        w["issues"] = issues
        if w["end"]-w["start"] < .03 or w["end"]-w["start"] > 1.8:
            issues.append("word duration")
        ns = w["nuclei"]
        offsets = {s["char"] for s in ns}
        compatible = bool(ns) and None not in offsets and set(w["marks"]).issubset(offsets)
        w["spelling_aligned"] = compatible
        for s in ns:
            mark = w["marks"].get(s["char"])
            s["label"] = int(mark == "*") if compatible and not issues and mark != "~" else None
        w["pause_label"] = None
    for i, (w, nxt) in enumerate(zip(words, words[1:])):
        if w["issues"] or nxt["issues"] or "boundary" not in w:
            continue
        if mapping[i+1] != mapping[i]+1 or (w["endline"] and not w["pause"]):
            continue
        w["pause_label"] = int(w["pause"])
    return dict(id=n, audio=audio.name, start=start, end=min(end,len(x)/RATE), text=text, words=words)


def rows(records, task):
    items = []
    for r in records:
        for w in r["words"]:
            if task == "stress":
                items.extend((s, s["label"]) for s in w["nuclei"] if s["label"] is not None)
            elif w["pause_label"] is not None:
                items.append((w["boundary"], w["pause_label"]))
    return items


def save(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def additional_pause_records(initial, filename, directory):
    last_end = {r["id"]: r["words"][-1]["end"] for r in initial}
    extra = []
    for n, passages in read_reference(filename).items():
        if n not in last_end:
            raise ValueError(f"Supplemental passage outside the allowed split: {n}")
        for i, passage in enumerate(passages.split("\n\n"), start=1):
            r = make_record(n, passage, after=last_end[n])
            if not rows([r], "pause"):
                raise ValueError(f"No usable boundaries in recording {n}, passage {i}")
            last_end[n] = r["words"][-1]["end"]
            r["annotation_scope"] = "pause_only"
            for word in r["words"]:
                for nucleus in word["nuclei"]:
                    nucleus["label"] = None
            extra.append(r)
            save(f"{directory}/{n}-{i}.json", r)
    return extra


def arrays(records, task, features):
    items = rows(records, task)
    return np.array([[item[f] for f in features] for item, _ in items]), np.array([y for _, y in items])


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))


def event_scores(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tp = int(((pred == 1) & (y == 1)).sum())
    return dict(positive=int(y.sum()), predicted_positive=int(pred.sum()), true_positive=tp,
                false_positive=int(pred.sum())-tp, false_negative=int(y.sum())-tp,
                precision=precision, recall=recall, f1=f1)


def select_pause_model(records):
    groups = np.array([r["id"] for r in records for _ in rows([r], "pause")])
    candidates = []
    best = None
    for features in (PAUSE_FEATURES, PAUSE_CONTEXT_FEATURES):
        x, y = arrays(records, "pause", features)
        # Each scaler and classifier sees only recordings outside its validation fold.
        p = cross_val_predict(classifier(), x, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
        for threshold in (.35, .45, .5, .55, .65, .75):
            scores = event_scores(y, p >= threshold)
            entry = dict(features=features, threshold=threshold, **scores)
            candidates.append(entry)
            if best is None or (entry["f1"], entry["precision"]) > (best["f1"], best["precision"]):
                best = entry
                chosen_probabilities = p
    return best, candidates, chosen_probabilities


def export_listening_sample(records, probabilities, threshold):
    pairs = [(r, left, right) for r in records for left, right in zip(r["words"], r["words"][1:])
             if left["pause_label"] is not None]
    buckets = {}
    for (r, left, right), score in zip(pairs, probabilities, strict=True):
        marked = bool(left["pause_label"])
        if (score >= threshold) == marked:
            continue
        key = (marked, left["boundary"]["gap"] < .005)
        buckets.setdefault(key, []).append((abs(score-threshold), r, left, right))
    sections = []
    for (marked, zero_gap), cases in sorted(buckets.items()):
        title = "Пропущенные метки" if marked else "Лишние метки"
        gap = "нулевой интервал" if zero_gap else "ненулевой интервал"
        sections.append(f"<h2>{title} · {gap}</h2>")
        used = set()
        for _, r, left, right in sorted(cases, key=lambda case: -case[0]):
            n = r["id"]
            if n in used:
                continue
            used.add(n)
            source = next(p for p in (ROOT/"Dataset/Dataset").glob(f"{n}_*") if p.suffix.lower() in {".pdf",".png"})
            start = max(0.,left["start"]-.4)
            end = right["end"]+.4
            sections.append(f'<section><strong>№ {n} · {escape(left["text"])} / {escape(right["text"])}</strong> '
                            f'· стык {left["end"]:.2f} с · <a href="../Dataset/Dataset/{quote(source.name)}">оригинал</a>'
                            f'<audio controls preload="none" src="../Dataset/Dataset/{quote(r["audio"])}#t={start:.2f},{end:.2f}"></audio></section>')
            if len(used) == 3:
                break
    page = ('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка пауз</title>'
            '<style>body{font:17px/1.5 system-ui;max-width:48rem;margin:2rem auto;padding:0 1rem}'
            'audio{display:block;width:100%;margin:.3rem 0 1.2rem}h2{font-size:1.15rem}</style>'
            '<h1>Проверка пауз на слух</h1><p>Косая черта показывает проверяемый стык. '
            'Сверьте с аудио, слышна ли пауза, и с оригиналом, есть ли там отдельный знак. '
            'Интервал измерен между границами слов выравнивателя. В каждой группе выбраны до трёх '
            'уверенных расхождений на разных записях. Прогноз получен без обучения на данной записи.</p>'
            + "".join(sections) + '</html>')
    (OUT/"pause_review.html").write_text(page, encoding="utf-8")


def export_classifier(fitted, features, threshold):
    scale, clf = fitted.steps[0][1], fitted.steps[1][1]
    return dict(features=features, threshold=threshold, mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                coefficients=clf.coef_[0].tolist(), intercept=clf.intercept_[0])


def write_pause_errors(test, pred):
    pairs = [(r, left, right) for r in test for left, right in zip(r["words"], r["words"][1:])
             if left["pause_label"] is not None]
    with (OUT/"pause_errors.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "audio", "left", "right", "left_end_s", "right_start_s", "reference", "prediction"])
        for (r, left, right), guess in zip(pairs, pred, strict=True):
            if left["pause_label"] != guess:
                writer.writerow([r["id"], r["audio"], left["text"], right["text"], left["end"], right["start"],
                                 left["pause_label"], int(guess)])


def run():
    pages = read_reference()
    records = []
    for n, page in pages.items():
        try:
            records.append(make_record(n, page))
        except (ValueError, RuntimeError) as ex:
            raise ValueError(f"Record {n}: {ex}") from ex
    model, metrics = {}, {}
    train = [r for r in records if r["id"] not in TEST]
    test = [r for r in records if r["id"] in TEST]
    extra = additional_pause_records(train, "pause_excerpts.txt", "pause_alignments")
    pause_train = train + extra
    chosen, candidates, development_probabilities = select_pause_model(pause_train)
    export_listening_sample(pause_train, development_probabilities, chosen["threshold"])
    for name, features, group, threshold in (("stress", SYLLABLE_FEATURES, train, .5),
                                             ("pause", chosen["features"], pause_train, chosen["threshold"])):
        x, y = arrays(group, name, features)
        xt, yt = arrays(test, name, features)
        fitted = classifier().fit(x, y)
        pred = fitted.predict_proba(xt)[:, 1] >= threshold
        model[name] = export_classifier(fitted, features, threshold)
        metrics[name] = dict(train=len(y), train_positive=int(y.sum()), test=len(yt), **event_scores(yt, pred))
        if name == "pause":
            write_pause_errors(test, pred)
    x, y = arrays(train, "pause", PAUSE_FEATURES)
    xt, yt = arrays(test, "pause", PAUSE_FEATURES)
    baseline = classifier().fit(x, y)
    original = dict(train=len(y), train_positive=int(y.sum()), test=len(yt),
                    **event_scores(yt, baseline.predict(xt)))
    save("pause_validation.json", dict(method="5-fold GroupKFold by recording, pooled F1, then precision",
                                      train_ids=sorted({r["id"] for r in pause_train}), candidates=candidates,
                                      selected=chosen, original_test=original, updated_test=metrics["pause"]))
    save("model_pause_candidate.json", model)
    model["pause"] = export_classifier(baseline, PAUSE_FEATURES, .5)
    metrics["pause"] = original
    for r in records:
        save(f"alignments/{r['id']}.json", r)
    save("model.json", model)
    save("evaluation.json", dict(train_ids=[r["id"] for r in train], test_ids=sorted(TEST), scores=metrics,
                                 words=sum(len(r["words"]) for r in records),
                                 supplemental_pause_words=sum(len(r["words"]) for r in extra),
                                 supplemental_pause_examples=len(rows(extra, "pause")),
                                 review_reasons=dict(Counter(i for r in records for w in r["words"] for i in w["issues"]))))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run()

