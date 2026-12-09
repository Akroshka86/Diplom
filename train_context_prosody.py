"""Compare corpus extension, transcript context and sequence decoding on fixed recording folds."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import groupby, product
import json

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

from acoustics import tokenize
from build_extensions import EXT, RECOVERED
from build_ivie_tones import TONES
from build_rich_examples import DEST, decode as plain_text
from compare_prosody import MODEL, evaluate, exact_f1, fit_head
from experiment import OUT, TEST, read_reference, save
from prosody_classifier import FIELDS, matrix
from sequence_prosody import decode, transition_scores
from transcript_context import contextualize, word_context


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def populate_context(rows, *, pauses=False):
    pages = {}
    for filename in ("rich_dialogues.txt","rich_pdf_reference.txt","rich_remaining.txt"):
        pages.update(read_reference(filename))
    for n, tail in read_reference("rich_extensions.txt").items():
        pages[n] += "\n\n"+tail
    keyed = {}
    for n,page in pages.items():
        chunks = [plain_text(p)[0] for p in page.split("\n\n")]
        text = "\n".join(chunks)
        words = tokenize(text)
        ctx = word_context(text, words)
        index = 0
        for part, chunk in enumerate(chunks, 1):
            for j, _ in enumerate(tokenize(chunk)):
                keyed[n,part,j] = words[index],ctx[index]
                index += 1
    for r in rows:
        if pauses and r['task']=='pause':
            from transcript_context import pause_context
            r['features'].update(pause_context(keyed[r['record'],r['passage'],r['word']][1]))
        if r["task"] == "syllable":
            w, ctx = keyed[r["record"],r["passage"],r["word"]]
            if w["text"] != r["text"]:
                raise ValueError(f'Text alignment changed for {r["record"]}, {r["text"]}')
            r["features"] = contextualize(r["features"], w["key"], r["char"], ctx)


def acoustic_fit(base, rows):
    model = deepcopy(base)
    for task in FIELDS:
        data = [r for r in rows if r["task"] == task and r["target"] is not None]
        head = base["tasks"][task]
        est = head["presence"].steps[-1][1]
        fitted = fit_head(est, matrix(task,[r["features"] for r in data]), np.array([r["target"] for r in data]))
        fitted["threshold"] = head["threshold"]
        model["tasks"][task] = fitted
    return model


def sequences(rows):
    return [list(values) for _,values in groupby(rows, key=lambda r:r["record"])]


def train_sequence(est, rows, auxiliary, fields):
    data = rows+auxiliary
    clf = clone(est).fit(matrix("syllable",[r["features"] for r in data],fields),
                         [r["target"] for r in data])
    return clf, transition_scores(clf.classes_, sequences(rows))


def validate(est, rows, auxiliary, fields, folds, diagnostics=None):
    grid = list(product((0.,.35,.7), (.45,.7,1.)))
    predictions = defaultdict(list)
    gold = []
    ordered = []
    for fold in folds:
        train = [r for r in rows if r["record"] not in fold]
        held = [r for r in rows if r["record"] in fold]
        clf, transitions = train_sequence(est,train,auxiliary,fields)
        for seq in sequences(held):
            features = [r["features"] for r in seq]
            probs = clf.predict_proba(matrix("syllable",features,fields))
            logp = np.log(np.maximum(probs,1e-8))
            gold.extend(r["target"] for r in seq)
            if diagnostics is not None:
                ordered.extend(seq)
            for weight, scale in grid:
                predictions[weight,scale].extend(decode(logp,features,clf.classes_,transitions,weight,scale))
    results = [dict(weight=w,none_scale=s,f1=exact_f1(gold,p)) for (w,s),p in predictions.items()]
    if diagnostics is not None:
        best = max(results,key=lambda t:t['f1'])
        diagnostics.update(rows=ordered,predicted=predictions[best['weight'],best['none_scale']])
    return results


def main():
    rows = read_rows(DEST)
    original = json.loads((OUT/"comparison_prosody.json").read_text(encoding="utf-8"))
    if original["dataset_sha256"] != sha256(DEST.read_bytes()).hexdigest():
        raise ValueError("Reference data changed")
    extensions = read_rows(EXT) + read_rows(RECOVERED)
    if {r["record"] for r in extensions} & TEST:
        raise ValueError("Unexpected held-out extension")
    unique = {(r["record"],r["passage"],r["word"],r.get("char"),r["task"]) for r in rows+extensions}
    if len(unique) != len(rows)+len(extensions):
        raise ValueError("Duplicate training position")
    orig_train = Counter(r["target"] for r in rows if r["record"] not in TEST and r["task"]=="syllable")
    rows += extensions
    populate_context(rows)
    rows.sort(key=lambda r:(r["record"],r["passage"],r["word"],r.get("char",-1)))
    train = [r for r in rows if r["record"] not in TEST]
    test = [r for r in rows if r["record"] in TEST]
    syl = [r for r in train if r["task"]=="syllable"]
    aux = read_rows(TONES)
    fields = sorted(set(syl[0]["features"])-{"descending_steps","_word_id"})
    designs = {
        "forest": RandomForestClassifier(n_estimators=180,min_samples_leaf=2,max_features=.65,n_jobs=2,random_state=42),
        "boost": HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=9,l2_regularization=2.,
                                                 random_state=42,early_stopping=False),
    }
    folds = original["validation_records"]
    cv = {}
    for method, est in designs.items():
        for use_aux in (False,True):
            name = method+("_ivie" if use_aux else "")
            cv[name] = validate(est,syl,aux if use_aux else [],fields,folds)
            print(name, max(t["f1"] for t in cv[name]),flush=True)
    name = max(cv,key=lambda k:max(t["f1"] for t in cv[k]))
    best = max(cv[name], key=lambda t:t["f1"])
    base = joblib.load(MODEL)
    acoustic = acoustic_fit(base,train)
    acoustic["extended_spelling"] = True
    selected = deepcopy(acoustic)
    clf, trans = train_sequence(designs[name.split("_")[0]],syl,aux if name.endswith("_ivie") else [],fields)
    selected.update(method=name,transcript_context=True,feature_names=dict(FIELDS,syllable=fields))
    selected["tasks"]["syllable"] = dict(classifier=clf,transitions=trans,
                                          weight=best["weight"],none_scale=best["none_scale"])
    results = {k:evaluate(m,test) for k,m in (("original",base),("extended_acoustic",acoustic),
                                                ("selected",selected))}
    if results["original"] != original["models"][original["winner"]]["test"]:
        raise ValueError("The fixed baseline failed to reproduce")
    for filename, model, key in (("model_context",selected,"selected"),("model_extended_acoustic",acoustic,"extended_acoustic")):
        pending = OUT/(filename+".tmp")
        joblib.dump(model,pending,compress=3)
        if evaluate(joblib.load(pending),test) != results[key]:
            raise ValueError("Serialization changed predictions")
        pending.replace(OUT/(filename+".joblib"))
    save("evaluation_context.json",dict(train_records=original["train_records"],test_records=sorted(TEST),
        validation_records=folds,training_counts_before=dict(orig_train),
        training_counts_after=dict(Counter(r["target"] for r in syl)),
        auxiliary_counts=dict(Counter(r["target"] for r in aux)), selected=name,selected_settings=best,
        cross_validation=cv,test=results, hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in (DEST,EXT,RECOVERED,TONES)}))
    for name,r in results.items():
        print(name, r["syllable"]["marked_micro_f1"], r["pause"]["marked_micro_f1"],r["mean_exact_f1"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
