"""Test frozen ASR representations alongside acoustic and transcript features."""
from copy import deepcopy
from hashlib import sha256
import json

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from acoustics import ROOT, read_audio
from build_extensions import EXT, RECOVERED
from build_rich_examples import DEST
from compare_prosody import MODEL, evaluate
from experiment import OUT, TEST, save
from experiment_ivie import per_record, pooled_f1
from train_context_prosody import populate_context, read_rows, sequences, train_sequence, validate
from whisper_features import EMBEDDING_FIELDS, MODEL_DIR, encode_audio, word_vector


def main():
    rows = read_rows(DEST)+read_rows(EXT)+read_rows(RECOVERED)
    rows.sort(key=lambda r:(r["record"],r["passage"],r["word"],r.get("char",-1)))
    populate_context(rows)
    syllables = [r for r in rows if r["task"] == "syllable"]
    for group in sequences(syllables):
        rec = group[0]["record"]
        path = next((ROOT/"Dataset/Dataset").glob(f"{rec}_*.mp3"))
        frames = encode_audio(read_audio(path))
        for r in group:
            r["features"].update(word_vector(frames,r["start"],r["end"]))
        if rec % 10 == 0:
            print("Encoded", rec, flush=True)
    train = [r for r in syllables if r["record"] not in TEST]
    test = [r for r in rows if r["record"] in TEST]
    text_fields = sorted(set(train[0]["features"])-set(EMBEDDING_FIELDS)-{"descending_steps","_word_id"})
    fields = text_fields+list(EMBEDDING_FIELDS)
    projection = ColumnTransformer([
        ("context", StandardScaler(),slice(0,len(text_fields))),
        ("encoder", PCA(n_components=48,whiten=True,svd_solver="randomized",random_state=42),
         slice(len(text_fields),len(fields)))])
    designs = {
        "linear": make_pipeline(projection, LogisticRegression(max_iter=500,C=.15)),
        "mlp": make_pipeline(projection, MLPClassifier(hidden_layer_sizes=(96,),max_iter=100,
                                                       alpha=2.,random_state=42)),
    }
    context_tree = make_pipeline(ColumnTransformer([("words", "passthrough", slice(0,len(text_fields)))]),
        HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=9,l2_regularization=2.,
                                       random_state=42,early_stopping=False))
    designs["soft_vote"] = VotingClassifier(estimators=[("mlp",designs["mlp"]),("tree",context_tree)], voting="soft")
    ref = json.loads((OUT/"evaluation_context.json").read_text(encoding="utf-8"))
    cv = {name:validate(est,train,[],fields,ref["validation_records"]) for name,est in designs.items()}
    name = max(cv,key=lambda k:max(t["f1"] for t in cv[k]))
    best = max(cv[name],key=lambda t:t["f1"])
    clf, trans = train_sequence(designs[name],train,[],fields)
    model = deepcopy(joblib.load(OUT/"model_context.joblib"))
    model.update(whisper_features=True,method="whisper_"+name)
    model["feature_names"]["syllable"] = fields
    model["tasks"]["syllable"] = dict(classifier=clf,transitions=trans,weight=best["weight"],none_scale=best["none_scale"])
    result = evaluate(model,test)
    best_model = model if best["f1"] >= ref["selected_settings"]["f1"] else joblib.load(OUT/"model_context.joblib")
    before, after = per_record(joblib.load(MODEL),test), per_record(best_model,test)
    draws = np.random.default_rng(42).integers(0,len(TEST),(10000,len(TEST)))
    changes = pooled_f1(after[draws].sum(axis=1))-pooled_f1(before[draws].sum(axis=1))
    pending = OUT/"model_whisper_context.tmp"
    joblib.dump(model,pending,compress=3)
    if evaluate(joblib.load(pending),test) != result:
        raise ValueError("Saved model does not reproduce test results")
    pending.replace(OUT/"model_whisper_context.joblib")
    save("evaluation_whisper_context.json",dict(train_records=ref["train_records"],test_records=sorted(TEST),
        cross_validation=cv,selected=name,selected_settings=best,test=result,
        overall_cv_winner=best_model["method"],
        exact_f1_delta_95pct_paired_recording_bootstrap=np.quantile(changes,[.025,.975]).tolist(),
        exact_test_counts={n:{"original":b.tolist(),"winner":a.tolist()} for n,b,a in zip(sorted(TEST),before,after,strict=True)},
        encoder_sha256=sha256((MODEL_DIR/"model.bin").read_bytes()).hexdigest(),data_hashes=ref["hashes"]))
    print("Selected",name,best,"test",result["syllable"]["marked_micro_f1"],flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
