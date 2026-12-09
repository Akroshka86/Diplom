"""Controlled ablations selected exclusively on grouped training folds."""
from copy import deepcopy
import json
from html import escape
from urllib.parse import quote
from hashlib import sha256

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from acoustics import ROOT
from compare_prosody import evaluate, select_task
from experiment import OUT, TEST, save
from hierarchical_classifier import HierarchicalClassifier
from prepare_improved import load, SOURCES
from prosody_classifier import matrix
from train_context_prosody import validate, train_sequence
from whisper_features import EMBEDDING_FIELDS
from transcript_context import PAUSE_TEXT_FIELDS


def tree():
    return HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=9,
        l2_regularization=2.,random_state=42,early_stopping=False)


def neural(fields):
    context = [i for i,f in enumerate(fields) if not f.startswith(('whisper_','nucleus_'))]
    audio = [i for i,f in enumerate(fields) if f.startswith(('whisper_','nucleus_'))]
    projection = ColumnTransformer([
        ('context',StandardScaler(),context),
        ('audio',PCA(n_components=48,whiten=True,svd_solver='randomized',random_state=42),audio)])
    mlp = make_pipeline(projection,MLPClassifier(hidden_layer_sizes=(96,),max_iter=100,alpha=2.,random_state=42))
    boost = make_pipeline(ColumnTransformer([('context','passthrough',context)]),tree())
    return VotingClassifier([('mlp',mlp),('boost',boost)],voting='soft')


def main():
    rows = load()
    from train_context_prosody import populate_context
    populate_context(rows,pauses=True)
    train = [r for r in rows if r['record'] not in TEST]
    test = [r for r in rows if r['record'] in TEST]
    syllables = [r for r in train if r['task']=='syllable']
    reference = json.loads((OUT/'evaluation_context.json').read_text(encoding='utf-8'))
    previous = json.loads((OUT/'evaluation_whisper_context.json').read_text(encoding='utf-8'))
    baseline = joblib.load(OUT/'model_whisper_context.joblib')
    baseline_result = evaluate(baseline,test)
    if baseline_result != previous['test']:
        raise ValueError('Historical baseline no longer reproduces on the fixed test')
    base_fields = baseline['feature_names']['syllable']
    extra = sorted(k for k in syllables[0]['features'] if k.startswith('praat_') or k=='short_nucleus')
    acoustic = [f for f in base_fields if f not in EMBEDDING_FIELDS]+extra
    new_fields = base_fields+extra
    nucleus_fields = new_fields+[f'nucleus_{i}' for i in range(512)]
    designs = {
        'praat':(neural(new_fields),new_fields),
        'nucleus':(neural(nucleus_fields),nucleus_fields),
        'hierarchy':(HierarchicalClassifier(tree()),acoustic),
        'hierarchy_balanced':(HierarchicalClassifier(tree(),balance=True),acoustic),
    }
    trials = {}
    diagnostics = {}
    for name,(est,fields) in designs.items():
        diagnostics[name] = {}
        trials[name] = validate(est,syllables,[],fields,reference['validation_records'],diagnostics[name])
        save('improved_progress.json',trials)
        print('CV',name,max(t['f1'] for t in trials[name]),flush=True)
    selected = max(trials,key=lambda name:max(t['f1'] for t in trials[name]))
    settings = max(trials[selected],key=lambda t:t['f1'])
    candidate = deepcopy(baseline)
    est, fields = designs[selected]
    clf,trans = train_sequence(est,syllables,[],fields)
    candidate.update(method=selected,improved_features=True)
    candidate['feature_names']['syllable'] = fields
    candidate['tasks']['syllable'] = dict(classifier=clf,transitions=trans,
        weight=settings['weight'],none_scale=settings['none_scale'])
    # Compare pause features and retune the presence threshold on the same folds.
    pauses = [r for r in train if r['task']=='pause' and r['target'] is not None]
    pause_base = baseline['feature_names']['pause']
    pause_fields = list(pause_base)+['longest_quiet','preceding_lengthening','restart_pitch']+list(PAUSE_TEXT_FIELDS)
    pause_trials, pause_heads = {}, {}
    for name, fs in [('original',pause_base),('extended',pause_fields)]:
        arrays = (matrix('pause',[r['features'] for r in pauses],fs),
            np.array([r['target'] for r in pauses]),np.array([r['record'] for r in pauses]),
            np.zeros(len(pauses),dtype=bool))
        head, report = select_task([tree()],arrays,reference['validation_records'])
        pause_trials[name],pause_heads[name] = report,head
        print('Pause CV',name,report['selected']['f1'],flush=True)
    # Include the existing pause head's fixed threshold in a refitted CV baseline.
    from compare_prosody import fit_head, exact_f1
    from prosody_classifier import components, decode_scores
    old_head = baseline['tasks']['pause']
    old_est = old_head['presence'].steps[-1][1]
    x = matrix('pause',[r['features'] for r in pauses],pause_base)
    y = np.array([r['target'] for r in pauses])
    groups = np.array([r['record'] for r in pauses])
    predicted = np.empty(len(y),dtype=object)
    for fold in reference['validation_records']:
        held = np.isin(groups,fold)
        head = fit_head(old_est,x[~held],y[~held])
        strength,kind = components(head,x[held])
        predicted[held] = decode_scores(strength,kind,old_head['threshold'],np.zeros(sum(held),bool))
    known = y!='ungraded'
    pause_baseline_f1 = exact_f1(y[known],predicted[known])
    pause_selected = max(pause_trials,key=lambda name:pause_trials[name]['selected']['f1'])
    winner = candidate if settings['f1'] > previous['selected_settings']['f1'] else deepcopy(baseline)
    if pause_trials[pause_selected]['selected']['f1'] > pause_baseline_f1:
        winner['tasks']['pause'] = pause_heads[pause_selected]
        winner['feature_names']['pause'] = list(pause_base) if pause_selected=='original' else pause_fields
        winner['improved_features'] = True
    else:
        pause_selected = 'baseline'
    results = {name:evaluate(model,test) for name,model in
               [('baseline',baseline),('candidate',candidate),('winner',winner)]}
    pending = OUT/'model_improved.tmp'
    joblib.dump(winner,pending,compress=3)
    assert evaluate(joblib.load(pending),test)==results['winner']
    pending.replace(OUT/'model_improved.joblib')
    save('evaluation_improved.json',dict(cross_validation=trials,selected=selected,
        settings=settings,syllable_selected=winner['method'],pause_selected=pause_selected,
        pause_trials=pause_trials,pause_baseline_cv=pause_baseline_f1,test=results,
        train_records=reference['train_records'],test_records=sorted(TEST),
        data_hashes={name:sha256((ROOT/'data'/name).read_bytes()).hexdigest() for name in SOURCES},
        encoder_sha256=previous['encoder_sha256'],
        praat_algorithm='Praat 6.1.38 accurate raw autocorrelation, 50-800 Hz',
        selection='Grouped training CV only; historical test reused for reporting'))
    # Candidates for expert review are training examples, with provenance and playback.
    counts = {c:sum(r['target']==c for r in syllables) for c in clf.classes_}
    details = diagnostics[selected]
    errors = [(r,p) for r,p in zip(details['rows'],details['predicted']) if r['target']!=p]
    ordered = sorted(errors,key=lambda pair:(counts[pair[0]['target']]>=50,counts[pair[0]['target']]))[:100]
    from collections import Counter
    save('improved_validation_errors.json',dict(confusions=[dict(gold=g,predicted=p,count=n)
        for (g,p),n in Counter((r['target'],p) for r,p in errors).most_common()],
        review=[dict(record=r['record'],passage=r['passage'],word=r['word'],char=r['char'],
                     text=r['text'],start=r['start'],end=r['end'],gold=r['target'],predicted=p)
                for r,p in ordered]))
    body = ['<meta charset="utf-8"><h1>Проверка обучающих примеров</h1>',
            '<p>Расхождения на отложенных обучающих записях. Редкие классы показаны первыми. Решение принимает фонетист.</p>']
    for row,prediction in ordered:
        audio = next((ROOT/'Dataset/Dataset').glob(f'{row["record"]}_*.mp3'))
        url = '../Dataset/Dataset/'+quote(audio.name)
        start,end = max(0,row['start']-.5),row['end']+.5
        body.append(f'<p>Запись {row["record"]}, {escape(row["text"])} — {row["target"]}, '
                    f'прогноз {prediction}</p><audio controls preload="none" '
                    f'src="{url}#t={start},{end}"></audio>')
    (OUT/'rare_review.html').write_text('\n'.join(body),encoding='utf-8')
    print('FINAL',winner['method'],pause_selected,results['winner']['syllable']['marked_micro_f1'],
          results['winner']['pause']['marked_micro_f1'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
