"""Evaluate decoder families on saved OUTER probabilities; tune each family on INNER only."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from .common import HERE, ROOT, read, save, digest, progress
from .run import load_selection, input_provenance
from .dataset import load_annotations
from .decoding import evaluate
from .training import save_bundle


def learner_config(config):
    return {k:v for k,v in config.items() if k not in ('experiment','decoder_profile')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outer-result',type=Path,required=True)
    p.add_argument('--inner-result',type=Path,required=True,help='Result produced by redecode on inner validation')
    args=p.parse_args()
    args.outer_result=args.outer_result.resolve()
    args.inner_result=args.inner_result.resolve()
    outer=read(args.outer_result); inner=load_selection(args.inner_result)
    if outer.get('stage')!='outer' or outer['config']['mode']=='oracle':
        p.error('Need a completed outer detection result')
    same_schedule=all(name in outer['training'] and outer['training'][name]['best_epoch']==row['best_epoch']
                      and outer['training'][name]['learning_rates']==row['learning_rates'][:row['best_epoch']]
                      for name,row in inner['training'].items())
    if outer['fold']!=inner['fold'] or learner_config(outer['config'])!=learner_config(inner['config']) or not same_schedule:
        p.error('Inner and outer learner configurations/selected epoch and LR schedules do not match')
    records,proof=load_annotations()
    fingerprint=digest(input_provenance(outer['config'],proof))
    if outer['study_fingerprint']!=fingerprint or inner['study_fingerprint']!=fingerprint:
        p.error('Changed code/data/environment: saved probabilities are not compatible')
    source=ROOT/outer.get('probability_source',str((args.outer_result.parent/'probabilities').relative_to(ROOT)))
    streams={}
    for path in source.glob('*.npz'):
        with np.load(path) as arrays: streams[int(path.stem)]={k:arrays[k] for k in arrays.files}
    if set(streams)!=set(outer['split']['test']): p.error('Incomplete outer probability set')
    selected={}
    for candidate in inner['decoder_scores']:
        method=candidate['settings']['method']; score=candidate['metrics']['macro_f1']
        if score is not None and (method not in selected or score>selected[method]['metrics']['macro_f1']): selected[method]=candidate
    for method,candidate in selected.items():
        settings=candidate['settings']
        signature=digest(dict(parent=outer['signature'],inner=inner['signature'],settings=settings))
        run_id='decoder_outer_'+signature[:20]; output=HERE/'results'/run_id
        if (output/'result.json').exists(): continue
        evaluation=evaluate(streams,records,outer['config']['class_mapping'],outer['config']['target_radius'],settings)
        config=dict(outer['config'],experiment='decoding',decoder_profile='tune',decoder_family=method)
        pipeline=joblib.load(ROOT/outer['pipeline']); pipeline.update(config=config,decoder=settings)
        model_path=HERE/'checkpoints'/run_id/'pipeline.joblib'; save_bundle(model_path,pipeline)
        result=dict(outer,run_id=run_id,signature=signature,config=config,evaluation=evaluation,decoder=settings,
                    decoder_scores=[dict(settings=settings,metrics=evaluation['metrics']['0.1'])],
                    cohort=(outer.get('cohort') or digest(learner_config(outer['config']))[:12])+'_decoder_'+method,
                    probability_source=str(source.relative_to(ROOT)),pipeline=str(model_path.relative_to(ROOT)),
                    training_reused_from=outer['run_id'],decoder_selection_inner=inner['signature'])
        save(output/'result.json',result); progress(run_id,'completed',result=str(output/'result.json'))
        print(output/'result.json')


if __name__=='__main__': main()
