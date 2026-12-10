"""Explicit full-corpus demonstration fitting after comparative evaluation."""
import argparse,json,hashlib
from pathlib import Path
import joblib,numpy as np
import run as runner
from data import OUT,save
from runtime import add_device_arguments,resolve_device

def main():
    parser=argparse.ArgumentParser(description=__doc__); add_device_arguments(parser)
    parser.add_argument('--selection-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--wav-cache-dir',type=Path,default=OUT/'cache')
    args=parser.parse_args(); runner.DEVICE=resolve_device(args.device,args.require_cuda); runner.AMP=args.amp and runner.DEVICE.type=='cuda'; runner.RESUME=args.resume
    if args.batch_size<=0: parser.error('Batch size must be positive')
    dest=args.output_dir.resolve()
    if dest==OUT.resolve() or dest in OUT.resolve().parents: parser.error('Choose a separate output directory')
    selection=json.loads((args.selection_dir/'configs/demo_selection.json').read_text(encoding='utf-8'))
    arch=selection['architecture']; feature=selection['features']; context=selection['context']
    results=[json.loads(p.read_text(encoding='utf-8')) for p in (args.selection_dir/'predictions').glob(f'{arch}_{feature}_{context:g}_fold*.json')]
    if {r['fold'] for r in results}!=set(range(5)): raise ValueError('Five completed outer folds required')
    runner.CONFIG['batch_size']=args.batch_size; runner.WAV_CACHE=args.wav_cache_dir.resolve()
    spec=dict(selection=selection,batch_size=args.batch_size,amp=runner.AMP,targets=hashlib.sha256((OUT/'targets.json').read_bytes()).hexdigest())
    runner.SIGNATURE=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    meta=dest/'demo_config.json'
    if dest.exists() and any(dest.iterdir()) and not meta.exists(): raise ValueError('Output directory contains unrelated files')
    if meta.exists() and json.loads(meta.read_text(encoding='utf-8'))!=spec: raise ValueError('Demonstration configuration mismatch')
    dest.mkdir(parents=True,exist_ok=True); save(meta,spec)
    if (dest/'demo.joblib').exists(): print('Demonstration model already exists'); return
    runner.load_records(); ids=sorted(runner.BYID)
    epochs=int(np.median([v['epochs'] for r in results for v in r['runs']]))
    thresholds=np.median([r['thresholds'] for r in results],axis=0).tolist()
    data=runner.arrays(ids,feature,arch)
    model=runner.fit(data,ids,[],arch,context,17,epochs,checkpoint=dest/'demo_last.pt')
    model.update(feature=feature,thresholds=thresholds,usage='Full-corpus demonstration; scientific metrics are OOF')
    pending=dest/'demo.tmp'; joblib.dump(model,pending,compress=3); pending.replace(dest/'demo.joblib')

if __name__=='__main__': main()
