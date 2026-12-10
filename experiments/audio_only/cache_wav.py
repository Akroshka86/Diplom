"""Explicit, device-aware extraction of frozen wav2vec representations."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from data import OUT,audio,wav_features,save
from runtime import add_device_arguments,resolve_device

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_device_arguments(parser)
    parser.add_argument('--output-dir',type=Path,default=OUT/'local_gpu_cache')
    parser.add_argument('--record',type=int,choices=range(1,47))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); device=resolve_device(args.device,args.require_cuda)
    dest=args.output_dir.resolve()
    if dest in (OUT.resolve(),(OUT/'cache').resolve()): parser.error('Choose a new cache directory')
    if dest.exists() and any(dest.iterdir()) and not (dest/'encoder_settings.json').exists(): parser.error('Directory contains unrelated files')
    dest.mkdir(parents=True,exist_ok=True)
    settings=dict(torch=torch.__version__,device=str(device),amp=args.amp and device.type=='cuda',
                  encoder_sha256=hashlib.sha256((OUT/'pretrained/pytorch_model.bin').read_bytes()).hexdigest())
    metadata=dest/'encoder_settings.json'
    if metadata.exists() and json.loads(metadata.read_text(encoding='utf-8'))!=settings: raise ValueError('Encoder cache configuration mismatch')
    save(metadata,settings)
    records=json.loads((OUT/'targets.json').read_text(encoding='utf-8'))
    for r in records:
        if args.record and r['id']!=args.record: continue
        path=dest/f"wav_{r['id']}.npy"
        if path.exists():
            if args.resume: print('Already cached',r['id'],flush=True); continue
            raise FileExistsError('Use --resume or a new output directory')
        value=wav_features(audio(r['path']),device=device,amp=args.amp)
        pending=path.with_suffix('.tmp')
        with pending.open('wb') as stream: np.save(stream,value)
        pending.replace(path)
        print('wav2vec',r['id'],flush=True)

if __name__=='__main__': main()
