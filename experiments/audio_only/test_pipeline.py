"""Meaningful regression checks for event accounting and audio-only inference."""
import ast,tempfile
from pathlib import Path
import numpy as np,soundfile as sf
from data import OUT,SIGN
from scoring import counts,summarize

def event(t,label): return dict(time=t,start=t-.02,end=t+.02,label=label)
r=counts([event(1,'S')],[event(1.02,'FH'),event(1.04,'S')],SIGN,.1)
assert r['detection']==[1,1,0]
assert sum(v[0] for v in r['table'].values())==0
assert r['table']['S'][2]==1 and r['table']['FH'][1]==1
r=counts([event(1,'S')],[event(1.15,'S')],SIGN,.1)
assert r['detection']==[0,1,1]
assert counts([event(1,'S')],[event(1.15,'S')],SIGN,.2)['detection']==[1,0,0]
source=(OUT/'infer.py').read_text(encoding='utf-8-sig')
assert all(term not in source for term in ('targets.json','align(', 'tokenize(', 'asr/','read_reference'))
# Guard filesystem reads during actual inference, including indirect imports.
if (OUT/'models/demo.joblib').exists():
 from infer import infer
 import builtins
 with tempfile.TemporaryDirectory(dir=OUT/'cache') as temp:
  wav=Path(temp)/'synthetic.wav'; sf.write(wav,.1*np.sin(np.arange(16000)*2*np.pi*180/16000),16000)
  original=builtins.open
  def guarded(file,*args,**kwargs):
   if isinstance(file,(str,Path)):
    s=str(file).lower().replace('\\','/')
    if '/data/' in s or 'targets.json' in s or '/.cache/improved/' in s: raise AssertionError('Forbidden corpus access: '+s)
   return original(file,*args,**kwargs)
  builtins.open=guarded
  try: result=infer(wav,OUT/'models/demo.joblib')
  finally: builtins.open=original
  assert set(result)=={'signs','pauses'}
print('event matching and audio-only checks passed')
