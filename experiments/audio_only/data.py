"""Audio-only frames and audited temporal targets. No text enters feature extraction."""
from pathlib import Path
import sys,json,hashlib,re
from collections import Counter,defaultdict
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly,stft
import parselmouth
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from prosody_marks import MARKS
SIGN=['none']+sorted(set(MARKS)-{'none','P1','P2','P3'})
PAUSE=['none','P1','P2','P3']
STEP=.04

def save(path,obj):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def audio(path):
 import math
 x,sr=sf.read(path,dtype='float32',always_2d=True); x=x.mean(axis=1)
 if sr!=16000:
  g=math.gcd(sr,16000); x=resample_poly(x,16000//g,sr//g)
 return x

def features(x):
 times=np.arange(0,len(x)/16000,.02)
 pitch=parselmouth.Sound(x,sampling_frequency=16000).to_pitch_ac(time_step=.02,pitch_floor=50,pitch_ceiling=800)
 index=np.clip(np.rint((times-pitch.xs()[0])/.02).astype(int),0,len(pitch.xs())-1)
 hz=pitch.selected_array['frequency'][index].copy()
 hz[(times<pitch.xs()[0]-.01)|(times>pitch.xs()[-1]+.01)]=0
 valid=hz>0; f0=np.where(valid,np.log2(np.maximum(hz,1)),0.)
 delta=np.r_[0,np.diff(f0)]; delta[~(valid & np.r_[False,valid[:-1]])]=0
 _,t,z=stft(x,16000,nperseg=640,noverlap=320,boundary='zeros'); power=np.abs(z)**2
 energy=np.log(np.maximum(power.sum(axis=0),1e-12))
 freq=np.linspace(0,8000,power.shape[0]); mel=lambda f:2595*np.log10(1+f/700)
 edges=700*(10**(np.linspace(0,mel(8000),42)/2595)-1)
 bank=np.maximum(0,np.minimum((freq[None]-edges[:-2,None])/(edges[1:-1]-edges[:-2])[:,None],(edges[2:,None]-freq[None])/(edges[2:]-edges[1:-1])[:,None]))
 spectrum=np.log(np.maximum(bank@power,1e-12))
 centroid=(freq[:,None]*power).sum(axis=0)/np.maximum(power.sum(axis=0),1e-12)
 flat=np.exp(np.log(np.maximum(power,1e-12)).mean(axis=0))/np.maximum(power.mean(axis=0),1e-12)
 e=np.interp(times,t,energy)
 base=np.column_stack([f0,delta,valid,e,np.r_[0,np.diff(e)],np.interp(times,t,centroid),np.interp(times,t,flat)])
 return np.column_stack([base,np.array([np.interp(times,t,v) for v in spectrum]).T]).astype('float32')

def wav_features(x, device=None, amp=False):
 import torch
 from transformers import Wav2Vec2Model
 from runtime import autocast
 device=torch.device(device or "cpu")
 torch.set_num_threads(2)
 model=Wav2Vec2Model.from_pretrained(OUT/'pretrained',local_files_only=True).to(device).eval()
 model.requires_grad_(False)
 parts=[]
 with torch.inference_mode():
  for start in range(0,len(x),16000*10):
   chunk=x[start:start+160000]; chunk=np.pad(chunk,(0,max(0,400-len(chunk))))
   chunk=(chunk-chunk.mean())/np.sqrt(chunk.var()+1e-7)
   with autocast(device,amp):
    hidden=model(torch.tensor(chunk,device=device)[None]).last_hidden_state[0]
   z=hidden.float().cpu().numpy()
   # Encoder stride 20 ms, receptive-field centre about 12.5 ms.
   times=np.arange(len(z))*.02+.0125
   target=np.arange(0,min(160000,len(x)-start)/16000,.02)
   parts.append(np.array([np.interp(target,times,z[:,j]) for j in range(z.shape[1])]).T)
 return np.concatenate(parts).astype('float32')

def prepare():
 for folder in ('cache','configs','predictions','models','figures','report_tables'): (OUT/folder).mkdir(exist_ok=True)
 source_files=[ROOT/'data'/f for f in ('rich_examples.jsonl','rich_extensions.jsonl','rich_recovered.jsonl')]
 rows=sum(([json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()] for p in source_files),[])
 cached={}
 for n in range(1,47):
  for r in json.loads((ROOT/f'.cache/improved/{n}.json').read_text())['rows']:
   cached[(n,r['passage'],r['word'],r.get('char'),r['task'])]=r
 byrecord=defaultdict(list)
 for r in rows: byrecord[r['record']].append(r)
 records=[]; excluded=Counter(); hashes=defaultdict(list); keys=set(); duplicate=0
 for n,rs in sorted(byrecord.items()):
  path=next((ROOT/'Dataset/Dataset').glob(f'{n}_*.mp3')); x=audio(path)
  digest=hashlib.sha256(x.tobytes()).hexdigest(); hashes[digest].append(n)
  words=defaultdict(list)
  for r in rs:
   if r['task']=='syllable': words[r['passage'],r['word']].append(r)
  coverage=[[],[]]; events=[[],[]]
  for word,sylls in words.items():
   a,b=sylls[0]['start'],sylls[0]['end']; coverage[0].append([a,b])
   for r in sylls:
    key=(n,r['passage'],r['word'],r['char'],'syllable')
    if key in keys: duplicate+=1; continue
    keys.add(key); c=cached[key]; a,b=c['nucleus_start'],c['nucleus_end']
    if b<=a: excluded['nonpositive_nucleus']+=1; continue
    if r['target']!='none': events[0].append(dict(time=(a+b)/2,start=a,end=b,label=r['target']))
  for r in rs:
   if r['task']!='pause': continue
   if r['target'] in (None,'ungraded'): excluded[str(r['target'])]+=1; continue
   candidates=[words[r['passage'],r['word']+1]] if (r['passage'],r['word']+1) in words and words[r['passage'],r['word']+1][0]['text']==r['right'] else []
   if not candidates: excluded['pause_missing_next_word']+=1; continue
   nxt=min(candidates,key=lambda v:v[0]['start'])[0]
   if nxt['start']-r['end']>3: excluded['pause_gap_over_3s']+=1; continue
   a,b=r['end'],max(r['end'],nxt['start'])
   coverage[1].append([max(0,a-.08),min(len(x)/16000,b+.08)])
   if r['target']!='none': events[1].append(dict(time=(a+b)/2,start=a,end=b,label=r['target']))
  merged=[]
  for intervals in coverage:
   result=[]
   for a,b in sorted(intervals):
    if result and a<=result[-1][1]+1e-6: result[-1][1]=max(result[-1][1],b)
    else: result.append([a,b])
   merged.append(result)
  rec=dict(id=n,path=str(path),duration=len(x)/16000,pcm_sha256=digest,coverage=merged,events=events)
  records.append(rec)
  dest=OUT/f'cache/{n}.npz'
  np.savez_compressed(dest,acoustic=features(x))
  print('audit/features',n,flush=True)
 save(OUT/'targets.json',records)
 audit=dict(recordings=46,duration_seconds=sum(r['duration'] for r in records),
  rows_by_task=dict(Counter(r['task'] for r in rows)),source_class_counts={task:dict(Counter(str(r['target']) for r in rows if r['task']==task)) for task in ('syllable','pause')},
  usable_events={task:dict(Counter(e['label'] for r in records for e in r['events'][h])) for h,task in enumerate(('syllable','pause'))},
  covered_seconds=[sum(b-a for r in records for a,b in r['coverage'][h]) for h in range(2)],
  exclusions=dict(excluded),duplicate_rows=duplicate,exact_duplicate_audio=[v for v in hashes.values() if len(v)>1],
  source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
  classes=[SIGN,PAUSE],symbols=MARKS,
  temporal_reference='Syllable nucleus midpoint from earlier forced alignment; pause interval from word offsets. Proxy timing, not manual event boundaries.',
  negative_coverage='Syllable head: retained fully mapped words only. Pause head: retained known junction intervals only. Outside coverage is ignored in loss and evaluation.',
  limitations=['No independent manual verification of exhaustive coverage within retained words','No verified physical pause boundaries','Cross-file near-duplicate audio has not yet been ruled out','Publication rights require confirmation from corpus rights holders'])
 save(OUT/'dataset_audit.json',audit)
 return records

if __name__=='__main__': prepare()
