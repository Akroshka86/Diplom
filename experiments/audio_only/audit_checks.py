"""Reproducible coverage, provenance and duplicate checks after target generation."""
import json,re,hashlib,platform,importlib.metadata
from pathlib import Path
import numpy as np
from data import OUT,ROOT,save
from scoring import inside
p=OUT; audit=json.loads((p/'dataset_audit.json').read_text(encoding='utf-8')); records=json.loads((p/'targets.json').read_text(encoding='utf-8'))
for r in records:
 for h in range(2):
  assert all(inside(e['time'],r['coverage'][h]) for e in r['events'][h]),(r['id'],h)
segments=[]; keys=[]
for r in records:
 x=np.load(p/f"cache/{r['id']}.npz")['acoustic'][:,7:]
 assert np.isfinite(x).all()
 for start in range(0,len(x)-200,50):
  z=x[start:start+200].reshape(40,5,8,5).mean((1,3)).ravel(); z=z-z.mean(); norm=np.linalg.norm(z)
  if norm>1: segments.append(z/norm); keys.append((r['id'],start*.02))
z=np.array(segments); candidates=[]
for i in range(len(z)):
 for offset in np.flatnonzero(z[i+1:]@z[i]>.999):
  j=i+1+int(offset)
  if keys[i][0]!=keys[j][0]: candidates.append([keys[i],keys[j],float(z[i]@z[j])])
audit['near_duplicate_screen']=dict(method='4-second log-Mel fingerprints, 1-second stride, cosine > .999; candidate screen only',candidates=candidates,windows=len(keys))
if candidates: raise ValueError('Resolve cross-recording duplicate candidates before splitting')
pages={}
for f in ('rich_dialogues.txt','rich_pdf_reference.txt','rich_remaining.txt'):
 text=(ROOT/'data'/f).read_text(encoding='utf-8'); chunks=re.split(r'^\[(\d+)\]\s*\n',text.strip(),flags=re.M); pages.update({int(i):s.strip() for i,s in zip(chunks[1::2],chunks[2::2])})
text=(ROOT/'data/rich_extensions.txt').read_text(encoding='utf-8'); chunks=re.split(r'^\[(\d+)\]\s*\n',text.strip(),flags=re.M)
for i,s in zip(chunks[1::2],chunks[2::2]): pages[int(i)]+='\n\n'+s.strip()
rows=sum(([json.loads(l) for l in (ROOT/'data'/f).read_text().splitlines()] for f in ('rich_examples.jsonl','rich_extensions.jsonl','rich_recovered.jsonl')),[])
full=[0,0]; total=0; expected_words=0
for n,page in pages.items():
 for part,chunk in enumerate(page.split('\n\n'),1):
  count=len(re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*",re.sub(r'\[[A-Z0-9+]+\]','',chunk))); expected_words+=count
  syl={r['word'] for r in rows if r['record']==n and r['passage']==part and r['task']=='syllable'}
  pau={r['word'] for r in rows if r['record']==n and r['passage']==part and r['task']=='pause' and r['target'] is not None}
  total+=1; full[0]+=syl==set(range(count)); full[1]+=set(range(count-1))<=pau
audit.update(passages=total,fully_represented_passages=full,transcribed_words=expected_words,
 retained_syllable_words=len({(r['record'],r['passage'],r['word']) for r in rows if r['task']=='syllable'}),
 target_sha256=hashlib.sha256((OUT/'targets.json').read_bytes()).hexdigest())
audit['excluded_word_fraction']=1-audit['retained_syllable_words']/expected_words
audit['excluded_pause_row_fraction']=sum(audit['exclusions'].values())/audit['rows_by_task']['pause']
audit['coverage_fractions']=[v/audit['duration_seconds'] for v in audit['covered_seconds']]
save(OUT/'dataset_audit.json',audit)
packages={}
for package in ('torch','transformers','numpy','scipy','scikit-learn','soundfile','praat-parselmouth','matplotlib','huggingface-hub'):
 packages[package]=importlib.metadata.version(package)
save(OUT/'configs/environment.json',dict(python=platform.python_version(),platform=platform.platform(),packages=packages,
 pretrained_sha256=hashlib.sha256((OUT/'pretrained/pytorch_model.bin').read_bytes()).hexdigest(),
 source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.py')}))
print('coverage, targets and duplicate screening passed',flush=True)
