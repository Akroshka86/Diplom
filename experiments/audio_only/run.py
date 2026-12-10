"""Nested grouped comparisons. Predictions always cover the entire waveform."""
import argparse,json,time,random,platform,hashlib
from pathlib import Path
from copy import deepcopy
import joblib,numpy as np,torch
from filelock import FileLock
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from data import OUT,SIGN,PAUSE,STEP,save
from architectures import Network,columns,windows,forest_features
from scoring import decode,counts,summarize,inside
from runtime import add_device_arguments,resolve_device,autocast
DEVICE=torch.device("cpu")
AMP=False
RESUME=False
RESULTS=OUT/"local_gpu_runs"
SIGNATURE=None
WAV_CACHE=OUT/"cache"

torch.set_num_threads(2)
BYID={}

def load_records():
 BYID.update({r['id']:r for r in json.loads((OUT/'targets.json').read_text(encoding='utf-8'))})
LABELS=[SIGN,PAUSE]
CONFIG=dict(outer_folds=5,inner_folds=1,seeds=[17,29,43],max_epochs=12,patience=3,
            batch_size=128,max_training_windows_per_epoch=6000,lr=.003,weight_decay=.001,
            thresholds=[.35,.5,.65],frame_seconds=.02,prediction_seconds=.04,context_seconds=[.3,1.,3.],
            width=32,forest_trees=80,forest_min_leaf=3)

def arrays(ids,feature,arch):
 result={}
 for n in ids:
  x=np.load(OUT/f'cache/{n}.npz')['acoustic'][:,columns(feature)]
  if arch=='M5': x=np.load(WAV_CACHE/f'wav_{n}.npy')
  times=np.arange(0,len(x),2)*.02; y=np.full((len(times),2),-100,dtype='int64')
  rec=BYID[n]
  for h,labels in enumerate(LABELS):
   for a,b in rec['coverage'][h]: y[(times>=a)&(times<=b),h]=0
   for e in rec['events'][h]:
    a,b=(e['time']-.04,e['time']+.04) if h==0 else (min(e['start'],e['time']-.04),max(e['end'],e['time']+.04))
    mask=(times>=a)&(times<=b)&(y[:,h]!=-100); y[mask,h]=labels.index(e['label'])
  result[n]=(x,times,y)
 return result

def normalize(data,train):
 # Fit using covered frames in training recordings only.
 values=np.concatenate([data[n][0][::2][(data[n][2]!=-100).any(1)] for n in train])
 mean=values.mean(0); scale=values.std(0); scale[scale<1e-5]=1
 return mean,scale

class WindowData(torch.utils.data.Dataset):
 def __init__(self,data,ids,mean,scale,context,training):
  self.data=data; self.mean=mean; self.scale=scale; self.half=round(context/.02)//2
  self.indices=[(n,i) for n in ids for i in range(len(data[n][1])) if not training or (data[n][2][i]!=-100).any()]
 def __len__(self): return len(self.indices)
 def __getitem__(self,index):
  n,i=self.indices[index]; x,t,y=self.data[n]; idx=np.clip(2*i+np.arange(-self.half,self.half+1),0,len(x)-1)
  return torch.tensor((x[idx]-self.mean)/self.scale,dtype=torch.float32),torch.tensor(y[i]),n,i

def fit(data,train,validation,arch,context,seed,epochs=None,checkpoint=None):
 started=time.perf_counter(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
 mean,scale=normalize(data,train)
 if arch=='M1':
  xx=[]; yy=[]
  for n in train:
   x,t,y=data[n]; win,_=windows((x-mean)/scale,context); mask=(y!=-100).any(1)
   xx.append(forest_features(win)[mask]); yy.append(y[mask])
  x=np.concatenate(xx); y=np.concatenate(yy); models=[]
  for h in range(2):
   mask=y[:,h]!=-100
   models.append(RandomForestClassifier(n_estimators=80,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',n_jobs=2,random_state=seed).fit(x[mask],y[mask,h]))
  return dict(arch=arch,models=models,mean=mean,scale=scale,context=context,epochs=1,training_seconds=time.perf_counter()-started,parameters=None)
 from training import fit_network
 return fit_network(data,train,validation,arch,context,seed,epochs,CONFIG,LABELS,WindowData,
                    mean,scale,DEVICE,AMP,checkpoint,RESUME,SIGNATURE)


def probabilities(bundle,data,ids):
 result={n:[np.zeros((len(data[n][1]),len(labels)),dtype='float32') for labels in LABELS] for n in ids}
 if bundle['arch']=='M1':
  for n in ids:
   win,_=windows((data[n][0]-bundle['mean'])/bundle['scale'],bundle['context']); x=forest_features(win)
   for h,model in enumerate(bundle['models']): result[n][h][:,model.classes_]=model.predict_proba(x)
 else:
  model=Network(bundle['arch'],bundle['dim']).to(DEVICE); model.load_state_dict(bundle['state']); model.eval()
  ds=WindowData(data,ids,bundle['mean'],bundle['scale'],bundle['context'],False)
  with torch.inference_mode():
   for x,_,ns,ii in torch.utils.data.DataLoader(ds,batch_size=CONFIG['batch_size'],pin_memory=DEVICE.type=='cuda'):
    x=x.to(DEVICE,non_blocking=True)
    with autocast(DEVICE,AMP): logits=model(x)
    ps=[v.float().softmax(1).cpu().numpy() for v in logits]
    for row,(n,i) in enumerate(zip(ns.tolist(),ii.tolist())):
     for h in range(2): result[n][h][i]=ps[h][row]
 return result

def evaluate_probs(prob,data,ids,thresholds,tolerance=.1):
 results=[[],[]]; raw=[]
 for n in ids:
  rec=BYID[n]; predicted=[]
  for h,labels in enumerate(LABELS):
   events=decode(prob[n][h],data[n][1],labels,thresholds[h],h); predicted.append(events)
   scored=[e for e in events if inside(e['time'],rec['coverage'][h])]
   results[h].append(counts(rec['events'][h],scored,labels,tolerance))
  raw.append(dict(record=n,predicted=predicted))
 return [summarize(r) for r in results],raw,results

def run(arch,feature,context,fold,train,test,seeds):
 name=f'{arch}_{feature}_{context:g}_fold{fold}_seeds'+ '-'.join(map(str,seeds)); path=RESULTS/f'predictions/{name}.json'
 if path.exists():
  existing=json.loads(path.read_text(encoding='utf-8'))
  if existing.get('signature')!=SIGNATURE: raise ValueError('Completed run configuration mismatch. Choose a new output directory.')
  print('Already completed:',path,flush=True)
  return existing
 data=arrays(train+test,feature,arch)
 # Deterministic recording-group split inside the outer training set.
 inner_train=[n for i,n in enumerate(sorted(train)) if i%4!=0]; inner_valid=[n for i,n in enumerate(sorted(train)) if i%4==0]
 chosen=fit(data,inner_train,inner_valid,arch,context,17,checkpoint=RESULTS/f'checkpoints/{name}_inner.pt')
 probs=probabilities(chosen,data,inner_valid); thresholds=[]; inner_scores=[]
 for h in range(2):
  scores=[]
  for threshold in CONFIG['thresholds']:
   metric,_,_=evaluate_probs(probs,data,inner_valid,[threshold]*2)
   score=metric[h]['macro_f1'] if h==0 else metric[h]['micro']['f1']
   scores.append((score or 0,threshold))
  score,threshold=max(scores); thresholds.append(threshold); inner_scores.append(score)
 runs=[]
 for seed in seeds:
  bundle=fit(data,train,[],arch,context,seed,epochs=chosen['epochs'],checkpoint=RESULTS/f'checkpoints/{name}_seed{seed}.pt'); bundle.update(thresholds=thresholds,feature=feature)
  model_path=RESULTS/f'models/{name}_seed{seed}.joblib'
  pending=model_path.with_suffix('.tmp'); joblib.dump(bundle,pending,compress=3); pending.replace(model_path)
  start=time.perf_counter(); probs=probabilities(bundle,data,test); elapsed=time.perf_counter()-start
  metric,raw,per_record=evaluate_probs(probs,data,test,thresholds)
  tolerance={str(t):evaluate_probs(probs,data,test,thresholds,t)[0] for t in (.05,.2)}
  runs.append(dict(seed=seed,metrics=metric,tolerance=tolerance,predictions=raw,record_counts=per_record,
                   parameters=bundle['parameters'],epochs=bundle['epochs'],training_seconds=bundle['training_seconds'],inference_seconds=elapsed,model_bytes=model_path.stat().st_size,history=bundle.get('history',[])))
 result=dict(signature=SIGNATURE,architecture=arch,features=feature,context=context,fold=fold,train=train,test=test,
             inner_train=inner_train,inner_validation=inner_valid,inner_scores=inner_scores,inner_history=chosen.get('history',[]),thresholds=thresholds,runs=runs)
 save(path,result); print('completed',name,flush=True); return result

def main():
 global DEVICE,AMP,RESUME,RESULTS,SIGNATURE,WAV_CACHE
 parser=argparse.ArgumentParser(description='Run one explicitly selected outer fold. No automatic full suite.')
 add_device_arguments(parser)
 parser.add_argument('--model',choices=['M1','M2','M3','M4','M5'],required=True)
 parser.add_argument('--features',choices=['F1','F2','F3','F4'],default='F4')
 parser.add_argument('--context',type=float,default=1.)
 parser.add_argument('--seed',type=int,default=17)
 parser.add_argument('--fold',type=int,choices=range(5),required=True)
 parser.add_argument('--output-dir',type=Path,default=OUT/'local_gpu_runs')
 parser.add_argument('--batch-size',type=int,default=32)
 parser.add_argument('--resume',action='store_true')
 parser.add_argument('--wav-cache-dir',type=Path,default=OUT/'cache')
 args=parser.parse_args()
 if args.context<=0 or args.batch_size<=0: parser.error('Context and batch size must be positive')
 if args.model=='M5' and args.features!='F4': parser.error('M5 uses frozen wav2vec representations; choose F4 as its baseline experiment identifier')
 DEVICE=resolve_device(args.device,args.require_cuda); AMP=args.amp and DEVICE.type=='cuda'; RESUME=args.resume
 RESULTS=args.output_dir.resolve(); WAV_CACHE=args.wav_cache_dir.resolve()
 if RESULTS==OUT.resolve() or RESULTS in OUT.resolve().parents: parser.error('Choose a separate output directory for GPU runs')
 marker=RESULTS/'gpu_run_directory.json'
 if RESULTS.exists() and any(RESULTS.iterdir()) and not marker.exists(): parser.error('Output directory contains unrelated results. Choose a new directory.')
 RESULTS.mkdir(parents=True,exist_ok=True)
 save(marker,dict(purpose='local GPU experiments',schema=1))
 for folder in ('configs','models','predictions','checkpoints'): (RESULTS/folder).mkdir(exist_ok=True)
 CONFIG['batch_size']=args.batch_size
 load_records(); ids=sorted(BYID)
 folds=[([ids[j] for j in tr],[ids[j] for j in te]) for tr,te in GroupKFold(5).split(ids,groups=ids)]
 train,test=folds[args.fold]
 cache_files=[OUT/f'cache/{n}.npz' for n in ids]
 if args.model=='M5': cache_files += [WAV_CACHE/f'wav_{n}.npy' for n in ids]
 missing=[str(p) for p in cache_files if not p.exists()]
 if missing: raise FileNotFoundError('Prepare acoustic caches explicitly before training. Missing: '+missing[0])
 request=dict(model=args.model,features=args.features,context=args.context,seed=args.seed,fold=args.fold,config=CONFIG,
              train=train,test=test,amp=AMP,torch=torch.__version__,numpy=np.__version__,
              targets_sha256=hashlib.sha256((OUT/'targets.json').read_bytes()).hexdigest(),
              cache_manifest=[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in cache_files],
              code_hashes={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ('run.py','architectures.py','training.py','scoring.py','runtime.py','data.py')})
 SIGNATURE=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
 config_path=RESULTS/f'configs/{args.model}_{args.features}_{args.context:g}_fold{args.fold}_seed{args.seed}.json'
 with FileLock(str(config_path)+'.lock',timeout=0):
  if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')).get('signature')!=SIGNATURE:
   raise ValueError('Saved configuration differs. Choose a new output directory; previous configuration was preserved.')
  save(config_path,dict(**request,device=str(DEVICE),signature=SIGNATURE,
                        gpu_name=torch.cuda.get_device_name(DEVICE) if DEVICE.type=='cuda' else None))
  run(args.model,args.features,args.context,args.fold,train,test,[args.seed])

if __name__=='__main__': main()
