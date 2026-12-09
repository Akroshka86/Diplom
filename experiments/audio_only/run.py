"""Nested grouped comparisons. Predictions always cover the entire waveform."""
import argparse,json,time,random,platform
from pathlib import Path
from copy import deepcopy
import joblib,numpy as np,torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from data import OUT,SIGN,PAUSE,STEP,save
from architectures import Network,columns,windows,forest_features
from scoring import decode,counts,summarize,inside

torch.set_num_threads(2)
RECORDS=json.loads((OUT/'targets.json').read_text(encoding='utf-8'))
BYID={r['id']:r for r in RECORDS}
LABELS=[SIGN,PAUSE]
CONFIG=dict(outer_folds=5,inner_folds=1,seeds=[17,29,43],max_epochs=12,patience=3,
            batch_size=128,max_training_windows_per_epoch=6000,lr=.003,weight_decay=.001,
            thresholds=[.35,.5,.65],frame_seconds=.02,prediction_seconds=.04,context_seconds=[.3,1.,3.],
            width=32,forest_trees=80,forest_min_leaf=3)

def arrays(ids,feature,arch):
 result={}
 for n in ids:
  x=np.load(OUT/f'cache/{n}.npz')['acoustic'][:,columns(feature)]
  if arch=='M5': x=np.load(OUT/f'cache/wav_{n}.npy')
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

def fit(data,train,validation,arch,context,seed,epochs=None):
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
 model=Network(arch,len(mean)); optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
 weights=[]
 for h,labels in enumerate(LABELS):
  target=np.concatenate([data[n][2][:,h] for n in train]); target=target[target>=0]
  freq=np.bincount(target,minlength=len(labels)); w=np.sqrt(len(target)/np.maximum(freq,1)); w=np.minimum(w,10); w/=w.mean()
  weights.append(torch.tensor(w,dtype=torch.float32))
 dataset=WindowData(data,train,mean,scale,context,True)
 valid=WindowData(data,validation,mean,scale,context,True) if validation else None
 best=float('inf'); state=None; bad=0; best_epoch=1; history=[]
 for epoch in range(epochs or CONFIG['max_epochs']):
  model.train(); indices=np.random.permutation(len(dataset))[:CONFIG['max_training_windows_per_epoch']]
  loader=torch.utils.data.DataLoader(torch.utils.data.Subset(dataset,indices),batch_size=128,shuffle=False)
  losses=[]
  for x,y,_,_ in loader:
   optimizer.zero_grad(); logits=model(x); loss=0
   for h in range(2):
    mask=y[:,h]>=0
    if mask.any(): loss=loss+nn.functional.cross_entropy(logits[h][mask],y[mask,h],weight=weights[h])
   loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); optimizer.step(); losses.append(loss.item())
  value=float(np.mean(losses)); validation_loss=None
  if valid:
   model.eval(); total=0.; size=0
   with torch.inference_mode():
    for x,y,_,_ in torch.utils.data.DataLoader(valid,batch_size=256):
     logits=model(x)
     for h in range(2):
      mask=y[:,h]>=0
      if mask.any(): total+=nn.functional.cross_entropy(logits[h][mask],y[mask,h],weight=weights[h],reduction='sum').item(); size+=int(mask.sum())
   validation_loss=total/max(1,size)
   if validation_loss<best-1e-5: best=validation_loss; state=deepcopy(model.state_dict()); best_epoch=epoch+1; bad=0
   else: bad+=1
  history.append(dict(epoch=epoch+1,train_loss=value,validation_loss=validation_loss))
  if valid and bad>=CONFIG['patience']: break
 if valid: model.load_state_dict(state)
 else: best_epoch=epochs
 return dict(arch=arch,state=model.state_dict(),dim=len(mean),mean=mean,scale=scale,context=context,epochs=best_epoch,history=history,parameters=sum(p.numel() for p in model.parameters()),training_seconds=time.perf_counter()-started)

def probabilities(bundle,data,ids):
 result={n:[np.zeros((len(data[n][1]),len(labels)),dtype='float32') for labels in LABELS] for n in ids}
 if bundle['arch']=='M1':
  for n in ids:
   win,_=windows((data[n][0]-bundle['mean'])/bundle['scale'],bundle['context']); x=forest_features(win)
   for h,model in enumerate(bundle['models']): result[n][h][:,model.classes_]=model.predict_proba(x)
 else:
  model=Network(bundle['arch'],bundle['dim']); model.load_state_dict(bundle['state']); model.eval()
  ds=WindowData(data,ids,bundle['mean'],bundle['scale'],bundle['context'],False)
  with torch.inference_mode():
   for x,_,ns,ii in torch.utils.data.DataLoader(ds,batch_size=256):
    ps=[v.softmax(1).numpy() for v in model(x)]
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
 name=f'{arch}_{feature}_{context:g}_fold{fold}'; path=OUT/f'predictions/{name}.json'
 if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
 data=arrays(train+test,feature,arch)
 # Deterministic recording-group split inside the outer training set.
 inner_train=[n for i,n in enumerate(sorted(train)) if i%4!=0]; inner_valid=[n for i,n in enumerate(sorted(train)) if i%4==0]
 chosen=fit(data,inner_train,inner_valid,arch,context,17)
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
  bundle=fit(data,train,[],arch,context,seed,epochs=chosen['epochs']); bundle.update(thresholds=thresholds,feature=feature)
  model_path=OUT/f'models/{name}_seed{seed}.joblib'; joblib.dump(bundle,model_path,compress=3)
  start=time.perf_counter(); probs=probabilities(bundle,data,test); elapsed=time.perf_counter()-start
  metric,raw,per_record=evaluate_probs(probs,data,test,thresholds)
  tolerance={str(t):evaluate_probs(probs,data,test,thresholds,t)[0] for t in (.05,.2)}
  runs.append(dict(seed=seed,metrics=metric,tolerance=tolerance,predictions=raw,record_counts=per_record,
                   parameters=bundle['parameters'],epochs=bundle['epochs'],training_seconds=bundle['training_seconds'],inference_seconds=elapsed,model_bytes=model_path.stat().st_size,history=bundle.get('history',[])))
 result=dict(architecture=arch,features=feature,context=context,fold=fold,train=train,test=test,
             inner_train=inner_train,inner_validation=inner_valid,inner_scores=inner_scores,inner_history=chosen.get('history',[]),thresholds=thresholds,runs=runs)
 save(path,result); print('completed',name,flush=True); return result

def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
 ids=sorted(BYID)
 if args.smoke:
  CONFIG.update(max_epochs=1,max_training_windows_per_epoch=256)
  for arch in ('M1','M2','M3','M4','M5'):
   data=arrays([1,2], 'F4',arch); model=fit(data,[1],[2],arch,1,17,epochs=1)
   probs=probabilities(model,data,[2]); metrics,_,_=evaluate_probs(probs,data,[2],[.5,.5]); assert len(metrics)==2
   print('smoke',arch,'OK',flush=True)
  save(OUT/'smoke.json',dict(status='passed',architectures=['M1','M2','M3','M4','M5'])); return
 folds=[]
 for i,(tr,te) in enumerate(GroupKFold(5).split(ids,groups=ids)):
  folds.append((i,[ids[j] for j in tr],[ids[j] for j in te]))
 save(OUT/'configs/protocol.json',dict(**CONFIG,folds=folds,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__))
 all_results=[]
 for arch in ('M1','M2','M3','M4','M5'):
  for fold,train,test in folds: all_results.append(run(arch,'F4',1.,fold,train,test,[17] if arch=='M1' else CONFIG['seeds']))
 ranking={arch:np.mean([r['inner_scores'][0] for r in all_results if r['architecture']==arch]) for arch in ('M1','M2','M3','M4')}
 selected=sorted(ranking,key=ranking.get,reverse=True)[:2]
 save(OUT/'configs/ablation_selection.json',dict(ranking=ranking,selected=selected,basis='inner validation only'))
 for arch in selected:
  for feature in ('F1','F2','F3'):
   for fold,train,test in folds: all_results.append(run(arch,feature,1.,fold,train,test,[17] if arch=='M1' else CONFIG['seeds']))
 for arch in ('M2','M3'):
  for context in (.3,3.):
   for fold,train,test in folds: all_results.append(run(arch,'F4',context,fold,train,test,CONFIG['seeds']))
 save(OUT/'metrics.json',all_results)

if __name__=='__main__': main()
