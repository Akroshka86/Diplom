"""One-to-one temporal event scoring, including wrong-class matches."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from data import SIGN,PAUSE

def family(s): return s[0] if len(s)==2 and s[0] in 'FRA' and s[1] in 'LMH' else s

def decode(prob,times,labels,threshold,head):
 confidence=1-prob[:,0]; kind=np.argmax(prob[:,1:],axis=1)+1
 active=np.where(confidence>=threshold,kind,0)
 events=[]; start=0
 for end in range(1,len(active)+1):
  if end<len(active) and active[end]==active[start]: continue
  if active[start]:
   peak=start+np.argmax(confidence[start:end]); a=max(0,times[start]-.02); b=times[end-1]+.02
   events.append(dict(time=float(times[peak]),start=float(a),end=float(b),label=labels[active[start]],confidence=float(prob[peak,active[start]])))
  start=end
 return events

def inside(t,coverage): return any(a<=t<=b for a,b in coverage)

def counts(gold,pred,labels,tolerance):
 table={c:[0,0,0,0] for c in labels[1:]}; confusion={}; errors=[]; matched=[]
 if gold and pred:
  distance=np.abs(np.array([e['time'] for e in gold])[:,None]-np.array([e['time'] for e in pred])[None,:])
  cost=np.where(distance<=tolerance,distance,1e6)
  ii,jj=linear_sum_assignment(cost)
  matched=[(int(i),int(j)) for i,j in zip(ii,jj) if distance[i,j]<=tolerance]
 gi={i for i,j in matched}; pj={j for i,j in matched}
 for g in gold: table[g['label']][3]+=1
 pairs=[(gold[i],pred[j]) for i,j in matched]+[(g,None) for i,g in enumerate(gold) if i not in gi]+[(None,p) for j,p in enumerate(pred) if j not in pj]
 for g,p in pairs:
  a=g['label'] if g else 'miss'; b=p['label'] if p else 'miss'
  confusion[a+'|'+b]=confusion.get(a+'|'+b,0)+1
  if g and p and a==b: table[a][0]+=1
  else:
   if g: table[a][2]+=1
   if p: table[b][1]+=1
   errors.append(dict(gold=g,predicted=p))
 return dict(table=table,confusion=confusion,errors=errors,detection=[len(matched),len(pred)-len(matched),len(gold)-len(matched)],
             boundary_errors=[abs(gold[i][k]-pred[j][k]) for i,j in matched for k in ('start','end')])

def summarize(items):
 labels=items[0]['table']; total={c:np.sum([r['table'][c] for r in items],axis=0).tolist() for c in labels}
 def prf(v):
  tp,fp,fn=v[:3]; return dict(precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
 classes={c:dict(**prf(v),support=v[3]) for c,v in total.items()}
 defined=[v['f1'] for v in classes.values() if v['support']>0]
 boundary=[e for r in items for e in r['boundary_errors']]
 return dict(macro_f1=float(np.mean(defined)) if defined else None,micro=prf(np.sum(list(total.values()),axis=0)),
             detection=prf(np.sum([r['detection'] for r in items],axis=0)),per_class=classes,
             boundary_mae=float(np.mean(boundary)) if boundary else None)
