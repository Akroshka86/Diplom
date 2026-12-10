"""Device-aware neural fitting with epoch checkpoints and resumable RNG state."""
import json,random,time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from architectures import Network
from runtime import autocast,cpu_tree,atomic_checkpoint,gpu_memory

def fit_network(data, train, validation, arch, context, seed, epochs, config,
                labels, dataset_type, mean, scale, device, amp, checkpoint=None,
                resume=False, signature=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    model=Network(arch,len(mean)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=amp and device.type=='cuda')
    weights=[]
    for head,classes in enumerate(labels):
        target=np.concatenate([data[n][2][:,head] for n in train]); target=target[target>=0]
        frequency=np.bincount(target,minlength=len(classes))
        weight=np.minimum(np.sqrt(len(target)/np.maximum(frequency,1)),10)
        weights.append(torch.tensor(weight/weight.mean(),dtype=torch.float32,device=device))
    dataset=dataset_type(data,train,mean,scale,context,True)
    valid=dataset_type(data,validation,mean,scale,context,True) if validation else None
    history=[]; best=float('inf'); best_state=None; best_epoch=0; bad=0; first_epoch=0; prior_seconds=0.
    if checkpoint and checkpoint.exists():
        if not resume: raise FileExistsError(f'Checkpoint exists; use --resume: {checkpoint}')
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if payload['signature']!=signature: raise ValueError('Checkpoint configuration/data mismatch')
        if payload.get('completed'): return payload['result']
        model.load_state_dict(payload['model']); optimizer.load_state_dict(payload['optimizer']); scaler.load_state_dict(payload['scaler'])
        history=payload['history']; best=payload['best']; best_state=payload['best_state']; best_epoch=payload['best_epoch']; bad=payload['bad']; first_epoch=payload['epoch']; prior_seconds=payload['training_seconds']
        random.setstate(payload['python_rng']); np.random.set_state(payload['numpy_rng']); torch.set_rng_state(payload['torch_rng'])
        if device.type=='cuda' and payload['cuda_rng'] and len(payload['cuda_rng'])==torch.cuda.device_count(): torch.cuda.set_rng_state_all(payload['cuda_rng'])
    log_path=checkpoint.with_suffix('.jsonl') if checkpoint else None
    if log_path:
        log_path.parent.mkdir(parents=True,exist_ok=True)
        log_path.write_text(''.join(json.dumps(row)+'\n' for row in history),encoding='utf-8')
    started=time.perf_counter(); max_epochs=epochs or config['max_epochs']
    for epoch in range(first_epoch,max_epochs):
        if valid and bad>=config['patience']: break
        epoch_start=time.perf_counter()
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        model.train(); indices=np.random.permutation(len(dataset))[:config['max_training_windows_per_epoch']]
        loader=torch.utils.data.DataLoader(torch.utils.data.Subset(dataset,indices),batch_size=config['batch_size'],pin_memory=device.type=='cuda')
        losses=[]
        for x,y,_,_ in loader:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device,amp):
                logits=model(x); loss=0
                for head in range(2):
                    mask=y[:,head]>=0
                    if mask.any(): loss=loss+nn.functional.cross_entropy(logits[head][mask],y[mask,head],weight=weights[head])
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),1)
            scaler.step(optimizer); scaler.update(); losses.append(loss.detach())
        value=torch.stack(losses).mean().item(); validation_loss=None; validation_f1=None; improved=False
        if valid:
            model.eval(); total=torch.zeros((),device=device); size=0; gold=[]; predicted=[]
            with torch.inference_mode():
                for x,y,_,_ in torch.utils.data.DataLoader(valid,batch_size=config['batch_size'],pin_memory=device.type=='cuda'):
                    x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
                    with autocast(device,amp): logits=model(x)
                    for head in range(2):
                        mask=y[:,head]>=0
                        if mask.any():
                            total+=nn.functional.cross_entropy(logits[head][mask].float(),y[mask,head],weight=weights[head],reduction='sum')
                            size+=int(mask.sum())
                            if head==0: gold.append(y[mask,head].cpu().numpy()); predicted.append(logits[head][mask].argmax(1).cpu().numpy())
            validation_loss=total.item()/max(1,size)
            if gold:
                g=np.concatenate(gold); p=np.concatenate(predicted); classes=sorted(set(g)-{0})
                validation_f1=float(f1_score(g,p,labels=classes,average='macro',zero_division=0)) if classes else None
            improved=validation_loss<best-1e-5
            if improved: best=validation_loss; best_state=cpu_tree(model.state_dict()); best_epoch=epoch+1; bad=0
            else: bad+=1
        if device.type=='cuda': torch.cuda.synchronize(device)
        history.append(dict(epoch=epoch+1,train_loss=value,validation_loss=validation_loss,
                            validation_frame_macro_f1=validation_f1,epoch_seconds=time.perf_counter()-epoch_start,
                            device=str(device),amp=amp and device.type=='cuda',**gpu_memory(device)))
        if log_path:
            with log_path.open('a',encoding='utf-8') as stream: stream.write(json.dumps(history[-1])+'\n')
        print(json.dumps(history[-1]),flush=True)
        payload=dict(signature=signature,epoch=epoch+1,model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,
                     best=best,best_state=best_state,best_epoch=best_epoch,bad=bad,training_seconds=prior_seconds+time.perf_counter()-started,
                     python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],completed=False)
        if checkpoint:
            atomic_checkpoint(checkpoint,payload)
            if improved: atomic_checkpoint(checkpoint.with_name(checkpoint.stem+'_best.pt'),payload)
    state=best_state if valid else cpu_tree(model.state_dict())
    result=dict(arch=arch,state=state,dim=len(mean),mean=mean,scale=scale,context=context,
                epochs=best_epoch if valid else max_epochs,history=history,parameters=sum(p.numel() for p in model.parameters()),
                training_seconds=prior_seconds+time.perf_counter()-started,device=str(device),amp=amp and device.type=='cuda',best_metric='validation_loss' if valid else None)
    if checkpoint:
        payload.update(completed=True,result=result)
        atomic_checkpoint(checkpoint,payload)
    return result
