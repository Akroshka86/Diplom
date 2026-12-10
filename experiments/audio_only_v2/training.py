"""Explicitly invoked fitting. No fitting, data loading or CUDA allocation on import."""
import json
import random
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from experiments.audio_only.runtime import autocast, atomic_checkpoint, cpu_tree, gpu_memory
from .common import save
from .dataset import Normalizer, Windows, samples, window
from .models import Network, forest_features
from .metrics import classification


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)


def labels_for(task):
    return ['S', 'F'] if task == 'oracle' else ['NONE', 'EVENT'] if task == 'detector' else ['NONE', 'S', 'F']


def save_bundle(path, bundle):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    joblib.dump(cpu_tree(bundle), tmp, compress=3)
    tmp.replace(path)


def tensor_probabilities(model, dataset, config, device):
    result = []
    model.eval()
    with torch.inference_mode():
        loader = torch.utils.data.DataLoader(dataset, batch_size=config['batch_size'], pin_memory=device.type == 'cuda')
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            with autocast(device, config['amp']):
                logits = model(x)
            result.append(logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(result) if result else np.empty((0, model.output.out_features), dtype=np.float32)


def predict(bundle, raw_arrays, rows, device):
    config = bundle['config']
    normalizer = Normalizer.restore(bundle['normalizer'])
    arrays = {n: normalizer.transform(x) for n, x in raw_arrays.items()}
    dataset = Windows(arrays, rows, config)
    if bundle['architecture'] != 'M1':
        model = Network(config, bundle['dim'], len(bundle['labels'])).to(device)
        model.load_state_dict(bundle['state'])
        return tensor_probabilities(model, dataset, config, device)
    result = np.zeros((len(rows), len(bundle['labels'])), dtype=np.float32)
    for start in range(0, len(rows), config['batch_size']):
        block = rows[start:start+config['batch_size']]
        x = np.stack([window(arrays[n], c, config['context'], config['frame_seconds']) for n, c, _ in block])
        result[start:start+len(block), bundle['forest'].classes_] = bundle['forest'].predict_proba(forest_features(x))
    return result


def balanced_subset(rows, size, seed):
    if not 100 <= size <= 200:
        raise ValueError('Overfit test requires 100–200 labelled windows')
    rng = np.random.default_rng(seed)
    labels = sorted({r[2] for r in rows})
    if len(rows) < size:
        raise ValueError('Too few windows for overfit test')
    selected = []
    for label in labels:
        indices = [i for i, row in enumerate(rows) if row[2] == label]
        take = min(len(indices), size // len(labels))
        selected.extend(rng.choice(indices, take, replace=False).tolist())
    remaining = sorted(set(range(len(rows)))-set(selected))
    selected += rng.choice(remaining, size-len(selected), replace=False).tolist()
    return [rows[i] for i in sorted(selected)]


def fit(raw_arrays, records, train_ids, valid_ids, config, task, seed, directory,
        signature, device, resume=False, fixed_epochs=None, overfit=False, lr_schedule=None):
    """Called only by user-run training CLI; checkpoints include optimizer and RNG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory/'last.pt'
    artifact = directory/'model.joblib'
    if artifact.exists():
        bundle = joblib.load(artifact)
        if bundle['signature'] != signature:
            raise ValueError('Completed stage signature mismatch')
        return bundle
    labels = labels_for(task)
    class_map = config['class_mapping']
    train_arrays = {n: raw_arrays[n] for n in train_ids}
    train_rows, train_stats = samples(records, train_arrays, config, task, class_map=class_map)
    valid_rows, valid_stats = samples(records, {n: raw_arrays[n] for n in valid_ids}, config, task, class_map=class_map)
    if overfit:
        train_rows = balanced_subset(train_rows, config['overfit_size'], seed)
        valid_rows = train_rows.copy()
    y = np.array([row[2] for row in train_rows])
    if set(y.tolist()) != set(range(len(labels))):
        raise ValueError(f'Train split must contain every task class: {labels}; counts={np.bincount(y, minlength=len(labels)).tolist()}')
    if valid_rows and set(r[2] for r in valid_rows) != set(range(len(labels))):
        raise ValueError('Inner validation lacks a class; define another inner split without inspecting outer test')
    if not fixed_epochs and not valid_rows:
        raise ValueError('Inner fitting needs validation; outer refit needs fixed_epochs')
    masks = {n: np.zeros(len(x), bool) for n, x in train_arrays.items()}
    for n, center, _ in train_rows:
        masks[n][center] = True
    normalizer = Normalizer(config['features'], config['architecture'] == 'M5').fit(train_arrays, masks)
    arrays = {n: normalizer.transform(x) for n, x in raw_arrays.items()}
    dataset, validation = Windows(arrays, train_rows, config), Windows(arrays, valid_rows, config)
    frequencies = np.bincount(y, minlength=len(labels))
    save(directory/'window_counts.json', dict(train=train_stats, validation=valid_stats, fitted_counts=dict(zip(labels, frequencies.tolist())),
                                             fitted_windows=len(train_rows), overfit=overfit,
                                             overfit_rows=[list(r) for r in train_rows] if overfit else None))
    seed_all(seed, device)
    common = dict(signature=signature, architecture=config['architecture'], config=config, task=task,
                  labels=labels, dim=next(iter(arrays.values())).shape[1], normalizer=normalizer.state())
    if config['architecture'] == 'M1':
        start = time.perf_counter()
        train_x = np.stack([forest_features(window(arrays[n], c, config['context'])[None])[0] for n, c, _ in train_rows])
        if config['balance'] == 'sampler':
            weights = 1/frequencies[y]
            ix = np.random.choice(len(y), len(y), replace=True, p=weights/weights.sum())
            train_x, y = train_x[ix], y[ix]
        forest = RandomForestClassifier(n_estimators=config['forest_trees'], min_samples_leaf=config['forest_min_leaf'],
                   class_weight='balanced_subsample' if config['balance'] == 'weights' else None, n_jobs=2, random_state=seed)
        forest.fit(train_x, y)
        bundle = dict(common, forest=forest, best_epoch=1, history=[], seconds=time.perf_counter()-start, parameters=None)
        save_bundle(artifact, bundle)
        return bundle
    model = Network(config, common['dim'], len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=config['scheduler_factor'],
                 patience=config['scheduler_patience'], min_lr=config['min_lr']) if config['scheduler'] == 'plateau' and valid_rows else None
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'] and device.type == 'cuda')
    weight = torch.tensor(len(y)/(len(labels)*frequencies), dtype=torch.float32, device=device) if config['balance'] == 'weights' else None
    history, first, best_epoch, bad, best_score, best_loss, best_state, elapsed = [], 0, 0, 0, -1., float('inf'), None, 0.
    if checkpoint.exists():
        if not resume:
            raise FileExistsError('Interrupted stage found. Pass --resume.')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if payload['signature'] != signature:
            raise ValueError('Checkpoint/configuration mismatch')
        if payload.get('completed'):
            save_bundle(artifact, payload['bundle'])
            return payload['bundle']
        model.load_state_dict(payload['state'])
        optimizer.load_state_dict(payload['optimizer'])
        scaler.load_state_dict(payload['scaler'])
        if scheduler and payload['scheduler'] is not None:
            scheduler.load_state_dict(payload['scheduler'])
        history, first, best_epoch, bad = payload['history'], payload['epoch'], payload['best_epoch'], payload['bad']
        best_score, best_loss, best_state, elapsed = payload['best_score'], payload['best_loss'], payload['best_state'], payload['seconds']
        random.setstate(payload['python_rng']); np.random.set_state(payload['numpy_rng']); torch.set_rng_state(payload['torch_rng'])
        if device.type == 'cuda' and payload['cuda_rng']:
            torch.cuda.set_rng_state_all(payload['cuda_rng'])
    log_path = directory/'epochs.jsonl'
    log_path.write_text(''.join(json.dumps(r)+'\n' for r in history), encoding='utf-8')
    started = time.perf_counter()
    max_epochs = fixed_epochs or config['max_epochs']
    for epoch in range(first, max_epochs):
        if valid_rows and bad >= config['patience'] and not overfit:
            break
        epoch_start = time.perf_counter()
        if lr_schedule:
            for group in optimizer.param_groups:
                group['lr'] = lr_schedule[min(epoch, len(lr_schedule)-1)]
        learning_rate_used = optimizer.param_groups[0]['lr']
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        limit = min(len(dataset), config['max_windows_per_epoch'] or len(dataset))
        if config['balance'] == 'sampler':
            sampler = torch.utils.data.WeightedRandomSampler(1/frequencies[y], limit, replacement=True)
        else:
            sampler = np.random.permutation(len(dataset))[:limit].tolist()
        loader = torch.utils.data.DataLoader(dataset, batch_size=config['batch_size'], sampler=sampler,
                                            pin_memory=device.type == 'cuda')
        numerator = torch.zeros((), device=device)
        denominator = torch.zeros((), device=device)
        for x, target in loader:
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, config['amp']):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, target, weight=weight, ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip'])
            scaler.step(optimizer); scaler.update()
            size = weight[target].sum() if weight is not None else len(target)
            numerator += loss.detach()*size
            denominator += size
        val_metrics, val_loss = None, None
        improved = False
        if valid_rows:
            probabilities = tensor_probabilities(model, validation, config, device)
            truth = np.array([r[2] for r in valid_rows])
            # Unweighted validation NLL; selection is target macro-F1, not this loss.
            val_loss = float(-np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-12, 1)).mean())
            val_metrics = classification(truth, probabilities.argmax(1), labels, ['S', 'F'] if task == 'detection' else labels)
            score = val_metrics['macro_f1']
            improved = score > best_score+1e-6 or (abs(score-best_score) <= 1e-6 and val_loss < best_loss-1e-5)
            if improved:
                best_score, best_loss, best_state, best_epoch, bad = score, val_loss, cpu_tree(model.state_dict()), epoch+1, 0
            else:
                bad += 1
            if scheduler:
                scheduler.step(score)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        row = dict(epoch=epoch+1, train_loss=float((numerator/denominator).item()), validation_loss=val_loss,
                   validation=val_metrics, learning_rate=learning_rate_used,
                   next_learning_rate=optimizer.param_groups[0]['lr'], seconds=time.perf_counter()-epoch_start,
                   device=str(device), amp=config['amp'], **gpu_memory(device))
        history.append(row)
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        print(json.dumps({k: row[k] for k in ('epoch', 'train_loss', 'validation_loss', 'seconds')}), flush=True)
        payload = dict(signature=signature, epoch=epoch+1, state=model.state_dict(), optimizer=optimizer.state_dict(),
                       scaler=scaler.state_dict(), scheduler=scheduler.state_dict() if scheduler else None, history=history,
                       best_score=best_score, best_loss=best_loss, best_epoch=best_epoch, best_state=best_state, bad=bad,
                       seconds=elapsed+time.perf_counter()-started, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                       torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [], completed=False)
        atomic_checkpoint(checkpoint, payload)
        if improved:
            atomic_checkpoint(directory/'best.pt', payload)
    state = best_state if valid_rows else cpu_tree(model.state_dict())
    bundle = dict(common, state=state, best_epoch=best_epoch if valid_rows else max_epochs, history=history,
                  seconds=elapsed+time.perf_counter()-started, parameters=sum(p.numel() for p in model.parameters()))
    payload.update(completed=True, bundle=bundle)
    atomic_checkpoint(checkpoint, payload)
    save_bundle(artifact, bundle)
    return bundle
