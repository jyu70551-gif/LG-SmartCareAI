"""Train reference/improved log-mel CNNs, select on validation, evaluate untouched test once."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from stage_model import FEATURE_CONFIG, STAGES, STAGE_NAMES, StageCNN

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def metrics(y, p):
    matrix = np.zeros((4, 4), dtype=int)
    np.add.at(matrix, (y, p), 1)
    tp = matrix.diagonal()
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2*precision*recall / np.maximum(precision+recall, 1e-9)
    return {'accuracy': float(tp.sum()/max(len(y), 1)), 'macro_f1': float(f1.mean()),
        'confusion': matrix.tolist(), 'n': len(y),
        'per_class': {name: {'precision': float(precision[k]), 'recall': float(recall[k]),
                            'f1': float(f1[k]), 'support': int(matrix[k].sum())}
                      for k, name in enumerate(STAGES)}}

def augment(x, kind):
    x = x.clone()
    B, _, F, T = x.shape
    scale = x.std((-1, -2), keepdim=True, correction=0).clamp_min(.1)
    tilt = (torch.rand(B, 1, 1, 1)-.5)*(.9 if kind == 'improved' else 2.)
    x += tilt*scale*torch.linspace(-1, 1, F)[None, None, :, None]
    for b in range(B):
        fill = x[b].mean()
        for _ in range(2):
            width = np.random.randint(1, 7 if kind == 'improved' else 9)
            pos = np.random.randint(0, F-width+1); x[b, :, pos:pos+width] = fill
            width = np.random.randint(1, 20 if kind == 'improved' else 26)
            pos = np.random.randint(0, T-width+1); x[b, :, :, pos:pos+width] = fill
        x[b] = torch.roll(x[b], np.random.randint(T), -1)
    if kind == 'improved': x += torch.randn_like(x)*scale*.025
    return x

def predict(net, X, indices, batch=96):
    net.eval(); result = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch): result.append(net(X[indices[start:start+batch]]).numpy())
    return np.concatenate(result)

def calibrate(logits, y):
    values = torch.tensor(logits); labels = torch.tensor(y)
    candidates = np.geomspace(.4, 6., 81)
    losses = [float(nn.functional.cross_entropy(values / float(t), labels)) for t in candidates]
    temperature = float(candidates[int(np.argmin(losses))])
    probabilities = torch.softmax(values / temperature, 1).numpy()
    p, confidence = probabilities.argmax(1), probabilities.max(1)
    valid = []
    for threshold in np.linspace(.5, .99, 99):
        mask = confidence >= threshold
        if mask.sum() >= 50 and float((p[mask] == y[mask]).mean()) >= .98:
            valid.append((float(mask.mean()), float(threshold)))
    threshold = max(valid, key=lambda value: (value[0], -value[1]))[1] if valid else .9
    mask = confidence >= threshold
    return {'temperature': temperature, 'threshold': threshold, 'target_validation_precision': .98,
        'validation_coverage': float(mask.mean()),
        'validation_accepted_accuracy': float((p[mask] == y[mask]).mean()) if mask.any() else None,
        'validation_nll_before': float(nn.functional.cross_entropy(values, labels)),
        'validation_nll_after': min(losses), 'note': 'Validation-based threshold; not a guarantee of deployment accuracy.'}

def export_artifacts(report):
    """Keep both candidates usable, with the validation-selected model at the default path."""
    root = Path('assets/stage_cnn')
    selected = report['selected_on_validation']
    for kind in report['models']:
        value = report['models'][kind]
        weights = (Path('outputs/stage_training')/(kind+'.pt')).read_bytes()
        digest = hashlib.sha256(weights).hexdigest()
        config = {'architecture': kind, 'version': 'logmel-cnn-v1-'+digest[:10],
            'weights_sha256': digest, 'classes': STAGES, 'feature_config': FEATURE_CONFIG,
            **value['calibration'], 'test_metrics': value['test'],
            'training_recordings': report['recordings']['train'], 'validation_recordings': report['recordings']['val'],
            'test_recordings': report['recordings']['test'], 'training_config': report['training_config'],
            'unsupported': ['transition','ended','unseen_machine_domain'],
            'label_limitations': report['label_limitations']}
        for folder in [root/kind] + ([root] if kind == selected else []):
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'best.pt').write_bytes(weights)
            (folder/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print('FINAL', json.dumps({'selected': selected,
        'test': {k: v['test']['accuracy'] for k, v in report['models'].items()}}, ensure_ascii=True), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261127)
    parser.add_argument('--export-only', action='store_true', help='Re-export existing checkpoints and evaluation, without training')
    args = parser.parse_args()
    if args.export_only:
        export_artifacts(json.loads(Path('outputs/stage_training/evaluation.json').read_text(encoding='utf-8')))
        return
    torch.set_num_threads(args.threads)
    folder = Path('data/stage_cnn')
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    samples = manifest['samples']
    features = np.load(folder/'features.npy', mmap_mode='r')
    X = torch.from_numpy(np.array(features[[s['feature_index'] for s in samples]], dtype=np.float32)).unsqueeze(1)
    y = np.array([s['label'] for s in samples], dtype=np.int64); Y = torch.from_numpy(y)
    splits = {key: np.array([k for k, s in enumerate(samples) if s['split'] == key]) for key in ['train', 'val', 'test']}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not ({samples[k]['file'] for k in splits[a]} & {samples[k]['file'] for k in splits[b]})
        assert not ({samples[k]['pcm_sha256'] for k in splits[a]} & {samples[k]['pcm_sha256'] for k in splits[b]})
    out = Path('outputs/stage_training'); out.mkdir(parents=True, exist_ok=True)
    print('SPLITS', {k: len(v) for k, v in splits.items()}, flush=True)
    trained = {}
    for kind in ['baseline', 'improved']:
        seed_all(args.seed)
        net = StageCNN(kind)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=5e-5)
        counts = np.bincount(y[splits['train']], minlength=4)
        weights = len(splits['train'])/(4*counts)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32),
                                      label_smoothing=.02 if kind == 'improved' else 0.)
        history, best, stale = [], (-1., -1.), 0
        path = out/(kind+'.pt')
        for epoch in range(args.epochs):
            start = time.monotonic(); net.train(); permutation = np.random.permutation(splits['train']); total = 0.
            for pos in range(0, len(permutation), args.batch):
                indices = permutation[pos:pos+args.batch]
                xb = augment(X[indices], kind); target = Y[indices]
                opt.zero_grad(set_to_none=True)
                if kind == 'improved' and np.random.random() < .35:
                    lam = float(np.random.beta(.15, .15)); order = torch.randperm(len(indices))
                    logits = net(lam*xb + (1-lam)*xb[order])
                    loss = lam*loss_fn(logits, target)+(1-lam)*loss_fn(logits, target[order])
                else: loss = loss_fn(net(xb), target)
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step()
                total += float(loss.detach()) * len(indices)
            scheduler.step()
            logits = predict(net, X, splits['val'])
            val = metrics(y[splits['val']], logits.argmax(1))
            score = (val['macro_f1'], val['accuracy'])
            item = {'epoch': epoch+1, 'train_loss': total/len(permutation), 'val_accuracy': val['accuracy'],
                    'val_macro_f1': val['macro_f1'], 'seconds': round(time.monotonic()-start, 2)}
            history.append(item)
            if score > best:
                best, stale = score, 0
                torch.save({'net': net.state_dict(), 'architecture': kind, 'epoch': epoch+1}, path)
            else: stale += 1
            (out/(kind+'_history.json')).write_text(json.dumps(history, indent=2), encoding='utf-8')
            print(json.dumps({'model': kind, **item}), flush=True)
            if epoch >= 9 and stale >= 6: break
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        net.load_state_dict(checkpoint['net']); net.eval()
        val_logits = predict(net, X, splits['val'])
        trained[kind] = {'net': net, 'path': path, 'epoch': checkpoint['epoch'],
            'validation': metrics(y[splits['val']], val_logits.argmax(1)),
            'calibration': calibrate(val_logits, y[splits['val']]),
            'parameter_count': sum(p.numel() for p in net.parameters())}
    # Model choice is locked using validation metrics before either test score is computed.
    selected = max(trained, key=lambda k: (trained[k]['validation']['macro_f1'], trained[k]['validation']['accuracy']))
    report = {'split_unit': 'source_recording', 'test_used_for_selection': False,
        'selected_on_validation': selected, 'recordings': manifest['recordings'],
        'class_order': STAGES, 'sample_counts': {k: len(v) for k, v in splits.items()},
        'label_limitations': manifest['label_limitations'], 'training_config': vars(args), 'models': {}}
    for kind, value in trained.items():
        logits = predict(value['net'], X, splits['test'])
        proba = torch.softmax(torch.from_numpy(logits)/value['calibration']['temperature'], 1).numpy()
        p, confidence = proba.argmax(1), proba.max(1)
        mask = confidence >= value['calibration']['threshold']
        test = metrics(y[splits['test']], p)
        test['selective_coverage'] = float(mask.mean())
        test['selective_accuracy'] = float((p[mask] == y[splits['test']][mask]).mean()) if mask.any() else None
        test['per_recording'] = {name: metrics(y[indices], p[np.isin(splits['test'], indices)])
            for name in manifest['recordings']['test']
            if len(indices := np.array([k for k in splits['test'] if samples[k]['file'] == name]))}
        report['models'][kind] = {'validation': value['validation'], 'test': test,
            'calibration': value['calibration'], 'best_epoch': value['epoch'], 'parameter_count': value['parameter_count']}
        with (out/(kind+'_test_predictions.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f); writer.writerow(['recording','clip','truth','prediction','score','accepted'])
            for local, k in enumerate(splits['test']):
                writer.writerow([samples[k]['file'], samples[k]['clip_name'], STAGES[y[k]], STAGES[p[local]],
                                 float(confidence[local]), bool(mask[local])])
    (out/'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    export_artifacts(report)

if __name__ == '__main__': main()
