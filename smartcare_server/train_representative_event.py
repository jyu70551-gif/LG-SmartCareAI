"""Joint mutually exclusive 10s representatives; reference-shared background-held-out development."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from detector import Detector
from audio_model_utils import sha,reference_wave,pcm,repeat_to_length
from representative_features import extract
from representative_event import RepresentativeHead,LABELS,ARCHITECTURE



def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);ap.add_argument('--epochs',type=int,default=30);args=ap.parse_args()
    if not 1<=args.epochs<=50:raise ValueError('Epochs must be 1-50')
    root=Path(args.data_root);out=root/'outputs/larco_eval/representative_joint_v1';out.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(20261209);started=time.time()
    assets=root/'outputs/larco_eval/high_label_stage_review_v1/spectral/encoder_assets';det=Detector(assets)
    pack=root/'outputs/normal_cycle_waveforms_20261208/reference_model_pack_20261209';catalog=json.loads((pack/'manifest.json').read_text(encoding='utf8'))
    reference_ids={'inlet_hiss':['water'],'unbalance_knock':['unbalance_bosch','unbalance_beko'],
                   'rattle_buzz':['lg_9'],'coin_hits':['metal_samsung'],'snag_squeal':['squeak']}
    refs={};refmeta=[]
    for label,ids in reference_ids.items():
        refs[label]=[]
        for identity in ids:
            ref=next(r for r in catalog['references'] if r['id']==identity);path=pack/ref['original_url'];assert sha(path)==ref['source_sha256']
            wave=reference_wave(path);interval=[0,len(wave)/16000]
            if identity=='metal_samsung':wave=wave[2*16000:13*16000];interval=[2,13]
            refs[label].append((identity,wave))
            refmeta.append(dict(id=identity,label=label,source_sha256=sha(path),interval_s=interval,path=str(path),source_reused_across_splits=True))
    manifests={}
    for name in ['dataset_manifest_train_validation.json','dataset_manifest_test.json']:
        manifests.update(json.loads((root/'outputs/larco_eval/model_finetune'/name).read_text(encoding='utf8'))['samples'])
    sources={s:{r['source_recording'] for r in rs} for s,rs in manifests.items()}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:assert not sources[a]&sources[b]
    datasets={};recipes=[]
    for si,split in enumerate(['train','validation','test']):
        rng=np.random.default_rng(20261209+si)
        file='dataset_test.npz' if split=='test' else 'dataset_train_validation.npz'
        with np.load(root/'outputs/larco_eval/model_finetune'/file) as z:targets=z[split+'_y'].astype(bool)
        cache=np.load(root/f'outputs/larco_eval/panns_transfer/{split}_pcm16.npy',mmap_mode='r')
        clean=np.flatnonzero(~targets[:,:,:6].any((1,2)));waves=[];ys=[]
        for index in clean:
            waves.append(cache[index].astype(np.float32)/32768);ys.append(0)
        count=192 if split=='train' else 64
        for label,bank in refs.items():
            for i in range(count):
                index=int(rng.choice(clean));bg=cache[index].astype(np.float64)/32768
                identity,original=bank[int(rng.integers(len(bank)))];length=int(rng.integers(6*16000,10*16000+1))
                if len(original)>=length:
                    start=int(rng.integers(0,len(original)-length+1));signal=original[start:start+length].copy()
                else:
                    signal,_=repeat_to_length(original,length);start=0
                offset=int(rng.integers(0,160000-length+1));level=float(rng.choice([-6,0,6,12]))
                scale=np.sqrt(np.mean(bg[offset:offset+length]**2)+1e-12)/np.sqrt(np.mean(signal**2)+1e-12)*10**(level/20)
                mixed=bg.copy();mixed[offset:offset+length]+=signal*scale
                gain=min(10**(float(rng.uniform(-5,3))/20),.95/max(abs(mixed).max(),abs(bg).max(),1e-6))
                waves.append(pcm(mixed*gain).astype(np.float32)/32768);ys.append(LABELS.index(label))
                # Exact paired background is normal, rather than another event's positive.
                if i%4==0:waves.append(pcm(bg*gain).astype(np.float32)/32768);ys.append(0)
                recipes.append(dict(split=split,label=label,reference=identity,reference_crop_start_s=start/16000,
                                    component_seconds=length/16000,background_index=index,source_recording=manifests[split][index]['source_recording'],
                                    snr_db=level,offset_s=offset/16000,gain=gain))
        # No real verified bearing source is available. Keep this category explicitly synthetic.
        # Existing rattle recipes supplement the real LG example; old coin/friction positives do not enter.
        for label in ['bearing_wear','rattle_buzz']:
            c=5 if label=='bearing_wear' else 2
            selected=np.flatnonzero(targets[:,:,c].any(1)&~targets[:,:,3].any(1)&~targets[:,:,4].any(1))
            for index in selected:
                waves.append(cache[index].astype(np.float32)/32768);ys.append(LABELS.index(label))
        h,e=extract(det,np.stack(waves));datasets[split]=dict(h=h,e=e,y=torch.tensor(ys,dtype=torch.long))
        print('JOINT_DATA',split,len(ys),{LABELS[k]:ys.count(k) for k in range(len(LABELS))},flush=True)
    mean=datasets['train']['e'].mean(0);sd=datasets['train']['e'].std(0,correction=0).clamp_min(.05)
    for d in datasets.values():d['e']=(d['e']-mean)/sd
    model=RepresentativeHead();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    def predict(d):
        model.eval()
        with torch.no_grad():return torch.cat([model(d['h'][a:a+48],d['e'][a:a+48]).softmax(-1) for a in range(0,len(d['y']),48)]).numpy()
    def evaluate(split):
        d=datasets[split];p=predict(d);truth=d['y'].numpy();pred=p.argmax(1);matrix=np.zeros((7,7),int)
        for a,b in zip(truth,pred):matrix[a,b]+=1
        tp=np.diag(matrix);f1=2*tp/np.maximum(matrix.sum(0)+matrix.sum(1),1)
        confidence=p.max(1);margin=np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2];accepted=(confidence>=.6)&(margin>=.1)
        return dict(samples=len(truth),argmax_accuracy=float((pred==truth).mean()),macro_f1=float(f1.mean()),confusion_matrix=matrix.tolist(),
                    accepted_samples=int(accepted.sum()),accepted_correct=int(((pred==truth)&accepted).sum()),
                    normal_samples=int((truth==0).sum()),normal_misclassified_as_event=int(((truth==0)&(pred!=0)&accepted).sum()),
                    per_class_f1={k:float(v) for k,v in zip(LABELS,f1)})
    train=datasets['train'];rng=np.random.default_rng(412);groups=[np.flatnonzero(train['y'].numpy()==k) for k in range(7)]
    best=None;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();losses=[]
        for step in range(40):
            ix=np.concatenate([rng.choice(g,8,replace=len(g)<8) for g in groups]);rng.shuffle(ix)
            logits=model(train['h'][ix],train['e'][ix]);loss=F.cross_entropy(logits,train['y'][ix],label_smoothing=.03)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        val=evaluate('validation');key=(val['macro_f1']-.5*val['normal_misclassified_as_event']/max(val['normal_samples'],1),-epoch)
        if best is None or key>best[0]:best=(key,epoch,copy.deepcopy(model.state_dict()))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation=val))
        print('JOINT_EPOCH',epoch,'f1',round(val['macro_f1'],4),'normal_fp',val['normal_misclassified_as_event'],flush=True)
    model.load_state_dict(best[2]);torch.save(model.state_dict(),out/'model.pt');np.savez(out/'normalization.npz',mean=mean.numpy(),sd=sd.numpy())
    config=dict(architecture=ARCHITECTURE,labels=LABELS,selected_epoch=best[1],weights_sha256=sha(out/'model.pt'),normalization_sha256=sha(out/'normalization.npz'),
                encoder_assets={k:sha(assets/k) for k in ['best.pt','norm.npz','postproc.json']},references=refmeta,
                decision=dict(min_probability=.6,min_margin=.1,window_s=10,representatives_per_window=1,minimum_count=3,horizon_windows=5),
                context='Sound characteristics within 10s are shared features. External stage estimates are display-only in this joint branch; no duplicated hard phase gate.',
                exclusions=['Bosch metal','artificial coin positives','legacy squeak positives'],
                limitations=['Positive reference originals are reused across train/validation/test backgrounds; these are development results, not unseen-source generalization.',
                             'Bearing remains synthetic-only; rattle combines one LG example and older synthetic clips.',
                             'Exactly one foreground reference class is inserted per new training example; real simultaneous events are not exhaustively represented.',
                             'A single representative intentionally loses secondary sounds within the same 10s.',
                             'Normal backgrounds use old annotations rather than complete human absence labels.',
                             'Frozen encoder retains earlier training exposure. Confidence is not calibrated fault probability.'])
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    results=dict(evaluation={s:evaluate(s) for s in datasets},history=history,background_sources={s:sorted(v) for s,v in sources.items()},elapsed_s=time.time()-started)
    (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'dataset_manifest.json').write_text(json.dumps(recipes,ensure_ascii=False,indent=2),encoding='utf8')
    print('JOINT_COMPLETE',best[1],json.dumps(results['evaluation']['test']),flush=True)


if __name__=='__main__':main()
