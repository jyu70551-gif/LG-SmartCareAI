"""Frozen pretrained PANNs + learned temporal head, paired against original CRNN."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import argparse,copy,json,time
import numpy as np
import torch
from torch import nn
import train_context_event as prior
from detector import Detector,CLASSES
from panns_event import PannsEncoder,PannsEventHead,FEATURE_VERSION,HEAD_VERSION
from prepare_panns_transfer import OUT,WEIGHT,digest

SEEDS=(20261207,20261208,20261209)
RUN=OUT/'temporal_conv_v1'


def features(encoder,datasets):
    wave_manifest=OUT/'wave_dataset.json'
    provenance=dict(feature_version=FEATURE_VERSION,encoder_sha256=digest(OUT/'pretrained'/WEIGHT),
        wave_manifest_sha256=digest(wave_manifest))
    manifest=OUT/'feature_cache.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text(encoding='utf8'))
        assert all(saved[k]==v for k,v in provenance.items()),'Stale PANNs feature cache'
    for split,d in datasets.items():
        dest=OUT/f'{split}_features.npy'
        if dest.exists() and manifest.exists():
            assert digest(dest)==saved['cache_sha256'][split]
            d['panns']=np.load(dest,mmap_mode='r');continue
        if encoder is None:raise ValueError('Incomplete PANNs feature cache; regenerate features before training')
        wave=np.load(OUT/f'{split}_pcm16.npy',mmap_mode='r');blocks=[];started=time.time()
        with torch.inference_mode():
            for a in range(0,len(wave),2):
                x=torch.from_numpy(wave[a:a+2].astype(np.float32)/32768)
                blocks.append(encoder(x).numpy().astype(np.float16))
                if a%40==0:print('FEATURES',split,a+len(x),'/',len(wave),'seconds',round(time.time()-started,1),flush=True)
        h=np.concatenate(blocks);assert h.shape==(len(wave),125,2304)
        np.save(dest,h);d['panns']=np.load(dest,mmap_mode='r')
    if manifest.exists():return saved
    provenance['cache_sha256']={s:digest(OUT/f'{s}_features.npy') for s in datasets}
    manifest.write_text(json.dumps(provenance,indent=2),encoding='utf8')
    return provenance


def predict(head,d):
    head.eval();values=[]
    with torch.inference_mode():
        for a in range(0,len(d['panns']),32):
            values.append(head(torch.from_numpy(d['panns'][a:a+32].astype(np.float32)))['event_logits'].sigmoid().numpy())
    return np.concatenate(values)


def train(det,datasets,use_context,seed,encoder_hash):
    mode='context' if use_context else 'no_context';folder=RUN/mode/str(seed)
    if (folder/'config.json').exists() and (folder/'event_head.pt').exists() and (folder/'history.json').exists():
        config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        assert config['seed']==seed and config['use_context']==use_context
        assert config['encoder_sha256']==encoder_hash and config['feature_version']==FEATURE_VERSION
        assert config['head_version']==HEAD_VERSION
        assert config['postproc']==det.config
        head=PannsEventHead(use_context)
        head.load_state_dict(torch.load(folder/'event_head.pt',map_location='cpu',weights_only=True));head.eval()
        print('RESUME_COMPLETED',mode,seed,flush=True)
        return head,config
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    head=PannsEventHead(use_context)
    tr=datasets['train'];val=datasets['validation'];prevalence=tr['y'].mean((0,1))
    with torch.no_grad():head.out.bias.copy_(torch.logit(torch.tensor(prevalence).clamp(.001,.999)))
    weights=torch.tensor(np.sqrt(np.clip((1-prevalence)/np.maximum(prevalence,1e-6),1,30)),dtype=torch.float32)
    event_loss=nn.BCEWithLogitsLoss(pos_weight=weights)
    counts=np.bincount(tr['stage'][tr['stage']>=0],minlength=4)
    stage_loss=nn.CrossEntropyLoss(weight=torch.tensor(sum(counts)/(4*np.maximum(counts,1)),dtype=torch.float32))
    optimizer=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=1e-3)
    best=-1;best_epoch=0;state=None;history=[]
    for epoch in range(1,61):
        head.train();order=rng.permutation(len(tr['panns']));total=0
        for a in range(0,len(order),24):
            ix=order[a:a+24];r=head(torch.from_numpy(tr['panns'][ix].astype(np.float32)))
            loss=event_loss(r['event_logits'],torch.from_numpy(tr['y'][ix]))
            labels=torch.from_numpy(tr['stage'][ix]).long();mask=labels>=0
            if mask.any():loss=loss+.1*stage_loss(r['stage_logits'][mask],labels[mask])
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),3);optimizer.step()
            total+=float(loss.detach())*len(ix)
        scores=prior.metrics(predict(head,val),val,det.config)
        selection=.5*(scores['larco']['synthetic_macro_frame_f1']+scores['prior_domain']['synthetic_macro_frame_f1'])
        history.append(dict(epoch=epoch,loss=total/len(order),selection=selection,validation=scores))
        if selection>best+1e-5:best=selection;best_epoch=epoch;state=copy.deepcopy(head.state_dict())
        if epoch%10==0:print('TRAIN',mode,seed,epoch,'val',round(selection,4),flush=True)
        if epoch-best_epoch>=12:break
    head.load_state_dict(state);head.eval();folder=RUN/mode/str(seed);folder.mkdir(parents=True,exist_ok=True)
    torch.save(head.state_dict(),folder/'event_head.pt')
    config=dict(classes=CLASSES,feature_version=FEATURE_VERSION,head_version=HEAD_VERSION,encoder_sha256=encoder_hash,
        use_context=use_context,selected_epoch=best_epoch,validation_selection=best,seed=seed,
        postproc=det.config,thresholds_changed=False,experimental=True,
        training='frozen CNN14_16k, learned projection + temporal convolutions + frame output and auxiliary stage head',
        encoder_frames=125,deep_encoder_frames=31,output_frames=250,underlying_time_resolution_ms=80)
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    print('SELECTED',mode,seed,best_epoch,round(best,4),flush=True)
    return head,config


def main(worker_seed=None,evaluate_only=False):
    started=time.time();torch.set_num_threads(2);RUN.mkdir(parents=True,exist_ok=True)
    det=Detector(prior.DATA/'assets');datasets,original=prior.data(det)
    encoder=None if (OUT/'feature_cache.json').exists() else PannsEncoder(OUT/'pretrained'/WEIGHT)
    # CPU inference is deterministic eval; BN statistics and all CNN weights stay frozen.
    provenance=features(encoder,datasets)
    if encoder is not None:assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    del encoder
    candidates={};configs={};chosen={}
    for mode,use_context in [('no_context',False),('context',True)]:
        for seed in ([worker_seed] if worker_seed is not None else SEEDS):
            key=f'{mode}/{seed}'
            if evaluate_only:
                folder=RUN/key
                assert (folder/'config.json').exists() and (folder/'event_head.pt').exists() and (folder/'history.json').exists(),'Finish every paired run before evaluating'
            candidates[key],configs[key]=train(det,datasets,use_context,seed,provenance['encoder_sha256'])
        if worker_seed is not None:continue
        chosen[mode]=max((f'{mode}/{s}' for s in SEEDS),key=lambda k:configs[k]['validation_selection'])
    if worker_seed is not None:
        print('WORKER_COMPLETE',worker_seed,flush=True);return
    # No test scores are used to choose epochs, seeds, thresholds or architecture.
    (RUN/'selection.json').write_text(json.dumps(dict(primary='context',chosen=chosen,candidates=configs),indent=2),encoding='utf8')
    results={}
    for key,head in candidates.items():
        results[key]={split:prior.metrics(predict(head,d),d,det.config) for split,d in datasets.items()}
    baseline={}
    for split,d in datasets.items():
        with torch.inference_mode():p=det.net.out(torch.from_numpy(d['h'])).sigmoid().numpy()
        baseline[split]=prior.metrics(p,d,det.config)
    summary={}
    for mode in ('no_context','context'):
        v=[results[f'{mode}/{seed}']['test']['all']['synthetic_macro_frame_f1'] for seed in SEEDS]
        summary[mode]=dict(test_f1_mean=float(np.mean(v)),test_f1_std=float(np.std(v)),values=v)
    limitations=original['limitations']+[
        'PANNs encoder is frozen; this is temporal-head transfer training, not end-to-end fine-tuning',
        'PANNs native input preprocessing differs from original CRNN; regenerated waveforms and labels match old caches exactly',
        'Underlying temporal maps are 80ms/320ms; 40ms output interpolation does not recover lost time detail',
        'Existing CRNN thresholds/median are held fixed and may not be calibrated for PANNs probabilities',
        'AudioSet pretraining is external data; this comparison is pretrained transfer versus an existing task-specific encoder, not matched pretraining budgets']
    result=dict(summary=summary,metrics=results,baseline=baseline,chosen_by_validation=chosen,
        encoder_frozen=True,thresholds_changed=False,service_model_replaced=False,
        execution_mode='evaluate_only' if evaluate_only else 'sequential_training_and_evaluation',
        wall_seconds_scope='This process only; separately completed worker training and cached feature extraction are excluded',
        trainable_head_parameters=sum(p.numel() for p in head.parameters()),
        limitations=limitations,wall_seconds=round(time.time()-started,1))
    (RUN/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('COMPLETE',json.dumps(summary),'baseline',baseline['test']['all']['synthetic_macro_frame_f1'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker-seed',type=int,choices=SEEDS)
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    if args.worker_seed is not None and args.evaluate_only:parser.error('Worker training and final evaluation are separate modes')
    main(args.worker_seed,args.evaluate_only)
