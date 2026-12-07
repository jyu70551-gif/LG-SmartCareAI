"""Paired strength-feature ablation; frozen CRNN/stage head and fixed thresholds.

Three seeds and equally sized heads: no strength, relative strength, all strength.
Existing synthetic labels and source splits are reused; this is not a fresh
independent estimate of service accuracy or calibrated microphone loudness.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import copy,json,time
import numpy as np
import torch
from torch import nn
import train_context_event as prior
from detector import Detector
from context_event import ContextEventHead
from intensity_features import intensity_features,INTENSITY_VERSION,INTENSITY_NAMES

DATA=prior.DATA
OUT=DATA/'outputs/larco_eval/intensity_context_pilot'
SEEDS=(20261207,20261208,20261209)
MODES=('none','relative','full')


def strength_for(d,mode):
    s=torch.from_numpy(d['strength']).clone()
    if mode=='none':s.zero_()
    elif mode=='relative':s[:,:,0]=0
    return s


def predict(head,d,mode):
    head.eval();result=[];s=strength_for(d,mode)
    with torch.inference_mode():
        for a in range(0,len(s),32):
            r=head(torch.from_numpy(d['h'][a:a+32]),intensity=s[a:a+32])
            result.append(torch.sigmoid(r['event_logits']).numpy())
    return np.concatenate(result)


def selection(scores):
    return .5*(scores['larco']['synthetic_macro_frame_f1']+scores['prior_domain']['synthetic_macro_frame_f1'])


def train(mode,seed,det,datasets,phase):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    head=ContextEventHead(det.net.out,intensity_dim=3)
    head.stage_head.load_state_dict(phase)
    for p in head.stage_head.parameters():p.requires_grad_(False)
    parameters=[p for p in head.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=3e-4,weight_decay=1e-3)
    tr=datasets['train'];val=datasets['validation'];strength=strength_for(tr,mode)
    prevalence=tr['y'].mean((0,1))
    weights=torch.tensor(np.sqrt(np.clip((1-prevalence)/np.maximum(prevalence,1e-6),1,30)),dtype=torch.float32)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=weights)
    best=-1;best_epoch=0;state=None;history=[]
    for epoch in range(1,26):
        head.train();head.stage_head.eval();order=rng.permutation(len(tr['h']));total=0
        for a in range(0,len(order),24):
            ix=order[a:a+24]
            r=head(torch.from_numpy(tr['h'][ix]),intensity=strength[ix])
            loss=loss_fn(r['event_logits'],torch.from_numpy(tr['y'][ix]))
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(parameters,3);optimizer.step()
            total+=float(loss.detach())*len(ix)
        scores=prior.metrics(predict(head,val,mode),val,det.config);value=selection(scores)
        history.append(dict(epoch=epoch,loss=total/len(order),selection=value,validation=scores))
        if value>best+1e-5:best=value;best_epoch=epoch;state=copy.deepcopy(head.state_dict())
        if epoch-best_epoch>=7:break
    head.load_state_dict(state);head.eval()
    folder=OUT/mode/str(seed);folder.mkdir(parents=True,exist_ok=True)
    torch.save(head.state_dict(),folder/'context_head.pt')
    config=dict(mode='predicted',stages=prior.STAGES,
        encoder_hashes={n:prior.sha(det.assets/n) for n in ['best.pt','norm.npz','postproc.json']},
        intensity_mode=mode,intensity_dim=3,intensity_version=INTENSITY_VERSION,intensity_names=INTENSITY_NAMES,
        architecture='shared-crnn-soft-stage-intensity-residual-v1',experimental=True,
        stage_probabilities_calibrated=False,thresholds_changed=False,context_is_hard_filter=False,
        selected_epoch=best_epoch,validation_selection=best,seed=seed)
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    print('TRAINED',mode,seed,'epoch',best_epoch,'validation',round(best,5),flush=True)
    return head,config


def main():
    started=time.time();torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    det=Detector(DATA/'assets')
    for p in det.net.parameters():p.requires_grad_(False)
    encoder_before={k:v.clone() for k,v in det.net.state_dict().items()}
    datasets,source=prior.data(det);xs={}
    for split,d in datasets.items():
        path=prior.OLD/('dataset_test.npz' if split=='test' else 'dataset_train_validation.npz')
        with np.load(path) as z:xs[split]=z[split+'_x'].astype(np.float32)
        d['strength']=intensity_features(torch.from_numpy(xs[split]),det.mu,det.sd).numpy()
        assert d['h'].shape[:2]==d['strength'].shape[:2]
    previous=prior.OUT/'predicted'
    previous_config=json.loads((previous/'config.json').read_text(encoding='utf8'))
    assert all(prior.sha(det.assets/n)==v for n,v in previous_config['encoder_hashes'].items())
    ckpt=torch.load(previous/'context_head.pt',weights_only=True,map_location='cpu')
    phase={k.removeprefix('stage_head.'):v for k,v in ckpt.items() if k.startswith('stage_head.')}
    provenance=dict(feature_version=INTENSITY_VERSION,feature_names=INTENSITY_NAMES,
        physical_source_disjoint=source['physical_source_disjoint'],exact_wave_disjoint=source['exact_wave_disjoint'],
        source_dataset_sha256=prior.sha(prior.OUT/'dataset.json'),
        input_hashes={n:prior.sha(prior.OLD/n) for n in ['dataset_train_validation.npz','dataset_test.npz']},
        phase_checkpoint_sha256=prior.sha(previous/'context_head.pt'),seeds=SEEDS,
        shared_capacity=True,primary_predeclared='relative',service_model_replaced=False,
        limitations=source['limitations']+[
            'Energy is summed overlapping mel-filter power, not waveform RMS, dBFS or calibrated SPL',
            'Median contrast uses this whole 10s clip and can absorb sustained/repeated events',
            'Gain stress is simulated in feature space with fixed numerical floor, without waveform clipping or microphone AGC',
            'Original CRNN features remain gain-sensitive even when strength inputs use relative values only',
            'Same development dataset and supplied stage labels as prior context experiment; no fresh real-world validation'])
    (OUT/'dataset.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
    candidates={};configs={};chosen={}
    for mode in MODES:
        for seed in SEEDS:
            key=f'{mode}/{seed}'
            candidates[key],configs[key]=train(mode,seed,det,datasets,phase)
        chosen[mode]=max((f'{mode}/{seed}' for seed in SEEDS),key=lambda k:configs[k]['validation_selection'])
    # Lock checkpoints/epochs and per-mode validation choice before test access.
    (OUT/'selection.json').write_text(json.dumps(dict(primary='relative',chosen=chosen,candidates=configs),indent=2),encoding='utf8')
    scores={}
    for key,head in candidates.items():
        mode=key.split('/')[0]
        scores[key]={split:prior.metrics(predict(head,d,mode),d,det.config) for split,d in datasets.items()}
    summary={}
    for mode in MODES:
        values=[scores[f'{mode}/{seed}']['test']['all']['synthetic_macro_frame_f1'] for seed in SEEDS]
        summary[mode]=dict(test_f1_mean=float(np.mean(values)),test_f1_std=float(np.std(values)),values=values)
    paired={mode:[scores[f'{mode}/{seed}']['test']['all']['synthetic_macro_frame_f1']-scores[f'none/{seed}']['test']['all']['synthetic_macro_frame_f1'] for seed in SEEDS] for mode in ('relative','full')}
    gain_stress={}
    for gain in (-6,6):
        x=xs['test'];logpower=x*det.sd+det.mu
        logpower=np.log(np.maximum(np.exp(logpower)-1e-8,0)*10**(gain/10)+1e-8)
        xx=((logpower-det.mu)/det.sd).astype(np.float32)
        h=[]
        with torch.inference_mode():
            for a in range(0,len(xx),24):h.append(det.net.encode_frames(torch.from_numpy(xx[a:a+24])).numpy())
        d={**datasets['test'],'h':np.concatenate(h),'strength':intensity_features(torch.from_numpy(xx),det.mu,det.sd).numpy()}
        gain_stress[str(gain)]={mode:prior.metrics(predict(candidates[chosen[mode]],d,mode),d,det.config) for mode in MODES}
    assert all(torch.equal(v,det.net.state_dict()[k]) for k,v in encoder_before.items())
    result=dict(summary=summary,paired_test_f1_difference=paired,metrics=scores,gain_stress=gain_stress,
        chosen_by_validation=chosen,encoder_frozen_verified=True,thresholds_changed=False,
        service_model_replaced=False,extra_parameters=sum(p.numel() for n,p in head.named_parameters() if not n.startswith('base_out.')),
        limitations=provenance['limitations'],wall_seconds=round(time.time()-started,1))
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
