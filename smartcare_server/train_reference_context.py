"""Reference-guided CRNN/context adaptation with inlet spectral ablation.

References are weak event-presence bags, never dense frame labels. Previously
human-reviewed normal 15s clips supply negatives; no raw ZIP outputs are mined
as negatives. Old synthetic regressions and reference reuse are disclosed.
"""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import copy,json,math,time,hashlib,shutil
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
from detector import Detector,CLASSES,NORMAL
from context_event import ContextualDetector
from spectral_context_event import SpectralContextHead,inlet_spectral_features,SPECTRAL_VERSION,FEATURE_NAMES
from reference_policy import allowed_reference,EXCLUDED_REFERENCES
import train_context_event as prior

DATA=prior.DATA
OUT=DATA/'outputs/larco_eval'/os.environ.get('REFERENCE_CONTEXT_RUN','reference_context_no_lg_squeak_v1');OUT.mkdir(parents=True,exist_ok=True)
HEAD_LR=float(os.environ.get('REFERENCE_HEAD_LR','1e-4'))
ENCODER_LR=float(os.environ.get('REFERENCE_ENCODER_LR','1e-5'))
EPOCHS=int(os.environ.get('REFERENCE_EPOCHS','10'))
REF_WEIGHT=float(os.environ.get('REFERENCE_POS_WEIGHT','1'))
NEG_WEIGHT=float(os.environ.get('REFERENCE_NEG_WEIGHT','1'))
SELECTION_POLICY=os.environ.get('REFERENCE_SELECTION_POLICY','guard_first')
REFS=Path('C:/Users/aicam/Desktop/LG_SmartCareAI/outputs/reference_audio')
BASE=DATA/'outputs/larco_eval/stage_context_pilot/predicted'
VAL='wm_becken_BWM5381IX_warm_mix_40_2';TEST='wm_becken_BWM5381IX_warm_wool_40_6'
ACTIVE=prior.ACTIVE


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def features(det,waves):
    waves=(np.clip(np.asarray(waves),-1,1-1/32768)*32768).astype('<i2').astype(np.float32)/32768
    with torch.inference_mode():
        mel=torch.log(det.mel(torch.from_numpy(waves))+1e-8)[:,:,:500]
        return ((mel-torch.from_numpy(det.mu)[None])/torch.from_numpy(det.sd)[None]).numpy()


def prepare(det):
    d,old=prior.data(det)
    for split,row in d.items():
        with np.load(prior.OLD/('dataset_test.npz' if split=='test' else 'dataset_train_validation.npz')) as z:row['x']=z[split+'_x'].astype(np.float32)
        del row['h']
    reviews=json.loads((DATA/'outputs/larco_eval/review_adaptation/human_reviews.json').read_text(encoding='utf8'))
    bags={s:[] for s in d};backgrounds={s:[] for s in d};records=[]
    for r in reviews['reviews']:
        if r['decision'] not in ('normal_operation','actual_event'):continue
        split='validation' if r['cycle_id']==VAL else 'test' if r['cycle_id']==TEST else 'train'
        p=DATA/'outputs/larco_eval/normal_expansion/review/clips'/Path(r['clip_url']).name
        y,sr=sf.read(p,dtype='float32');assert sr==16000 and y.shape==(240000,)
        wave=np.stack([y[:160000],y[-160000:]])
        bag=dict(id=r['id'],source=r['cycle_id'],positive=r['decision']=='actual_event',allowed=ACTIVE,
            x=features(det,wave),valid=np.ones((2,250),bool),reference=False)
        bags[split].append(bag)
        if not bag['positive']:backgrounds[split].extend(wave)
        records.append(dict(id=r['id'],source=r['cycle_id'],split=split,decision=r['decision'],sha256=sha(p)))
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        left={r['source'] for r in records if r['split']==a}|{r['source'] for r in old['samples'][a]}
        right={r['source'] for r in records if r['split']==b}|{r['source'] for r in old['samples'][b]}
        assert not left&right,('Background source leakage',a,b)
    references=[];raw_refs=[]
    for name,label in [('samsung_running_metallic_noise_original.mp3','coin_hits'),('bosch_running_coin_hairpin_pump_original.mp3','coin_hits')]:
        p=REFS/name
        if not allowed_reference(p):continue
        y,sr=sf.read(p,dtype='float32',always_2d=True);y=y.mean(1);g=math.gcd(sr,16000)
        if sr!=16000:y=resample_poly(y,16000//g,sr//g).astype(np.float32)
        references.append(dict(name=name,label=label,sha256=sha(p),decoded_seconds=len(y)/16000,
            annotation='User-specified type presence somewhere in the reference; exact event intervals unknown',
            cause='Acoustic metal-collision category, not confirmation of a loose drum coin or a physical fault cause' if label=='coin_hits' else 'User-specified squeak reference'))
        raw_refs.append((name,label,y))
    rng=np.random.default_rng(20261207)
    for split in bags:
        count=8 if split=='train' else 3
        for name,label,y in raw_refs:
            for number in range(count):
                bg=backgrounds[split][int(rng.integers(len(backgrounds[split])))].copy()
                snr=float(rng.choice([3,9]));reference=[];masks=[]
                if len(y)>=160000:
                    starts=sorted(set([*range(0,len(y)-160000+1,160000),len(y)-160000]))
                    for a in starts:
                        ref=y[a:a+160000];scale=(float(np.sqrt(np.mean(bg**2)))+1e-8)/(float(np.sqrt(np.mean(ref**2)))+1e-8)*10**(snr/20)
                        reference.append(bg+ref*scale);masks.append(np.ones(250,bool))
                else:
                    start=int(rng.integers(16000,160000-len(y)-16000+1));scale=(float(np.sqrt(np.mean(bg[start:start+len(y)]**2)))+1e-8)/(float(np.sqrt(np.mean(y**2)))+1e-8)*10**(snr/20)
                    bg[start:start+len(y)]+=y*scale;reference.append(bg)
                    t=np.arange(250)*640;masks.append((t<start+len(y))&(t+640>start))
                wave=np.stack(reference);peak=float(np.abs(wave).max())
                if peak>.98:wave*=.98/peak
                if split=='train':wave*=10**(float(rng.uniform(-3,0))/20)
                bags[split].append(dict(id=name+'__'+str(number),source=name,positive=True,allowed=[CLASSES.index(label)],
                    x=features(det,wave),valid=np.stack(masks),reference=True))
    # Unmixed long references are fitting checks, not an independent accuracy test.
    direct=[]
    for name,label,y in raw_refs:
        if len(y)<160000:continue
        starts=sorted(set([*range(0,len(y)-160000+1,160000),len(y)-160000]))
        direct.append(dict(id=name,source=name,positive=True,allowed=[CLASSES.index(label)],
            x=features(det,np.stack([y[a:a+160000] for a in starts])),valid=np.ones((len(starts),250),bool),reference=True))
    tr=d['train'];normal=(tr['stage']==0)&~tr['y'][:,:,ACTIVE].any((1,2))
    assert normal.any(),'No normal-inlet training examples for spectral normalization'
    with torch.inference_mode():f=inlet_spectral_features(torch.from_numpy(tr['x'][normal]),det.mu,det.sd).reshape(-1,5)
    mean=f.mean(0);scale=f.std(0).clamp_min(.05)
    manifest=dict(references=references,excluded_references=EXCLUDED_REFERENCES,human_review_records=records,background_sources_disjoint=True,
        spectral_baseline_normal_inlet_training_clips=int(normal.sum()),spectral_mean=mean.tolist(),spectral_scale=scale.tolist(),
        weak_bags={s:[dict(id=b['id'],source=b['source'],positive=b['positive'],allowed=[CLASSES[k] for k in b['allowed']],windows=len(b['x']),reference=b['reference']) for b in rows] for s,rows in bags.items()},
        reference_sources_reused_across_background_splits=True,no_raw_audit_hard_negative_mining=True,
        limitations=old['limitations']+[f'Only {len(references)} reference sources; fitting/reusing them is not evidence of unseen-reference generalization',
        'Reference recordings contain their original machine/background sounds; no source separation or dense event labels are claimed',
        'Known copied-reference support is used only to restrict weak presence loss, not as a dense positive interval',
        'Normal inlet pressure is not measured; spectral descriptors are a hypothesis, not a water-pressure ground truth',
        'Historical reviewed clips/development regressions are reused; no fresh independent final test'])
    (OUT/'dataset.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    return d,bags,direct,mean,scale,manifest


def forward(net,head,x,det):return head(net.encode_frames(x),inlet_spectral_features(x,det.mu,det.sd))


def weak_loss(logits,bag,config):
    if not bag['positive']:return nn.functional.binary_cross_entropy_with_logits(logits[:,:,ACTIVE],torch.zeros_like(logits[:,:,ACTIVE]))
    values=[];mask=torch.from_numpy(bag['valid'])
    for k in bag['allowed']:
        width=config[CLASSES[k]]['med'];v=logits[:,:,k]
        if width>1:v=v.unfold(1,width,1).median(-1).values;valid=mask.unfold(1,width,1).all(-1)
        else:valid=mask
        thr=config[CLASSES[k]]['thr'];values.append((v-math.log(thr/(1-thr))).masked_fill(~valid,-100).amax())
    return nn.functional.softplus(-torch.stack(values).amax())


def evaluate_bags(net,head,bags,det):
    net.eval();head.eval();rows=[]
    with torch.inference_mode():
        for b in bags:
            p=forward(net,head,torch.from_numpy(b['x']),det)['event_logits'].sigmoid().numpy()
            out=prior.probabilities_to_decisions(p,det.config)&b['valid'][:,:,None]
            labels=[CLASSES[k] for k in ACTIVE if out[:,:,k].any()]
            rows.append(dict(id=b['id'],source=b['source'],positive=b['positive'],reference=b['reference'],
                detected=bool(out[:,:,b['allowed']].any()),labels=labels))
    negative=[r for r in rows if not r['positive']];positive=[r for r in rows if r['positive'] and not r['reference']];refs=[r for r in rows if r['reference']]
    return dict(normal_n=len(negative),normal_outputs=sum(r['detected'] for r in negative),
        coarse_positive_n=len(positive),coarse_positive_detected=sum(r['detected'] for r in positive),
        reference_bags=len(refs),reference_detected=sum(r['detected'] for r in refs),records=rows)


def evaluate_strong(net,head,d,det):
    net.eval();head.eval();pred=[]
    with torch.inference_mode():
        for a in range(0,len(d['x']),32):pred.append(forward(net,head,torch.from_numpy(d['x'][a:a+32]),det)['event_logits'].sigmoid().numpy())
    return prior.metrics(np.concatenate(pred),d,det.config)


def initialize(det,mean,scale,use_spectral):
    head=SpectralContextHead(det.net.out,use_spectral)
    head.load_state_dict(torch.load(BASE/'context_head.pt',map_location='cpu',weights_only=True),strict=False)
    head.spectral_mean.copy_(mean);head.spectral_scale.copy_(scale)
    for p in head.stage_head.parameters():p.requires_grad_(False)
    return head


def train(mode,det,d,bags,mean,scale,teacher_probs,baseline):
    torch.manual_seed(20261207);rng=np.random.default_rng(20261207)
    net=copy.deepcopy(det.net);head=initialize(det,mean,scale,mode=='spectral')
    for p in net.parameters():p.requires_grad_(False)
    slow=[*net.cnn[-1].parameters(),*net.rnn.parameters()]
    params=[p for p in head.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([dict(params=slow,lr=ENCODER_LR),dict(params=params,lr=HEAD_LR)],weight_decay=1e-4)
    tr=d['train'];prevalence=tr['y'].mean((0,1));weights=torch.tensor(np.sqrt(np.clip((1-prevalence)/np.maximum(prevalence,1e-6),1,30)),dtype=torch.float32)
    criterion=nn.BCEWithLogitsLoss(pos_weight=weights);negative=[b for b in bags['train'] if not b['positive']]
    refs=[b for b in bags['train'] if b['reference']];human=[b for b in bags['train'] if b['positive'] and not b['reference']]
    best=None;history=[];folder=OUT/mode;folder.mkdir(exist_ok=True)
    for epoch in range(1,EPOCHS+1):
        # Warm up learned residuals first; then gently adapt only the last CNN/GRU.
        for p in slow:p.requires_grad_(epoch>=4)
        net.train();head.train();head.stage_head.eval()
        for module in net.modules():
            if isinstance(module,nn.BatchNorm2d):module.eval()
        order=rng.permutation(len(tr['x']));total=0
        for step,a in enumerate(range(0,len(order),24)):
            ix=order[a:a+24];neg=negative[int(rng.integers(len(negative)))];ref=refs[(step+epoch)%len(refs)]
            extra=[neg,ref]
            if human:extra.append(human[int(rng.integers(len(human)))])
            x=torch.from_numpy(np.concatenate([tr['x'][ix],*[b['x'] for b in extra]]))
            result=forward(net,head,x,det);logits=result['event_logits'];n=len(ix)
            loss=criterion(logits[:n],torch.from_numpy(tr['y'][ix]))
            loss=loss+.2*nn.functional.binary_cross_entropy_with_logits(logits[:n],torch.from_numpy(teacher_probs[ix]))
            labels=torch.from_numpy(tr['stage'][ix]).long();valid=labels>=0
            if valid.any():loss=loss+.1*nn.functional.cross_entropy(result['stage_logits'][:n][valid],labels[valid])
            cursor=n
            for bag,weight in zip(extra,[NEG_WEIGHT,REF_WEIGHT,.3]):
                end=cursor+len(bag['x']);loss=loss+weight*weak_loss(logits[cursor:end],bag,det.config);cursor=end
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_([*net.parameters(),*head.parameters()],3);optimizer.step();total+=float(loss.detach())
        legacy=evaluate_strong(net,head,d['validation'],det);review=evaluate_bags(net,head,bags['validation'],det)
        eligible=legacy['all']['event_presence_recall']>=baseline['legacy']['all']['event_presence_recall']-.05 and legacy['all']['synthetic_macro_frame_f1']>=baseline['legacy']['all']['synthetic_macro_frame_f1']-.03
        balanced=.5*((1-review['normal_outputs']/max(review['normal_n'],1))+review['coarse_positive_detected']/max(review['coarse_positive_n'],1))
        score=.5*legacy['all']['synthetic_macro_frame_f1']+.25*balanced+.25*review['reference_detected']/max(review['reference_bags'],1)
        key=(score,eligible,-epoch) if SELECTION_POLICY=='balanced' else (eligible,score,-epoch)
        row=dict(epoch=epoch,loss=total/(step+1),legacy=legacy,review=review,eligible=eligible,selection_score=score);history.append(row)
        if best is None or key>best[0]:
            best=(key,epoch,copy.deepcopy(net.state_dict()),copy.deepcopy(head.state_dict()))
        print('EPOCH',mode,epoch,'F1',round(legacy['all']['synthetic_macro_frame_f1'],4),'normal',review['normal_outputs'],'/',review['normal_n'],'human',review['coarse_positive_detected'],'/',review['coarse_positive_n'],'refs',review['reference_detected'],'/',review['reference_bags'],'eligible',eligible,flush=True)
        (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    net.load_state_dict(best[2]);head.load_state_dict(best[3]);net.eval();head.eval()
    assets=folder/'encoder_assets';assets.mkdir(exist_ok=True);torch.save(net.state_dict(),assets/'best.pt')
    for name in ['norm.npz','postproc.json','sound_types.csv']:shutil.copy2(DATA/'assets'/name,assets/name)
    torch.save(head.state_dict(),folder/'context_head.pt')
    config=dict(mode='predicted',classes=CLASSES,stages=prior.STAGES,spectral_version=SPECTRAL_VERSION,use_spectral=mode=='spectral',
        feature_names=FEATURE_NAMES,encoder_hashes={n:sha(assets/n) for n in ['best.pt','norm.npz','postproc.json']},
        selected_epoch=best[1],eligible=bool(best[0][1] if SELECTION_POLICY=='balanced' else best[0][0]),selection_score=best[0][0] if SELECTION_POLICY=='balanced' else best[0][1],selection_policy=SELECTION_POLICY,stage_probabilities_calibrated=False,
        hyperparameters=dict(head_lr=HEAD_LR,encoder_lr=ENCODER_LR,epochs=EPOCHS,reference_weight=REF_WEIGHT,negative_weight=NEG_WEIGHT),
        thresholds_changed=False,context_is_hard_filter=False,experimental=True,encoder_trainable='Last CNN block and GRU after 3 warm-up epochs; original event linear and BN statistics fixed')
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    return net,head,config


def main():
    torch.set_num_threads(2);started=time.time();det=Detector(DATA/'assets')
    d,bags,direct,mean,scale,manifest=prepare(det)
    original_head=initialize(det,mean,scale,True).eval()
    baseline=dict(legacy=evaluate_strong(det.net,original_head,d['validation'],det),review=evaluate_bags(det.net,original_head,bags['validation'],det))
    teacher=[]
    with torch.inference_mode():
        for a in range(0,len(d['train']['x']),32):teacher.append(forward(det.net,original_head,torch.from_numpy(d['train']['x'][a:a+32]),det)['event_logits'].sigmoid().numpy())
    teacher=np.concatenate(teacher);trained={};configs={}
    for mode in ['reference_only','spectral']:trained[mode]=train(mode,det,d,bags,mean,scale,teacher,baseline);configs[mode]=trained[mode][2]
    (OUT/'selection.json').write_text(json.dumps(dict(primary='spectral',candidates=configs),indent=2),encoding='utf8')
    # All checkpoints locked before development test/regression scores are read.
    results={}
    for mode,net,head in [('baseline',det.net,original_head),*[(m,v[0],v[1]) for m,v in trained.items()]]:
        results[mode]=dict(strong={s:evaluate_strong(net,head,row,det) for s,row in d.items()},
            reviewed_and_reference_bags={s:evaluate_bags(net,head,rows,det) for s,rows in bags.items()},
            unmixed_training_reference_check=evaluate_bags(net,head,direct,det))
    result=dict(primary='spectral',models=results,selection=configs,service_model_replaced=False,
        thresholds_changed=False,limitations=manifest['limitations'],wall_seconds=round(time.time()-started,1))
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('COMPLETE',json.dumps({m:dict(test_f1=v['strong']['test']['all']['synthetic_macro_frame_f1'],test_review={k:n for k,n in v['reviewed_and_reference_bags']['test'].items() if k!='records'},direct_reference=v['unmixed_training_reference_check']['records']) for m,v in results.items()}),flush=True)


if __name__=='__main__':main()
