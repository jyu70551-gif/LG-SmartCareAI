"""Synthetic contrast pilot for a frozen CRNN + a 90s causal alert head.

Labels are experimental contrast assumptions, NOT validated service criteria.
Only human-confirmed normal 15s clips supply background. Large/single and
quiet/frequent cases follow user guidance: moderate single is allowed, very
strong single impact alerts, and quiet frequent sounds are held.
"""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,time,math,hashlib,copy
from pathlib import Path
from collections import Counter
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly,butter,sosfilt
from scipy.ndimage import median_filter
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
ORIG=Path(os.environ.get('SMARTCARE_DATA_ROOT',str(ROOT))).resolve()
PILOT=ORIG/'outputs/larco_eval/temporal_alert_pilot'
OUT=PILOT/os.environ.get('TEMPORAL_RUN','local_context_v2')
OUT.mkdir(parents=True,exist_ok=True)
REVIEW=ORIG/'outputs/larco_eval/normal_expansion/review'
ASSETS=ORIG/'outputs/larco_eval/model_finetune/candidate_assets'
from detector import Detector,CLASSES,NORMAL
from temporal_alert import TemporalAlertHead,SecondTokens,FEATURE_DIM,FEATURE_VERSION
VAL='wm_becken_BWM5381IX_warm_mix_40_2'
TEST='wm_becken_BWM5381IX_warm_wool_40_6'
SR=16000;DURATION=90

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def pcm(wave):return (np.clip(wave,-1,1-1/32768)*32768).astype('<i2').tobytes()

def synthetic_impact(rng):
    t=np.arange(3200)/SR;y=np.zeros(len(t))
    for frequency in rng.uniform(350,7000,size=8):
        y+=rng.uniform(.2,1)*np.sin(2*np.pi*frequency*t+rng.uniform(0,6.28))*np.exp(-t/rng.uniform(.02,.12))
    y+=rng.normal(0,.3,len(t))*np.exp(-t/.008)
    return (y/max(np.max(np.abs(y)),1e-8)).astype(np.float32)

def encode_sequence(det,wave,cached=None):
    extractor=SecondTokens();tokens=[];old_metal=False;old_any=False
    for k in range(9):
        raw=pcm(wave[k*160000:(k+1)*160000])
        if cached is not None:
            derived=extractor.extract(np.zeros((250,192),np.float32),raw)
            tokens.append(np.concatenate([cached[k*10:(k+1)*10,:384],derived[:,-2:]],axis=1))
            continue
        frames=det.frame_features(raw)
        tokens.append(extractor.extract(frames.numpy(),raw))
        with torch.inference_mode():p=torch.sigmoid(det.net.out(frames))[0].numpy()
        for index,name in enumerate(CLASSES):
            if name in NORMAL:continue
            cfg=det.config[name]
            active=median_filter((p[:,index]>=cfg['thr']).astype(np.uint8),size=cfg['med'],mode='constant')
            if active.any():
                old_any=True
                if name in ['coin_hits','rattle_buzz']:old_metal=True
    return np.concatenate(tokens),old_metal,old_any

def build(det):
    cache=OUT/'features_policy_v2.npz';manifest_path=OUT/'dataset_manifest.json'
    review_path=ORIG/'outputs/larco_eval/review_adaptation/human_reviews.json'
    reviews=json.loads(review_path.read_text(encoding='utf8'))
    normal=[r for r in reviews['reviews'] if r['decision']=='normal_operation']
    model_sha=sha(ASSETS/'best.pt')
    if cache.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf8'))
        assert manifest['backbone_sha256']==model_sha and manifest['human_reviews_sha256']==sha(review_path)
        assert manifest.get('feature_version')==FEATURE_VERSION, 'Choose a new TEMPORAL_RUN: cached feature version differs'
        z=np.load(cache);return {s:(z[s+'_x'].astype(np.float32),z[s+'_y'].astype(np.float32),z[s+'_impact'].astype(np.float32)) for s in ['train','validation','test']},manifest
    pools={s:{} for s in ['train','validation','test']}
    for r in normal:
        split='validation' if r['cycle_id']==VAL else 'test' if r['cycle_id']==TEST else 'train'
        path=REVIEW/'clips'/Path(r['clip_url']).name;wave,sr=sf.read(path,dtype='float32')
        assert sr==SR and len(wave)==240000
        pools[split].setdefault(r['cycle_id'],[]).append((r['id'],wave))
    references={}
    for number,name in [(6,'WM_noise6_spinnoise.mp3'),(7,'WM_noise7_washingsound.mp3')]:
        path=Path('C:/Users/aicam/Downloads')/name;wave,sr=sf.read(path,dtype='float32');wave=wave.mean(1)
        g=math.gcd(sr,SR);references[number]=resample_poly(wave,SR//g,sr//g).astype(np.float32)
    reuse=None;reuse_manifest=None
    if OUT!=PILOT and (PILOT/'features_policy_v2.npz').exists():
        archive=np.load(PILOT/'features_policy_v2.npz');reuse={k:archive[k] for k in archive.files};archive.close()
        reuse_manifest=json.loads((PILOT/'dataset_manifest.json').read_text(encoding='utf8'))
        assert reuse_manifest['backbone_sha256']==model_sha
    manifest=dict(backbone_sha256=model_sha,human_reviews_sha256=sha(review_path),context_seconds=90,feature_version=FEATURE_VERSION,
        reference_policy='Reference 6 available in train/validation; reference 7 reserved for head test/probes. Reference 7 is NOT used to train the frozen backbone or the new head.',
        background_source_splits={s:sorted(pools[s]) for s in pools},records={},
        labels='User policy: quiet sounds held even when frequent; moderate single allowed; very strong single impact alerts; salient repeated metallic sounds alert. dB bands and motif counts below are experimental contrast assumptions, not human-validated service cutoffs.',
        limitations=['Only 23 short human-confirmed normal clips, stitched into 90s backgrounds',
         'Only one reviewed normal source each for validation/test','Synthetic metallic impacts and copied whole reference motifs are not isolated verified individual impacts',
         'Repetitions count inserted motifs, not physical coin strikes','The user distinction between dong and bang has not been mapped to a validated acoustic severity scale',
         'The encoder and earlier reviewed sources have been used in prior development; this is not a fully independent clinical or service validation'])
    datasets={}
    for split,groups in [('train',24),('validation',12),('test',16)]:
        rng=np.random.default_rng(20261204+['train','validation','test'].index(split)*10000)
        xs=[];ys=[];impact_targets=[];records=[]
        for group in range(groups):
            source=sorted(pools[split])[int(rng.integers(len(pools[split])))];pool=pools[split][source]
            chosen=rng.integers(len(pool),size=6);background=np.concatenate([pool[i][1] for i in chosen])
            reference_number=7 if split=='test' else 6
            if group%2==0:motif=references[reference_number];kind=f'user_reference_{reference_number}'
            else:motif=synthetic_impact(rng);kind='simulated_metal_impact'
            signals=[];specs=[]
            for condition,label,count,snr in [('normal',0,0,0),('quiet_sparse',0,int(rng.integers(1,3)),float(rng.uniform(-12,-6))),
                                            ('salient_repeated',1,int(rng.integers(6,11)),float(rng.uniform(3,9))),
                                            ('nonmetal_repeated',0,int(rng.integers(6,11)),float(rng.uniform(3,9))),
                                            ('quiet_repeated',0,int(rng.integers(6,11)),float(rng.uniform(-12,-6))),
                                            ('moderate_single',0,1,float(rng.uniform(0,6))),
                                            ('bang_single',1,1,float(rng.uniform(18,24)))]:
                wave=background.copy();used=motif
                if condition=='bang_single':used=synthetic_impact(rng)
                if condition=='nonmetal_repeated':
                    used=sosfilt(butter(3,[80,1200],btype='band',fs=SR,output='sos'),rng.normal(size=len(motif))).astype(np.float32)
                starts=(rng.uniform(3,DURATION-len(used)/SR-3,size=1) if count==1 else
                        np.linspace(3,DURATION-len(used)/SR-3,count)) if count else []
                intervals=[]
                for start in starts:
                    start=float(start+rng.uniform(-.3,.3));a=int(start*SR);b=a+len(used)
                    relative=(np.sqrt(np.mean(background[a:b]**2))+1e-8)/(np.sqrt(np.mean(used**2))+1e-8)*10**(snr/20)
                    wave[a:b]+=used*relative;intervals.append([a/SR,b/SR])
                signals.append(wave);specs.append(dict(id=f'{split}_{group:03d}_{condition}',group_id=f'{split}_{group:03d}',
                    source=source,background_review_ids=[pool[i][0] for i in chosen],condition=condition,label=label,
                    motif='simulated_metal_impact' if condition=='bang_single' else kind if condition!='nonmetal_repeated' else 'simulated_nonmetal_band_noise',motif_count=count,
                    inserted_motif_to_background_rms_db=snr,inserted_intervals=intervals))
            # Use identical global scaling for all four counterfactuals in a group.
            scale=min(10**(rng.uniform(-6,6)/20),.95/max(float(np.max(np.abs(y))) for y in signals))
            for wave,row in zip(signals,specs):
                wave=wave*scale;row['shared_global_gain']=scale
                index=len(xs)
                cached=reuse[split+'_x'][index] if reuse is not None else None
                if cached is not None:
                    prior=reuse_manifest['records'][split][index]
                    for key in ['id','source','background_review_ids','motif_count','inserted_intervals','shared_global_gain']:
                        assert row[key]==prior[key],('counterfactual source changed',key,row['id'])
                x,old_metal,old_any=encode_sequence(det,wave,cached)
                if cached is not None:old_metal=prior['old_metal_detected'];old_any=prior['old_any_abnormal_detected']
                xs.append(x);ys.append(row['label'])
                target=np.zeros(90,np.float32)
                if row['condition']=='bang_single':
                    for a,b in row['inserted_intervals']:target[int(a):min(90,int(math.ceil(b)))]=1
                impact_targets.append(target)
                row.update(old_metal_detected=old_metal,old_any_abnormal_detected=old_any)
                records.append(row)
                if group==0:
                    (OUT/'examples').mkdir(exist_ok=True)
                    sf.write(OUT/'examples'/(row['id']+'.wav'),wave,SR,subtype='PCM_16')
            if group%8==0:print('FEATURES',split,group+1,'/',groups,flush=True)
        datasets[split]=(np.stack(xs).astype(np.float32),np.asarray(ys,np.float32),np.stack(impact_targets));manifest['records'][split]=records
        print('FEATURES_DONE',split,len(xs),flush=True)
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not set(manifest['background_source_splits'][a])&set(manifest['background_source_splits'][b])
    np.savez_compressed(cache,**{s+'_'+k:v for s,values in datasets.items() for k,v in zip(['x','y','impact'],values)})
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    return datasets,manifest

def metrics(model,x,y,impact_target):
    model.eval()
    with torch.inference_mode():
        inp=torch.from_numpy(x);p=torch.sigmoid(model(inp)).numpy()
        fast=torch.sigmoid(model.impact_logits(inp)).numpy().max(1)
    d=(p>=.5)|(fast>=.5);t=y.astype(bool)
    return dict(n=len(y),positive_n=int(t.sum()),detected_positive=int((d&t).sum()),
        negative_n=int((~t).sum()),false_positive=int((d&~t).sum()),
        balanced_accuracy=float(.5*((d[t]).mean()+(~d[~t]).mean())),scores=p.tolist(),impact_scores=fast.tolist(),
        long_only_false_positive=int(((p>=.5)&~t).sum()),impact_false_positive=int(((fast>=.5)&~impact_target.any(1)).sum()))

def train(datasets,name,energy_only=False):
    torch.manual_seed(20261204);rng=np.random.default_rng(20261204)
    data={s:(x[:,:,-2:].copy() if energy_only else x,y,impact) for s,(x,y,impact) in datasets.items()}
    x,y,iy=data['train'];vx,vy,viy=data['validation']
    model=TemporalAlertHead(x.shape[-1],32);model.fit_normalization(x)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y==0).sum()/max((y==1).sum(),1))))
    impact_loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(100.))
    best=float('inf');best_epoch=0;best_state=None;history=[]
    for epoch in range(1,31):
        model.train();order=rng.permutation(len(x));total=0
        for begin in range(0,len(x),16):
            ids=order[begin:begin+16];inp=torch.from_numpy(x[ids]);out=model(inp)
            loss=loss_fn(out,torch.from_numpy(y[ids]))+.3*impact_loss(model.impact_logits(inp),torch.from_numpy(iy[ids]))
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval()
        with torch.inference_mode():
            inp=torch.from_numpy(vx);vl=float(loss_fn(model(inp),torch.from_numpy(vy))+.3*impact_loss(model.impact_logits(inp),torch.from_numpy(viy)))
        score=metrics(model,vx,vy,viy);history.append(dict(epoch=epoch,train_loss=total/len(x),validation_loss=vl,validation=score))
        if vl<best-1e-5:best=vl;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        if epoch%5==0:print('HEAD',name,epoch,'val_fp',score['false_positive'],'/',score['negative_n'],'val_tp',score['detected_positive'],'/',score['positive_n'],flush=True)
        if epoch-best_epoch>=7:break
    model.load_state_dict(best_state)
    folder=OUT/name;folder.mkdir(exist_ok=True);torch.save(model.state_dict(),folder/'temporal_head.pt')
    (folder/'temporal_config.json').write_text(json.dumps(dict(feature_dim=x.shape[-1],hidden_size=32,context_seconds=90,
        encoder_assets=str(ASSETS),encoder_sha256=sha(ASSETS/'best.pt'),encoder_norm_sha256=sha(ASSETS/'norm.npz'),fixed_decision_threshold=.5,
        feature_version=FEATURE_VERSION,probability_calibrated=False,experimental_only=True),indent=2),encoding='utf8')
    (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    result=dict(selected_epoch=best_epoch,parameters=sum(p.numel() for p in model.parameters()),
                train=metrics(model,*data['train']),validation=metrics(model,*data['validation']))
    # Test is evaluated only after checkpoint selection is frozen.
    result['test']=metrics(model,*data['test'])
    return model,result

def main():
    torch.set_num_threads(2);started=time.time();det=Detector(ASSETS)
    before={k:v.clone() for k,v in det.net.state_dict().items()}
    for p in det.net.parameters():p.requires_grad_(False)
    data,manifest=build(det)
    full,full_metrics=train(data,'full_head');energy,energy_metrics=train(data,'energy_control',True)
    assert all(torch.equal(v,det.net.state_dict()[k]) for k,v in before.items())
    result=dict(context_seconds=90,feature_dim=FEATURE_DIM,full_head=full_metrics,energy_only_control=energy_metrics,
        original_head_baselines={s:dict(negative_n=sum(r['label']==0 for r in rows),positive_n=sum(r['label']==1 for r in rows),
            metal_false_positive=sum(r['label']==0 and r['old_metal_detected'] for r in rows),
            metal_detected_positive=sum(r['label']==1 and r['old_metal_detected'] for r in rows)) for s,rows in manifest['records'].items()},
        backbone_frozen_verified=True,backbone_parameters=sum(p.numel() for p in det.net.parameters()),
        threshold_tuned=False,service_model_replaced=False,real_service_accuracy_established=False,
        wall_seconds=round(time.time()-started,1),limitations=manifest['limitations'])
    (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('COMPLETE',json.dumps({k:v for k,v in result.items() if k not in ['full_head','energy_only_control']}),flush=True)
    for name,r in [('full_head',full_metrics),('energy_control',energy_metrics)]:
        print('RESULT',name,json.dumps({s:{k:v for k,v in r[s].items() if k not in ['scores','impact_scores']} for s in ['train','validation','test']}),flush=True)

if __name__=='__main__':main()
