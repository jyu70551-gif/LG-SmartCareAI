"""Controlled context-layer pilot with cached strong synthetic event labels.

Compare frozen original events, an equally sized residual head without context,
predicted soft stage context, and supplied-label context as an offline upper
bound. No LG MP3 is treated as a fault-positive training label here.
"""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import sys,json,time,hashlib,copy
from collections import Counter
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
DATA=Path(os.environ.get('SMARTCARE_DATA_ROOT',str(ROOT))).resolve()
OLD=DATA/'outputs/larco_eval/model_finetune'
OUT=DATA/'outputs/larco_eval/stage_context_pilot';OUT.mkdir(parents=True,exist_ok=True)
from detector import Detector,CLASSES,NORMAL
from context_event import ContextEventHead
from stage_model import STAGES
ACTIVE=[i for i,n in enumerate(CLASSES) if n not in NORMAL]

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def data(det):
    first=json.loads((OLD/'dataset_manifest_train_validation.json').read_text(encoding='utf8'))
    second=json.loads((OLD/'dataset_manifest_test.json').read_text(encoding='utf8'))
    samples={**first['samples'],**second['samples']}
    metadata=next((Path.home()/'Desktop/3rd Project').glob('*/10*/SED_*_v3/meta'))
    lookup={}
    for split in ['train','validation','test']:
        tag='val' if split=='validation' else split
        frame=pd.read_csv(metadata/f'clips_{tag}.csv')
        lookup[split]={r.filename:r.stage for r in frame.itertuples()}
    sys.path.insert(0,str(next(DATA.parent.glob('becken_*'))/'src'))
    from extract_features import phase_labels
    sensors={}
    for recording in first['recordings']+second['recordings']:
        sensors[Path(recording['audio']).stem]=phase_labels(recording['sensor'],int(sf.info(recording['audio']).duration))
    names={'급수':0,'세탁':1,'불림':2,'탈수':3}
    # LARCO heating/rinsing are folded into wash, never idle->soak.
    larco={0:0,1:1,2:1,3:1,5:3}
    stages={};identities={};manifest_samples={}
    inv_path=DATA/'outputs/raw_zip_crnn_audit_20261207/inventory.json';aliases={}
    if inv_path.exists():
        for s in json.loads(inv_path.read_text(encoding='utf8'))['sources']:
            for name in [s['name'],*s['aliases']]:aliases[name]=s['sha256']
    for split,rows in samples.items():
        stages[split]=[];identities[split]=set();manifest_samples[split]=[]
        for r in rows:
            if r['anchor']:stage=names.get(lookup[split][r['filename']],-1)
            else:
                p=sensors[r['source_recording']][r['start_s']:r['start_s']+10]
                mapped=[larco.get(int(x),-1) for x in p];best,count=Counter(mapped).most_common(1)[0]
                stage=best if count>=8 else -1
            stages[split].append(stage)
            identity=aliases.get(r['source_recording'],r['source_recording']);identities[split].add(identity)
            manifest_samples[split].append(dict(source=r['source_recording'],identity=identity,stage=stage,
                wave_sha256=r['wave_sha256'],anchor=r['anchor']))
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not identities[a]&identities[b],('Physical recording leakage',a,b)
        assert not {r['wave_sha256'] for r in samples[a]}&{r['wave_sha256'] for r in samples[b]}
    encoder_hash=sha(det.assets/'best.pt');cache=OUT/'frozen_features.npz'
    if cache.exists():
        info=json.loads((OUT/'dataset.json').read_text(encoding='utf8'));assert info['encoder_sha256']==encoder_hash
        z=np.load(cache);datasets={s:dict(h=z[s+'_h'].astype(np.float32),y=z[s+'_y'].astype(np.float32),
            stage=np.asarray(stages[s]),anchor=z[s+'_anchor'].astype(bool)) for s in samples}
        return datasets,info
    datasets={}
    for split in samples:
        file=OLD/('dataset_test.npz' if split=='test' else 'dataset_train_validation.npz')
        z=np.load(file);x=z[split+'_x'].astype(np.float32);h=[]
        with torch.inference_mode():
            for begin in range(0,len(x),24):h.append(det.net.encode_frames(torch.from_numpy(x[begin:begin+24])).numpy())
        datasets[split]=dict(h=np.concatenate(h),y=z[split+'_y'].astype(np.float32),stage=np.asarray(stages[split]),anchor=z[split+'_anchor'].astype(bool))
        print('FEATURES',split,len(x),'phase_labels',dict(Counter(stages[split])),flush=True)
    info=dict(encoder_sha256=encoder_hash,stages=STAGES,samples=manifest_samples,
        physical_source_disjoint=True,exact_wave_disjoint=True,
        stage_label_source='Existing SANYO automatic stage metadata; LARCO sensor-derived coarse states. These are supplied/weak labels, not newly human-verified stage truth.',
        larco_mapping={'inlet':'inlet','heating/wash/rinse':'wash','spin':'spin','drain/idle':'unlabelled'},
        limitations=['Synthetic event labels describe injected/previously annotated sounds; background event absence is not fully verified',
        'Stage/event correlations can reflect synthesis rules rather than real causal context',
        'Prior encoder training/development overlaps source material; this is a source-disjoint adapter pilot, not a fresh independent service test',
        'Only one LARCO background recording per split; supplied SANYO stage labels are automatic',
        'LG reference 6 and 7 have different official operating contexts and are not training positives in this experiment'])
    (OUT/'dataset.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    np.savez_compressed(cache,**{s+'_'+k:v.astype(np.float16 if k=='h' else np.uint8) for s,d in datasets.items() for k,v in d.items() if k!='stage'})
    return datasets,info

def override(mode,labels):
    if mode!='oracle':return None
    p=torch.nn.functional.one_hot(torch.from_numpy(labels).clamp_min(0),4).float();p[torch.from_numpy(labels)<0]=.25
    return p

def predict(model,d,mode,override_probs=None):
    model.eval();p=[]
    with torch.inference_mode():
        for start in range(0,len(d['h']),32):
            end=start+32;ov=override_probs[start:end] if override_probs is not None else override(mode,d['stage'][start:end])
            r=model(torch.from_numpy(d['h'][start:end]),ov);p.append(torch.sigmoid(r['event_logits']).numpy())
    return np.concatenate(p)

def probabilities_to_decisions(p,config):
    output=np.zeros(p.shape,bool)
    for k,name in enumerate(CLASSES):
        c=config[name];output[:,:,k]=median_filter((p[:,:,k]>=c['thr']).astype(np.uint8),size=(1,c['med']),mode='constant')>0
    return output

def metrics(p,d,config):
    pred=probabilities_to_decisions(p,config);truth=d['y'].astype(bool);result={}
    for domain,mask,classes in [('all',np.ones(len(pred),bool),list(range(9))),('larco',~d['anchor'],ACTIVE),('prior_domain',d['anchor'],list(range(9)))]:
        pp=pred[mask];yy=truth[mask];tp=(pp&yy).sum((0,1));fp=(pp&~yy).sum((0,1));fn=(~pp&yy).sum((0,1))
        f1=2*tp/np.maximum(2*tp+fp+fn,1);expected=yy[:,:,ACTIVE].any(1);out=pp[:,:,ACTIVE].any(1)
        no_added=~expected.any(1)
        result[domain]=dict(n=int(mask.sum()),synthetic_macro_frame_f1=float(f1[classes].mean()),
            positive_event_labels=int(expected.sum()),detected_positive_event_labels=int((expected&out).sum()),
            event_presence_recall=float((expected&out).sum()/max(expected.sum(),1)),
            no_added_abnormal_label_clips=int(no_added.sum()),outputs_on_those_clips=int(out[no_added].any(1).sum()),
            per_class_frame_f1={name:float(f1[k]) for k,name in enumerate(CLASSES)})
    return result

def phase_metrics(head,d):
    head.eval()
    with torch.inference_mode():
        logits=head.stage_head(ContextEventHead.pool(torch.from_numpy(d['h'])));pred=logits.argmax(-1).numpy()
    result={}
    for name,mask in [('all',d['stage']>=0),('larco',(~d['anchor'])&(d['stage']>=0)),('prior_domain',d['anchor']&(d['stage']>=0))]:
        result[name]=dict(n=int(mask.sum()),accuracy_against_supplied_labels=float((pred[mask]==d['stage'][mask]).mean()))
    return result

def fit_stage(det,train,val):
    torch.manual_seed(20261207);head=ContextEventHead(det.net.out);optimizer=torch.optim.AdamW(head.stage_head.parameters(),lr=1e-3,weight_decay=1e-3)
    def pool(d):return ContextEventHead.pool(torch.from_numpy(d['h'])).detach()
    tr=pool(train);vx=pool(val);ty=torch.from_numpy(train['stage']).long();vy=torch.from_numpy(val['stage']).long()
    ids=np.flatnonzero(train['stage']>=0);vm=vy>=0
    count=np.bincount(train['stage'][ids],minlength=4);weights=torch.tensor(len(ids)/(4*np.maximum(count,1)),dtype=torch.float32)
    loss_fn=nn.CrossEntropyLoss(weight=weights);best=float('inf');best_epoch=0;state=None;rng=np.random.default_rng(20261207)
    for epoch in range(1,61):
        head.stage_head.train();order=rng.permutation(ids)
        for begin in range(0,len(order),32):
            ix=order[begin:begin+32];loss=loss_fn(head.stage_head(tr[ix]),ty[ix]);optimizer.zero_grad();loss.backward();optimizer.step()
        head.stage_head.eval()
        with torch.inference_mode():loss=float(loss_fn(head.stage_head(vx[vm]),vy[vm]))
        if loss<best-1e-5:best=loss;state=copy.deepcopy(head.stage_head.state_dict());best_epoch=epoch
        if epoch-best_epoch>=10:break
    head.stage_head.load_state_dict(state);return state,dict(selected_epoch=best_epoch,validation_loss=best)

def fit_event(mode,det,datasets,phase_state):
    torch.manual_seed(20261207);rng=np.random.default_rng(20261207);head=ContextEventHead(det.net.out,use_context=mode!='none')
    head.stage_head.load_state_dict(phase_state)
    for p in head.stage_head.parameters():p.requires_grad_(False)
    parameters=[p for p in head.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=3e-4,weight_decay=1e-3)
    train=datasets['train'];val=datasets['validation'];prevalence=train['y'].mean((0,1))
    weights=torch.tensor(np.sqrt(np.clip((1-prevalence)/np.maximum(prevalence,1e-6),1,30)),dtype=torch.float32)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=weights);best=-1;best_epoch=0;history=[];state=None
    for epoch in range(1,26):
        head.train();head.stage_head.eval();order=rng.permutation(len(train['h']));total=0
        for begin in range(0,len(order),24):
            ix=order[begin:begin+24];r=head(torch.from_numpy(train['h'][ix]),override(mode,train['stage'][ix]))
            loss=loss_fn(r['event_logits'],torch.from_numpy(train['y'][ix]));optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(parameters,3);optimizer.step();total+=float(loss.detach())*len(ix)
        scores=metrics(predict(head,val,mode),val,det.config)
        selection=.5*scores['larco']['synthetic_macro_frame_f1']+.5*scores['prior_domain']['synthetic_macro_frame_f1']
        history.append(dict(epoch=epoch,loss=total/len(order),selection=selection,validation=scores))
        if selection>best+1e-5:best=selection;best_epoch=epoch;state=copy.deepcopy(head.state_dict())
        if epoch%5==0:print('EVENT_HEAD',mode,epoch,'val selection',round(selection,4),flush=True)
        if epoch-best_epoch>=7:break
    head.load_state_dict(state);head.eval();folder=OUT/mode;folder.mkdir(exist_ok=True)
    torch.save(head.state_dict(),folder/'context_head.pt')
    hashes={n:sha(det.assets/n) for n in ['best.pt','norm.npz','postproc.json']}
    config=dict(mode=mode,stages=STAGES,encoder_hashes=hashes,stage_probabilities_calibrated=False,
        selected_epoch=best_epoch,validation_selection=best,architecture='shared-crnn-soft-stage-residual-v1',
        experimental=True,context_is_hard_filter=False,thresholds_changed=False)
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    return head,config

def main():
    torch.set_num_threads(2);started=time.time();det=Detector(DATA/'assets')
    for p in det.net.parameters():p.requires_grad_(False)
    before={k:v.clone() for k,v in det.net.state_dict().items()};datasets,manifest=data(det)
    phase_state,phase_selection=fit_stage(det,datasets['train'],datasets['validation'])
    candidates={};configurations={}
    for mode in ['none','predicted','oracle']:
        candidates[mode],configurations[mode]=fit_event(mode,det,datasets,phase_state)
    # Lock all candidates before computing the test metrics.
    (OUT/'selection.json').write_text(json.dumps(dict(primary='predicted',candidates=configurations),indent=2),encoding='utf8')
    results={}
    for split,d in datasets.items():
        with torch.inference_mode():base=torch.sigmoid(det.net.out(torch.from_numpy(d['h']))).numpy()
        results[split]={'baseline':metrics(base,d,det.config)}
        for mode,head in candidates.items():results[split][mode]=metrics(predict(head,d,mode),d,det.config)
    test=datasets['test'];head=candidates['predicted'];head.eval()
    with torch.inference_mode():phase_probs=torch.softmax(head.stage_head(ContextEventHead.pool(torch.from_numpy(test['h']))),-1)
    shuffled=phase_probs[torch.from_numpy(np.random.default_rng(20261207).permutation(len(phase_probs)))]
    results['test']['shuffled_context']=metrics(predict(head,test,'predicted',shuffled),test,det.config)
    results['test']['uniform_context']=metrics(predict(head,test,'predicted',torch.full_like(phase_probs,.25)),test,det.config)
    assert all(torch.equal(v,det.net.state_dict()[k]) for k,v in before.items())
    result=dict(metrics=results,phase_selection=phase_selection,phase_metrics={s:phase_metrics(head,d) for s,d in datasets.items()},
        primary='predicted',encoder_frozen_verified=True,thresholds_unchanged=True,service_model_replaced=False,
        extra_parameters=sum(p.numel() for name,p in head.named_parameters() if not name.startswith('base_out.')),
        limitations=manifest['limitations'],wall_seconds=round(time.time()-started,1))
    (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('COMPLETE',json.dumps({mode:{domain:{k:v for k,v in values.items() if k!='per_class_frame_f1'} for domain,values in domains.items()} for mode,domains in results['test'].items()}),flush=True)
    print('PHASE_METRICS',json.dumps(result['phase_metrics']),flush=True)

if __name__=='__main__':main()
