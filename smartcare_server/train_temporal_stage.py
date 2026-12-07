"""Train one small causal stage GRU on existing stage labels, with source splits.

No new event-negative labels, reference mixtures, or reported audit-case labels
are used for fitting. Pseudo stage labels are not independent human truth.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import csv,json,copy,time,shutil,hashlib
import numpy as np
import soundfile as sf
import torch
from torch import nn
from detector import Detector
from stage_model import StageCNN,STAGES,STAGE_NAMES
from separated_stage_event import phase_features
from temporal_stage import CausalStageGRU,stage_vectors,causal_windows,WINDOWS
from train_stage_cnn import metrics

DATA=Path(os.environ['SMARTCARE_DATA_ROOT']);OUT=DATA/'outputs/larco_eval'/os.environ.get('TEMPORAL_STAGE_RUN','temporal_stage_no_lg_squeak_v1');OUT.mkdir(exist_ok=True)
OLD=DATA/'outputs/raw_zip_crnn_audit_20261207'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    start=time.time();torch.set_num_threads(2);torch.manual_seed(20261207);rng=np.random.default_rng(20261207)
    det=Detector(DATA/'assets');phase=StageCNN('improved');folder=DATA/'assets/stage_cnn/improved'
    cfg=json.loads((folder/'config.json').read_text(encoding='utf8'));assert sha(folder/'best.pt')==cfg['weights_sha256']
    phase.load_state_dict(torch.load(folder/'best.pt',weights_only=True)['net']);phase.eval()
    inv=json.loads((OLD/'inventory.json').read_text(encoding='utf8'));vectors={}
    cache=OUT/'stage_vectors.npz'
    fingerprint=dict(phase_sha256=sha(folder/'best.pt'),norm_sha256=sha(DATA/'assets/norm.npz'),inventory_sha256=sha(OLD/'inventory.json'),version=1)
    if cache.exists():
        assert json.loads((OUT/'stage_vectors.json').read_text(encoding='utf8'))==fingerprint,'Stage feature cache provenance changed'
        with np.load(cache) as z:vectors={k:z[k] for k in z.files}
    else:
        for source in inv['sources']:
            pcm,sr=sf.read(OLD/'audio'/(source['id']+'.flac'),dtype='int16');assert sr==16000
            full=len(pcm)//160000;rows=[]
            with torch.no_grad():
                for a in range(0,full,48):
                    wave=pcm[a*160000:min(a+48,full)*160000].reshape(-1,160000).astype(np.float32)/32768
                    mel=torch.log(det.mel(torch.from_numpy(wave))+1e-8)[:,:,:500]
                    x=(mel-torch.from_numpy(det.mu)[None])/torch.from_numpy(det.sd)[None]
                    rows.append(stage_vectors(phase,phase_features(x,det.mu,det.sd)).numpy())
            vectors[source['id']]=np.concatenate(rows);print('CACHE',source['name'],full,flush=True)
        np.savez_compressed(cache,**vectors)
        (OUT/'stage_vectors.json').write_text(json.dumps(fingerprint,indent=2),encoding='utf8')
    label_path=next((Path.home()/'Desktop/3rd Project').glob('*/10*/labels_10s.csv'))
    labels=list(csv.DictReader(label_path.open(encoding='utf-8-sig')))
    source_lookup={name:s for s in inv['sources'] for name in [s['name'],*s['aliases']]}
    splits={k:[] for k in ['train','val','test']};records=[]
    for split,key in [('train','training_recordings'),('val','validation_recordings'),('test','test_recordings')]:
        for name in cfg[key]:
            src=source_lookup[name];v=torch.from_numpy(vectors[src['id']]);w,lengths,_=causal_windows(v)
            y=np.full(len(v),-1,dtype=np.int64)
            for r in labels:
                if r['file']==name and r['reliability'].startswith('높음') and r['state'] in STAGE_NAMES:
                    index=round(float(r['start_s'])/10)
                    if index<len(y):y[index]=STAGE_NAMES.index(r['state'])
            valid=y>=0;assert valid.any()
            splits[split].append(dict(w=w[valid],lengths=lengths[valid],y=torch.from_numpy(y[valid]),
                base=(v[valid,-4:]/cfg['temperature']).numpy(),id=src['id']))
            records.append(dict(source=name,sha256=src['sha256'],split=split,labeled_windows=int(valid.sum()),all_context_windows=len(v)))
    for a,b in [('train','val'),('train','test'),('val','test')]:assert not ({r['sha256'] for r in records if r['split']==a}&{r['sha256'] for r in records if r['split']==b})
    arrays={s:{k:torch.cat([r[k] for r in rows]) for k in ['w','lengths','y']} for s,rows in splits.items()}
    net=CausalStageGRU();optimizer=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=1e-3)
    tr=arrays['train'];weights=torch.bincount(tr['y'],minlength=4).float();weights=(len(tr['y'])/(4*weights)).sqrt()
    history=[];best=None
    def predict(row,history=True):
        net.eval();pred=[]
        with torch.no_grad():
            for a in range(0,len(row['y']),128):
                w=row['w'][a:a+128];lengths=row['lengths'][a:a+128]
                if not history:w=torch.stack([w[i,int(n)-1:int(n)] for i,n in enumerate(lengths)]);lengths=torch.ones(len(w),dtype=torch.long)
                pred.append(net(w,lengths).numpy())
        return np.concatenate(pred)
    for epoch in range(1,31):
        net.train();order=rng.permutation(len(tr['y']));loss_sum=0
        for a in range(0,len(order),96):
            ix=order[a:a+96];logits=net(tr['w'][ix],tr['lengths'][ix]);loss=nn.functional.cross_entropy(logits,tr['y'][ix],weight=weights,label_smoothing=.02)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);optimizer.step();loss_sum+=float(loss.detach())
        val=metrics(arrays['val']['y'].numpy(),predict(arrays['val']).argmax(1));history.append(dict(epoch=epoch,loss=loss_sum,validation=val))
        if best is None or val['macro_f1']>best[0]:best=(val['macro_f1'],epoch,copy.deepcopy(net.state_dict()))
        if epoch%5==0:print('GRU_EPOCH',epoch,'validation_f1',val['macro_f1'],flush=True)
    net.load_state_dict(best[2]);net.eval();torch.save(net.state_dict(),OUT/'temporal_stage.pt')
    results={}
    for split,row in arrays.items():
        y=row['y'].numpy();base=np.concatenate([r['base'] for r in splits[split]])
        results[split]=dict(independent_cnn=metrics(y,base.argmax(1)),temporal_gru=metrics(y,predict(row).argmax(1)),
            same_gru_current_window_only=metrics(y,predict(row,False).argmax(1)))
    user=source_lookup['170329_1501.mp3'];assert user['sha256'] not in {r['sha256'] for r in records};v=torch.from_numpy(vectors[user['id']]);w,lengths,_=causal_windows(v)
    with torch.no_grad():p=net(w,lengths).softmax(-1).numpy();old=(v[:,-4:]/cfg['temperature']).softmax(-1).numpy()
    examples=[dict(start_s=i*10,independent=dict(zip(STAGES,old[i].tolist())),temporal=dict(zip(STAGES,p[i].tolist()))) for i in [4,5,6,7,35,36]]
    # Only the phase output changes: copy the previous frozen event assets exactly.
    base=DATA/'outputs/larco_eval'/os.environ.get('TEMPORAL_EVENT_RUN','independent_stage_no_lg_squeak_v1')/'spectral';out=OUT/'spectral';out.mkdir(exist_ok=True)
    shutil.copytree(base/'encoder_assets',out/'encoder_assets',dirs_exist_ok=True)
    for name in ['context_head.pt','phase.pt']:shutil.copy2(base/name,out/name)
    shutil.copy2(OUT/'temporal_stage.pt',out/'temporal_stage.pt')
    config=json.loads((base/'config.json').read_text(encoding='utf8'))
    config.update(temporal_stage=dict(windows=WINDOWS,history_seconds=50,current_seconds=10,causal=True,hidden=64,sha256=sha(out/'temporal_stage.pt'),selected_epoch=best[1]),
        stage_probabilities_calibrated=False,event_weights_changed=False,new_event_negative_labels=False)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    report=dict(metrics=results,user_reported_case=examples,selected_epoch=best[1],source_splits=records,labels_sha256=sha(label_path),
        phase_encoder_sha256=sha(folder/'best.pt'),event_head_sha256=sha(out/'context_head.pt'),event_head_unchanged=sha(out/'context_head.pt')==sha(base/'context_head.pt'),
        event_training_performed=False,user_reported_recording_excluded_from_fit=True,limitations=[
        'Existing high-reliability stage labels include pseudo labels; agreement is not independently measured human stage accuracy',
        'Validation/test sources were excluded from GRU fitting but have been reused in earlier project development',
        'No future audio, absolute elapsed-time input, fixed cycle order, or prediction smoothing is used',
        'Uses current window plus at most 50 seconds of past audio; transitions may still be delayed',
        'Source session/gaps require history reset; this experiment is not enabled in the production server'],wall_seconds=round(time.time()-start,1))
    (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8');(OUT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('GRU_COMPLETE',json.dumps(dict(metrics=results,user_case=examples)),flush=True)


if __name__=='__main__':main()
