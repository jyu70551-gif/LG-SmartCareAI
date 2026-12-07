"""Bounded reference fitting with a frozen, independent stage CNN.

Sharp-water positives are one user-selected reference, not pressure/fault truth.
Reference reuse across backgrounds is a fitting check, never an unseen test.
"""
import os
os.environ['REFERENCE_CONTEXT_RUN']=os.environ.get('SEPARATED_CONTEXT_RUN','independent_stage_no_lg_squeak_v1')
from pathlib import Path
import json,math,shutil,time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
import train_reference_context as source
from separated_stage_event import SeparatedEventHead,SeparatedStageDetector,phase_features,VERSION
from spectral_context_event import inlet_spectral_features
from stage_model import StageCNN,STAGES
from detector import Detector,CLASSES
from reference_policy import allowed_reference,EXCLUDED_REFERENCES

OUT=source.OUT;FOLDER=OUT/'spectral';FOLDER.mkdir(exist_ok=True)


def cache(det,phase,row,temperature):
    parts={k:[] for k in ['h','f','p']}
    with torch.no_grad():
        for a in range(0,len(row['x']),32):
            x=torch.from_numpy(row['x'][a:a+32])
            parts['h'].append(det.net.encode_frames(x).numpy())
            parts['f'].append(inlet_spectral_features(x,det.mu,det.sd).numpy())
            parts['p'].append((phase(phase_features(x,det.mu,det.sd))/temperature).softmax(-1).numpy())
    row.update({k:np.concatenate(v) for k,v in parts.items()})


def run(head,row):
    return head(*[torch.from_numpy(row[k]) for k in ['h','f','p']])


def main():
    started=time.time();torch.manual_seed(20261207);torch.set_num_threads(2);rng=np.random.default_rng(20261207)
    det=Detector(source.DATA/'assets');d,oldbags,direct,mean,scale,manifest=source.prepare(det)
    stage_folder=source.DATA/'assets/stage_cnn/improved'
    cfg=json.loads((stage_folder/'config.json').read_text(encoding='utf8'))
    assert source.sha(stage_folder/'best.pt')==cfg['weights_sha256']
    phase=StageCNN('improved');phase.load_state_dict(torch.load(stage_folder/'best.pt',weights_only=True)['net']);phase.eval()
    for p in phase.parameters():p.requires_grad_(False)
    # Rebuild reference mixtures with source-disjoint, matching-stage backgrounds.
    # Previous random-stage mixtures are deliberately discarded.
    bags={s:[b for b in rows if not b['reference']] for s,rows in oldbags.items()}
    refs=[]
    for name,label,stage,path in [
        ('samsung_running_metallic_noise_original.mp3',3,3,source.REFS),
        ('bosch_running_coin_hairpin_pump_original.mp3',3,3,source.REFS),
        ('WM_noise3_watersupply.mp3',0,0,source.DATA/'outputs/raw_zip_crnn_audit_20261207/lg_references')]:
        file=path/name
        if not allowed_reference(file):continue
        y,sr=sf.read(file,dtype='float32',always_2d=True);y=y.mean(1);g=math.gcd(sr,16000)
        if sr!=16000:y=resample_poly(y,16000//g,sr//g).astype(np.float32)
        refs.append((name,label,stage,y));manifest['references'].append(dict(name=name,sha256=source.sha(file),user_stage=STAGES[stage],label=CLASSES[label]))
    for split,row in d.items():
        waves=np.load(source.DATA/f'outputs/larco_eval/panns_transfer/{split}_pcm16.npy',mmap_mode='r')
        assert waves.shape==(len(row['x']),160000)
        clean=~row['y'][:,:,source.ACTIVE].any((1,2))
        for name,label,stage,y in refs:
            pool=np.flatnonzero(clean&(row['stage']==stage));assert len(pool),(split,stage)
            for n in range(8 if split=='train' else 3):
                ix=int(rng.choice(pool));bg=waves[ix].astype(np.float32)/32768
                snippets=[];valid=[]
                starts=sorted(set([*range(0,max(1,len(y)-160000+1),160000),max(0,len(y)-160000)]))
                for a in starts:
                    ref=y[a:a+160000];wave=bg.copy();offset=(160000-len(ref))//2
                    snr=float(rng.choice([3,9]));scale_ref=(float(np.sqrt(np.mean(bg[offset:offset+len(ref)]**2)))+1e-8)/(float(np.sqrt(np.mean(ref**2)))+1e-8)*10**(snr/20)
                    wave[offset:offset+len(ref)]+=ref*scale_ref;peak=np.abs(wave).max()
                    if peak>.98:wave*=.98/peak
                    snippets.append(wave);t=np.arange(250)*640;valid.append((t<offset+len(ref))&(t+640>offset))
                bags[split].append(dict(id=name+'__'+str(n),source=name,positive=True,reference=True,allowed=[label],
                    x=source.features(det,np.stack(snippets)),valid=np.stack(valid),background_index=ix,background_stage=STAGES[stage]))
        cache(det,phase,row,cfg['temperature'])
        for b in bags[split]:cache(det,phase,b,cfg['temperature'])
    for b in direct:cache(det,phase,b,cfg['temperature'])
    head=SeparatedEventHead(det.net.out)
    # Do not inherit the targeted adapter: it was fitted using the excluded LG clip.
    head.load_state_dict(torch.load(source.BASE/'context_head.pt',weights_only=True),strict=False)
    head.spectral_mean.copy_(mean);head.spectral_scale.copy_(scale)
    params=[p for p in head.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=5e-4,weight_decay=1e-3)
    tr=d['train'];neg=[b for b in bags['train'] if not b['positive']];pos=[b for b in bags['train'] if b['reference']]+direct
    # Generic inlet labels are NOT sharp-water labels. Only clean legacy samples
    # serve as explicitly weak normal proxies; old inlet-positive frames are ignored.
    clean=~tr['y'][:,:,source.ACTIVE].any((1,2));history=[]
    for epoch in range(1,21):
        head.train();head.stage_head.eval();head.event_adapter.eval();order=rng.permutation(len(tr['h']));total=0
        for step,a in enumerate(range(0,len(order),24)):
            ix=order[a:a+24];row={k:tr[k][ix] for k in ['h','f','p']};out=run(head,row)['raw_event_logits']
            loss=nn.functional.binary_cross_entropy_with_logits(out[:,:,3:5],torch.from_numpy(tr['y'][ix,:,3:5]))
            keep=clean[ix]
            if keep.any():loss=loss+.5*nn.functional.softplus(out[keep,:,0]).mean()
            nb=neg[int(rng.integers(len(neg)))];pb=pos[(step+epoch)%len(pos)]
            loss=loss+source.weak_loss(run(head,nb)['raw_event_logits'],nb,det.config)
            loss=loss+source.weak_loss(run(head,pb)['raw_event_logits'],pb,det.config)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,3);optimizer.step();total+=float(loss.detach())
        history.append(dict(epoch=epoch,loss=total/(step+1)))
        if epoch%5==0:print('SEPARATED_EPOCH',epoch,history[-1]['loss'],flush=True)
    head.eval();assets=FOLDER/'encoder_assets';assets.mkdir(exist_ok=True)
    for name in ['best.pt','norm.npz','postproc.json','sound_types.csv']:shutil.copy2(det.assets/name,assets/name)
    shutil.copy2(stage_folder/'best.pt',FOLDER/'phase.pt');torch.save(head.state_dict(),FOLDER/'context_head.pt')
    config=dict(architecture=VERSION,classes=CLASSES,stages=STAGES,encoder_hashes={n:source.sha(assets/n) for n in ['best.pt','norm.npz','postproc.json']},
        phase_sha256=source.sha(FOLDER/'phase.pt'),phase_temperature=cfg['temperature'],stage_threshold=.5,
        independent_phase_frozen=True,stage_probabilities_calibrated=False,experimental=True,epochs=20,
        inlet_policy_excludes=['coin_hits','snag_squeal'],water_output='User sharp-water reference similarity, not generic water presence or calibrated pain/pressure',
        generic_water_labels_reused_as_sharp_positive=False,thresholds_changed=False,service_model_replaced=False,
        excluded_references=EXCLUDED_REFERENCES,initial_context_sha256=source.sha(source.BASE/'context_head.pt'),
        initial_context_run=source.BASE.parent.name,reference_adapter_initialized_fresh=True)
    (FOLDER/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    manifest.update(independent_phase_frozen=True,reference_mixtures_rebuilt_with_matching_stage=True,raw_audit_case_used_for_training=False,
        limitations=manifest['limitations']+['One sharp-water reference source; no independent sharp-water accuracy or calibrated SPL/pain claim',
        'Independent pretrained stage classifier can still confuse stages; accepted-inlet exclusion deliberately suppresses even real metal/squeak during filling'])
    manifest['weak_bags']={s:[{k:b[k] for k in ['id','source','positive','allowed','reference']} for b in rows] for s,rows in bags.items()}
    assert not any(source_row['name'] in EXCLUDED_REFERENCES for source_row in manifest['references'])
    assert not any(b['source'] in EXCLUDED_REFERENCES for rows in bags.values() for b in rows)
    (OUT/'dataset.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    results={}
    with torch.no_grad():
        for split in ['validation','test']:
            records=[]
            for b in bags[split]:
                out=run(head,b);p=out['event_logits'].sigmoid().numpy();decisions=source.prior.probabilities_to_decisions(p,det.config)&b['valid'][:,:,None]
                records.append(dict(id=b['id'],reference=b['reference'],positive=b['positive'],allowed=b['allowed'],detected=bool(decisions[:,:,b['allowed']].any()),stage_probabilities=out['stage_probabilities'].numpy().tolist()))
            results[split]=records
    loaded=SeparatedStageDetector(assets,FOLDER)
    with sf.SoundFile(source.DATA/'outputs/raw_zip_crnn_audit_20261207/audio/src_001_170329_1501.flac') as f:
        f.seek(360*16000);pcm=f.read(160000,dtype='int16').astype('<i2').tobytes()
    case=loaded.detect_with_context(pcm)
    assert case['stage_estimate']=='inlet' and not any(e['label'] in ['coin_hits','snag_squeal'] for e in case['events'])
    result=dict(config=config,checks=results,user_case_170329_1501_at_360s=case,limitations=manifest['limitations'],wall_seconds=round(time.time()-started,1),service_model_replaced=False)
    (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('SEPARATED_COMPLETE',case,flush=True)


if __name__=='__main__':main()
