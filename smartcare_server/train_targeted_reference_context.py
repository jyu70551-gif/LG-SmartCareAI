"""Frozen prior CRNN/context; update only inlet/metal/squeak residual outputs."""
import os
STAGE_WEIGHTED=os.environ.get('STAGE_WEIGHTED','0')=='1'
os.environ['REFERENCE_CONTEXT_RUN']='reference_context_spin_weighted_no_lg_squeak_v1' if STAGE_WEIGHTED else 'reference_context_targeted_no_lg_squeak_v1'
from pathlib import Path
import copy,json,shutil,time
import numpy as np
import torch
from torch import nn
import train_reference_context as source
from spectral_context_event import TargetedContextHead,StageWeightedContextHead,inlet_spectral_features,SPECTRAL_VERSION,FEATURE_NAMES
from detector import Detector,CLASSES
import train_context_event as prior
OUT=source.OUT


def cache(det,row):
    hs=[];fs=[]
    with torch.inference_mode():
        for a in range(0,len(row['x']),32):
            x=torch.from_numpy(row['x'][a:a+32]);hs.append(det.net.encode_frames(x).numpy());fs.append(inlet_spectral_features(x,det.mu,det.sd).numpy())
    row['h']=np.concatenate(hs);row['f']=np.concatenate(fs)


def predict(head,d):
    head.eval();values=[]
    with torch.inference_mode():
        for a in range(0,len(d['h']),32):values.append(head(torch.from_numpy(d['h'][a:a+32]),torch.from_numpy(d['f'][a:a+32]))['event_logits'].sigmoid().numpy())
    return np.concatenate(values)


def evaluate_bags(head,bags,det):
    head.eval();rows=[]
    with torch.inference_mode():
        for b in bags:
            p=head(torch.from_numpy(b['h']),torch.from_numpy(b['f']))['event_logits'].sigmoid().numpy()
            out=prior.probabilities_to_decisions(p,det.config)&b['valid'][:,:,None]
            rows.append(dict(id=b['id'],source=b['source'],positive=b['positive'],reference=b['reference'],
                detected=bool(out[:,:,b['allowed']].any()),labels=[CLASSES[k] for k in source.ACTIVE if out[:,:,k].any()]))
    neg=[r for r in rows if not r['positive']];pos=[r for r in rows if r['positive'] and not r['reference']];refs=[r for r in rows if r['reference']]
    return dict(normal_n=len(neg),normal_outputs=sum(r['detected'] for r in neg),coarse_positive_n=len(pos),
        coarse_positive_detected=sum(r['detected'] for r in pos),reference_bags=len(refs),reference_detected=sum(r['detected'] for r in refs),records=rows)


def train(mode,det,d,bags,direct,mean,scale,teacher):
    torch.manual_seed(20261207);rng=np.random.default_rng(20261207)
    head=StageWeightedContextHead(det.net.out) if STAGE_WEIGHTED else TargetedContextHead(det.net.out)
    head.context_dropout=0;head.use_spectral=mode=='spectral'
    initial=source.DATA/'outputs/larco_eval/reference_context_targeted_no_lg_squeak_v1/spectral/context_head.pt' if STAGE_WEIGHTED else source.BASE/'context_head.pt'
    head.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True),strict=False)
    head.spectral_mean.copy_(mean);head.spectral_scale.copy_(scale)
    params=[p for p in head.parameters() if p.requires_grad]
    starting_validation=prior.metrics(predict(head,d['validation']),d['validation'],det.config)['all']
    optimizer=torch.optim.AdamW(params,lr=5e-4,weight_decay=1e-3)
    tr=d['train'];prevalence=tr['y'].mean((0,1))
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.sqrt(np.clip((1-prevalence)/np.maximum(prevalence,1e-6),1,30)),dtype=torch.float32))
    negatives=[b for b in bags['train'] if not b['positive']]
    references=[b for b in bags['train'] if b['reference']]+direct
    folder=OUT/mode;folder.mkdir(exist_ok=True);history=[];best=None
    for epoch in range(1,(20 if STAGE_WEIGHTED else 40)+1):
        head.train();head.stage_head.eval();head.event_adapter.eval();order=rng.permutation(len(tr['h']))
        for step,a in enumerate(range(0,len(order),24)):
            ix=order[a:a+24];negative=negatives[int(rng.integers(len(negatives)))];reference=references[(step+epoch)%len(references)]
            h=torch.from_numpy(np.concatenate([tr['h'][ix],negative['h'],reference['h']]))
            f=torch.from_numpy(np.concatenate([tr['f'][ix],negative['f'],reference['f']]))
            output=head(h,f);logits=output['event_logits'];n=len(ix);end=n+len(negative['h'])
            loss=criterion(logits[:n],torch.from_numpy(tr['y'][ix]))+.3*nn.functional.binary_cross_entropy_with_logits(logits[:n],torch.from_numpy(teacher[ix]))
            loss=loss+source.weak_loss(logits[n:end],negative,det.config)+source.weak_loss(logits[end:],reference,det.config)
            if STAGE_WEIGHTED:
                labels=torch.from_numpy(tr['stage'][ix]).long();valid=labels>=0
                if valid.any():loss=loss+nn.functional.cross_entropy(output['stage_logits'][:n][valid],labels[valid])
                # Source phase applies to reference support, not the whole mixed background.
                phase=head.phase_logits_for(h[end:],torch.from_numpy(reference['valid']))
                loss=loss+nn.functional.cross_entropy(phase,torch.full((len(phase),),3,dtype=torch.long))
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,3);optimizer.step()
        if epoch%2 and epoch!=1:continue
        legacy=prior.metrics(predict(head,d['validation']),d['validation'],det.config)
        review=evaluate_bags(head,bags['validation'],det);native=evaluate_bags(head,direct,det)
        balanced=.5*(1-review['normal_outputs']/max(review['normal_n'],1)+review['coarse_positive_detected']/max(review['coarse_positive_n'],1))
        score=.5*legacy['all']['synthetic_macro_frame_f1']+.2*balanced+.15*review['reference_detected']/max(review['reference_bags'],1)+.15*native['reference_detected']/max(native['reference_bags'],1)
        history.append(dict(epoch=epoch,validation=legacy,review=review,native_training_reference_check=native,selection_score=score))
        if best is None or score>best[0]:best=(score,epoch,copy.deepcopy(head.state_dict()))
        if epoch%10==0:print('TARGETED',mode,epoch,'F1',round(legacy['all']['synthetic_macro_frame_f1'],4),'mixed',review['reference_detected'],'/9','native',native['reference_detected'],'/2',flush=True)
    head.load_state_dict(best[2]);head.eval()
    final_validation=prior.metrics(predict(head,d['validation']),d['validation'],det.config)['all']
    eligible=final_validation['synthetic_macro_frame_f1']>=starting_validation['synthetic_macro_frame_f1']-.03 and final_validation['event_presence_recall']>=starting_validation['event_presence_recall']-.05
    # Non-target logits are guaranteed unchanged structurally and checked here.
    p=predict(head,d['train']);untouched=[1,2,5,6,7,8]
    assert np.array_equal(p[:,:,untouched],teacher[:,:,untouched])
    assets=folder/'encoder_assets';assets.mkdir(exist_ok=True)
    for name in ['best.pt','norm.npz','postproc.json','sound_types.csv']:shutil.copy2(source.DATA/'assets'/name,assets/name)
    torch.save(head.state_dict(),folder/'context_head.pt')
    config=dict(mode='predicted',classes=CLASSES,stages=prior.STAGES,spectral_version=SPECTRAL_VERSION,
        use_spectral=mode=='spectral',targeted_reference_adapter=True,feature_names=FEATURE_NAMES,
        stage_weighted=STAGE_WEIGHTED,context_gain=3. if STAGE_WEIGHTED else 1.,stage_loss_weight=1. if STAGE_WEIGHTED else 0.,reference_source_stage='spin' if STAGE_WEIGHTED else None,
        encoder_hashes={n:source.sha(assets/n) for n in ['best.pt','norm.npz','postproc.json']},
        selected_epoch=best[1],selection_score=best[0],eligible=eligible,experimental=True,
        unchanged_event_classes=[CLASSES[k] for k in untouched],encoder_frozen=True,prior_context_head_frozen=True,
        stage_probabilities_calibrated=False,thresholds_changed=False,
        fitting_note='Unmixed Samsung/Bosch references are training inputs too; their fitting check is not independent validation')
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    return head,config


def main():
    started=time.time();torch.set_num_threads(2);det=Detector(source.DATA/'assets')
    d,bags,direct,mean,scale,manifest=source.prepare(det)
    manifest['unmixed_long_references_in_training']=True;manifest['frozen_non_target_outputs']=[CLASSES[k] for k in [1,2,5,6,7,8]]
    manifest['reference_source_stage_user_confirmed']='spin' if STAGE_WEIGHTED else None
    (OUT/'dataset.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    for row in d.values():cache(det,row)
    for rows in [*bags.values(),direct]:
        for row in rows:cache(det,row)
    baseline=TargetedContextHead(det.net.out).eval();baseline.context_dropout=0
    baseline.load_state_dict(torch.load(source.BASE/'context_head.pt',map_location='cpu',weights_only=True),strict=False)
    baseline.spectral_mean.copy_(mean);baseline.spectral_scale.copy_(scale)
    teacher=predict(baseline,d['train']);models={};configs={}
    for mode in (['spectral'] if STAGE_WEIGHTED else ['reference_only','spectral']):models[mode],configs[mode]=train(mode,det,d,bags,direct,mean,scale,teacher)
    (OUT/'selection.json').write_text(json.dumps(dict(primary='spectral',candidates=configs),indent=2),encoding='utf8')
    results={}
    for mode,head in [('baseline',baseline),*models.items()]:
        results[mode]=dict(strong={s:prior.metrics(predict(head,row),row,det.config) for s,row in d.items()},
            reviewed_and_reference_bags={s:evaluate_bags(head,rows,det) for s,rows in bags.items()},
            unmixed_training_reference_check=evaluate_bags(head,direct,det))
    result=dict(primary='spectral',models=results,selection=configs,service_model_replaced=False,
        thresholds_changed=False,unchanged_non_target_logits_verified=True,limitations=manifest['limitations'],wall_seconds=round(time.time()-started,1))
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('TARGETED_COMPLETE',json.dumps({m:dict(test_f1=v['strong']['test']['all']['synthetic_macro_frame_f1'],native=v['unmixed_training_reference_check']['records'],review={k:n for k,n in v['reviewed_and_reference_bags']['test'].items() if k!='records'}) for m,v in results.items()}),flush=True)


if __name__=='__main__':main()
