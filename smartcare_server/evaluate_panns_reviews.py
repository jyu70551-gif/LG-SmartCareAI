"""Frozen-checkpoint regression on historical human-reviewed audible 15s clips.

These were mined using an older model, so this is a selected hard-case review,
not a random service false-positive-rate estimate or an untouched benchmark.
Human actual_event labels are coarse event presence, not faults/alert necessity.
"""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import torch
from detector import Detector
from panns_event import PannsEncoder,PannsEventHead,PannsGruEventHead
from prepare_panns_transfer import DATA,OUT,WEIGHT,digest
from train_panns_transfer import RUN


def main():
    torch.set_num_threads(2)
    chosen=json.loads((RUN/'selection.json').read_text(encoding='utf8'))['chosen']
    labels_path=DATA/'outputs/larco_eval/review_adaptation/human_reviews.json'
    labels=json.loads(labels_path.read_text(encoding='utf8'))
    candidates_path=DATA/'outputs/larco_eval/normal_expansion/review/candidates.json'
    candidates=json.loads(candidates_path.read_text(encoding='utf8'))
    assert labels['model_hash']==candidates['model_hash']
    known={r['id']:r for r in candidates['review_clips']}
    old=DATA/'outputs/larco_eval/model_finetune'
    train_meta=json.loads((old/'dataset_manifest_train_validation.json').read_text(encoding='utf8'))
    fit_sources={r['source_recording'] for r in train_meta['samples']['train']}
    dev_sources=fit_sources|{r['source_recording'] for r in train_meta['samples']['validation']}
    encoder=PannsEncoder(OUT/'pretrained'/WEIGHT)
    base=Detector(DATA/'assets');heads={};hashes={}
    for mode,key in chosen.items():
        folder=RUN/key;config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        assert config['encoder_sha256']==digest(OUT/'pretrained'/WEIGHT)
        head=PannsEventHead(config['use_context'])
        head.load_state_dict(torch.load(folder/'event_head.pt',map_location='cpu',weights_only=True));head.eval()
        heads[mode]=head;hashes[mode]=digest(folder/'event_head.pt')
    pilot=OUT/'no_context/20261207/event_head.pt'
    if (OUT/'gru_head_pilot/frozen_evaluation_plan.json').exists():
        plan=json.loads((OUT/'gru_head_pilot/frozen_evaluation_plan.json').read_text(encoding='utf8'))
        assert digest(pilot)==plan['checkpoint_sha256']
        head=PannsGruEventHead(False)
        head.load_state_dict(torch.load(pilot,map_location='cpu',weights_only=True));head.eval()
        heads['gru_pilot_single_seed']=head;hashes['gru_pilot_single_seed']=digest(pilot)
    rows=[]
    for review in labels['reviews']:
        if review['decision'] not in ('normal_operation','actual_event'):continue
        item=known[review['id']]
        assert review['cycle_id']==item['cycle_id']
        audio=DATA/'outputs/larco_eval/normal_expansion/review/clips'/Path(item['clip_url']).name
        wave,sr=sf.read(audio,dtype='float32');assert sr==16000 and wave.shape==(240000,)
        # Cover all audible 15s with two overlapping real 10s inputs, no silence.
        pcm=(np.clip(np.stack([wave[:160000],wave[-160000:]]),-1,1-1/32768)*32768).astype('<i2')
        output={mode:[] for mode in ['crnn',*heads]}
        with torch.inference_mode():
            features=encoder(torch.from_numpy(pcm.astype(np.float32)/32768))
            for mode,head in heads.items():
                probabilities=head(features)['event_logits'].sigmoid().numpy()
                for p in probabilities:output[mode].extend(e for e in base.events_from_probabilities(p) if not e['normal'])
        for chunk in pcm:output['crnn'].extend(e for e in base.detect(chunk.tobytes()) if not e['normal'])
        row=dict(id=item['id'],source=item['cycle_id'],decision=review['decision'],
            source_not_in_head_train=item['cycle_id'] not in fit_sources,
            source_not_in_head_train_or_validation=item['cycle_id'] not in dev_sources,
            clip_sha256=digest(audio),outputs={mode:dict(detected=bool(events),labels=sorted({e['label'] for e in events})) for mode,events in output.items()})
        rows.append(row)
        print('REVIEW',len(rows),review['decision'],{m:v['detected'] for m,v in row['outputs'].items()},flush=True)
    summary={}
    for group,selected in [('all_reviewed',rows),('source_not_in_head_train_or_validation',[r for r in rows if r['source_not_in_head_train_or_validation']])]:
        summary[group]={}
        for mode in ['crnn',*heads]:
            neg=[r for r in selected if r['decision']=='normal_operation'];pos=[r for r in selected if r['decision']=='actual_event']
            summary[group][mode]=dict(normal_clips=len(neg),normal_clips_with_abnormal_output=sum(r['outputs'][mode]['detected'] for r in neg),
                coarse_actual_event_clips=len(pos),detected_coarse_actual_event_clips=sum(r['outputs'][mode]['detected'] for r in pos))
    result=dict(summary=summary,records=rows,human_review_sha256=digest(labels_path),checkpoint_hashes=hashes,
        limitations=['Historically mined hard cases, not randomly sampled normal operation or a new independent test',
        'The user marked audible 15s clips only; no invented frame labels, event subtype, fault or alert-necessity labels',
        'Outputs use any of the six abnormal-named model classes; normal door/gear outputs do not count',
        'Two overlapping 10s windows cover each 15s clip; detections are counted once at clip level'])
    (RUN/'review_evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('REVIEW_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
