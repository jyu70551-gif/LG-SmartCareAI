"""Live replay of one-label windows, exact majority and background controls."""
import argparse,json,hashlib
from pathlib import Path
from urllib.request import Request,urlopen
import soundfile as sf
import torch
from representative_event import LABELS,majority_decisions
from representative_runtime import RepresentativeEvaluator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);ap.add_argument('--base-url',default='http://127.0.0.1:8034');args=ap.parse_args()
    root=Path(args.data_root);gallery=root/'outputs/normal_cycle_waveforms_20261208';out=gallery/'representative_joint_demo_20261209'
    data=json.loads((out/'results.json').read_text(encoding='utf8'));measurements=[]
    with urlopen(args.base_url+'/api/examples',timeout=10) as f:info=json.load(f)
    assert info['decision_mode']=='representative' and info['model']=='representative_joint_v1'
    for example in info['examples']:
        request=Request(args.base_url+'/api/analyze-example',data=json.dumps({'id':example['id']}).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=35) as f:reply=json.load(f)
        assert reply['result_is_fresh_inference'] and reply['decision_mode']=='representative'
        rows=reply['window_representatives'];assert len(rows)==5
        assert all(r['label'] in LABELS+['hold'] and r['start_s']==i*10 and r['end_s']==(i+1)*10 for i,r in enumerate(rows))
        assert majority_decisions(rows)==reply['decisions']
        assert sum(x['passed'] for x in reply['decisions'])<=1
        if example['id'].startswith('review_'):
            stress=json.loads((out/'cofire_comparison.json').read_text(encoding='utf8'))
            offline=next(r for r in stress['rows'] if r['number']==int(example['id'].split('_')[1]))
            assert [r['label'] for r in rows]==offline['representatives']
        else:
            offline=next(r for r in data['rows'] if r['id']==example['id'])
            assert [r['label'] for r in rows]==[r['label'] for r in offline['result']['window_representatives']]
        assert reply['weights_sha256']==data['model_hashes']['head']
        measurements.append(dict(id=example['id'],representatives=[r['label'] for r in rows],
                                 passed=[d['label'] for d in reply['decisions'] if d['passed']],processing_s=reply['measured_processing_s']))
        print('VERIFIED_LIVE',example['id'],measurements[-1]['passed'],round(reply['measured_processing_s'],3),flush=True)
    torch.set_num_threads(2);evaluator=RepresentativeEvaluator()
    old=json.loads((gallery/'demo_audio_50s_20261209/results.json').read_text(encoding='utf8'))
    backgrounds=[]
    for identity,entry in old['evaluations'].items():
        if not identity.endswith('_background'):continue
        pcm,sr=sf.read(gallery/'demo_audio_50s_20261209'/entry['audio_url'],dtype='int16');assert sr==16000
        result=evaluator.evaluate(pcm,identity);backgrounds.append(dict(id=identity,representatives=[r['label'] for r in result['window_representatives']],
                                                                       passed=[d['label'] for d in result['decisions'] if d['passed']]))
    # Uploaded file is independently decoded and processed on the new branch.
    payload=(gallery/'demo_audio_50s_20261209/mixtures/metal_samsung_original_50s.wav').read_bytes()
    with urlopen(Request(args.base_url+'/api/analyze',data=payload,headers={'Content-Type':'application/octet-stream'}),timeout=35) as f:uploaded=json.load(f)
    assert uploaded['source_sha256']==hashlib.sha256(payload).hexdigest() and uploaded['decision_mode']=='representative'
    evaluator.verify_unchanged()
    report=dict(measurements=measurements,background_controls=backgrounds,
                background_controls_with_event=sum(bool(b['passed']) for b in backgrounds),upload_verified=True,
                min_processing_s=min(x['processing_s'] for x in measurements),max_processing_s=max(x['processing_s'] for x in measurements),
                note='Runtime/structural validation and known-reference development comparison, not independent generalization accuracy.')
    (out/'live_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('BACKGROUND_CONTROLS',json.dumps(backgrounds),flush=True)
    print('REPRESENTATIVE_VERIFIED one label per window, at most one majority,',len(measurements),'live/offline matches and actual upload.')


if __name__=='__main__':main()
