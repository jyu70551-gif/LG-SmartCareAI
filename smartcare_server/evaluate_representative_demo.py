"""Paired representative classifier vs independent event votes on identical demo PCM."""
import argparse,json
from pathlib import Path
import soundfile as sf
import torch
from representative_runtime import RepresentativeEvaluator
from audio_model_utils import sha


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);args=ap.parse_args();root=Path(args.data_root);torch.set_num_threads(2)
    gallery=root/'outputs/normal_cycle_waveforms_20261208';oldfolder=gallery/'demo_audio_50s_20261209'
    old=json.loads((oldfolder/'results.json').read_text(encoding='utf8'));out=gallery/'representative_joint_demo_20261209';out.mkdir(exist_ok=True)
    evaluator=RepresentativeEvaluator();rows=[]
    for row in old['rows']:
        path=oldfolder/row['demo_url'];pcm,sr=sf.read(path,dtype='int16');assert sr==16000
        result=evaluator.evaluate(pcm,row['id']);passed=[x['label'] for x in result['decisions'] if x['passed']]
        assert len(passed)<=1
        rows.append(dict(id=row['id'],title=row['title'],expected_kind=row['expected_label'],variant=row['variant'],
                         audio_url='../'+oldfolder.name+'/'+row['demo_url'],input_sha256=sha(path),result=result,
                         old_passed=[row['expected_label']]*(row['vote_target']['passed'])+row['other_vote_labels'],
                         expected_passed=row['expected_label'] in passed))
        print('REP_DEMO',row['id'],[r['label'] for r in result['window_representatives']],passed,flush=True)
    evaluator.verify_unchanged()
    data=dict(rows=rows,expected_passed=sum(r['expected_passed'] for r in rows),inputs=8,
              multiple_final_kinds=sum(sum(d['passed'] for d in r['result']['decisions'])>1 for r in rows),
              model_hashes=evaluator.hashes,thresholds=evaluator.config['decision'],
              note='Same files include shared training references; not unseen-source accuracy.')
    (out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    print('REP_DEMO_COMPLETE',data['expected_passed'],'/8')


if __name__=='__main__':main()
