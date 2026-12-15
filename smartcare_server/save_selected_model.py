"""Persist the user-selected model as a portable, hash-verified repository bundle."""
import argparse,json,shutil
from pathlib import Path
from audio_model_utils import sha


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);args=ap.parse_args();root=Path(args.data_root)
    code=Path(__file__).parent;source=root/'outputs/larco_eval/representative_joint_v1';out=code/'assets/representative_joint_v1'
    (out/'encoder').mkdir(parents=True,exist_ok=True)
    config=json.loads((source/'config.json').read_text(encoding='utf8'))
    for name in ['model.pt','normalization.npz']:shutil.copy2(source/name,out/name)
    assert sha(out/'model.pt')==config['weights_sha256'] and sha(out/'normalization.npz')==config['normalization_sha256']
    for name,digest in config['encoder_assets'].items():
        src=root/'outputs/larco_eval/high_label_stage_review_v1/spectral/encoder_assets'/name
        assert sha(src)==digest;shutil.copy2(src,out/'encoder'/name)
    shutil.copy2(root/'outputs/larco_eval/high_label_logistic_comparison_v1/acoustic_lr.joblib',out/'stage.joblib')
    for ref in config['references']:
        ref['source_filename']=Path(ref.pop('path')).name
    config['selection_status']='User selected on 2026-12-09; unresolved class errors remain documented.'
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    results=json.loads((source/'results.json').read_text(encoding='utf8'))
    evaluation=dict(evaluation=results['evaluation'],selected_epoch=config['selected_epoch'],
                    known_demo_target_only=8,known_demo_inputs=8,hard_review_correct=3,hard_review_hold=3,hard_review_wrong=1,
                    remaining_error='Review6: LG rattle reference is selected as metal',
                    interpretation='Known-reference development data; not independent washer/fault generalization accuracy.')
    (out/'evaluation.json').write_text(json.dumps(evaluation,ensure_ascii=False,indent=2),encoding='utf8')
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='bundle.json'}
    (out/'bundle.json').write_text(json.dumps(dict(model='representative_joint_v1',format_version=1,files=files),indent=2),encoding='utf8')
    selected=dict(model='representative_joint_v1',bundle='assets/representative_joint_v1',
                  bundle_sha256=sha(out/'bundle.json'),selection_date='2026-12-09',
                  policy='One representative per 10 seconds; same event in >=3 of 5 windows',
                  entrypoint='serve_prerecorded_demo.py',legacy_realtime_server_updated=False)
    (code/'selected_model.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    print('SAVED_SELECTED_MODEL',sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'bytes; unchanged weights, encoder and normalization')


if __name__=='__main__':main()
