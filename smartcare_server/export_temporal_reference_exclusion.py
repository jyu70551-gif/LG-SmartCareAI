"""Attach the unchanged stage GRU to the freshly refitted, LG-excluded event head."""
import os,json,shutil,hashlib
from pathlib import Path
from reference_policy import EXCLUDED_REFERENCES


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    root=Path(os.environ['SMARTCARE_DATA_ROOT'])/'outputs/larco_eval'
    event=root/'independent_stage_no_lg_squeak_v1';stage=root/'temporal_stage_gru_v1'
    out=root/'temporal_stage_no_lg_squeak_v1';folder=out/'spectral';folder.mkdir(parents=True,exist_ok=True)
    c=json.loads((event/'spectral/config.json').read_text(encoding='utf8'))
    old=json.loads((stage/'spectral/config.json').read_text(encoding='utf8'))
    dataset=json.loads((event/'dataset.json').read_text(encoding='utf8'))
    assert c['excluded_references']==EXCLUDED_REFERENCES and c['reference_adapter_initialized_fresh']
    assert not any(r['name'] in EXCLUDED_REFERENCES or r['sha256'] in EXCLUDED_REFERENCES.values() for r in dataset['references'])
    assert not any(r['source'] in EXCLUDED_REFERENCES for rows in dataset['weak_bags'].values() for r in rows)
    assert c['phase_sha256']==old['phase_sha256'],'Cannot reuse GRU with a changed phase encoder'
    assert sha(stage/'temporal_stage.pt')==old['temporal_stage']['sha256']
    shutil.copytree(event/'spectral/encoder_assets',folder/'encoder_assets',dirs_exist_ok=True)
    for name in ['context_head.pt','phase.pt']:shutil.copy2(event/'spectral'/name,folder/name)
    shutil.copy2(stage/'temporal_stage.pt',folder/'temporal_stage.pt')
    c.update(temporal_stage=old['temporal_stage'],event_weights_changed=True,new_event_negative_labels=False,
        exclusion_verified=True,stage_weights_retrained=False,stage_source_run=stage.name,event_source_run=event.name)
    (folder/'config.json').write_text(json.dumps(c,indent=2),encoding='utf8')
    r=json.loads((stage/'results.json').read_text(encoding='utf8'))
    r.update(event_training_performed=True,event_head_unchanged=False,event_head_sha256=sha(folder/'context_head.pt'),
        event_reference_exclusion=EXCLUDED_REFERENCES,exclusion_verified=True,stage_weights_retrained=False,
        stage_source_run=stage.name,event_source_run=event.name,
        event_adaptation=json.loads((event/'results.json').read_text(encoding='utf8')),
        note='Stage metrics/case probabilities are reused because the stage GRU/encoder are byte-identical; event predictions require a fresh audit')
    (out/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'dataset.json').write_text(json.dumps(dataset,ensure_ascii=False,indent=2),encoding='utf8')
    print('EXCLUSION_BUNDLE_READY',out,flush=True)


if __name__=='__main__':main()
