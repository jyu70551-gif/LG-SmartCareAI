"""Evaluate the completed single-seed GRU pilot as an exploratory comparator.

This is separate from the predeclared three-seed temporal-convolution comparison.
The completed pilot's selection was made using validation before any test score.
"""
import json
import torch
import train_context_event as prior
from detector import Detector
from panns_event import PannsGruEventHead
from prepare_panns_transfer import OUT,digest
from train_panns_transfer import features,predict


def main():
    torch.set_num_threads(2)
    folder=OUT/'no_context/20261207'
    config=json.loads((folder/'config.json').read_text(encoding='utf8'))
    assert not config['use_context'] and 'head_version' not in config
    archive=OUT/'gru_head_pilot'
    plan=dict(checkpoint_sha256=digest(folder/'event_head.pt'),config_sha256=digest(folder/'config.json'),
        seed=20261207,use_context=False,selected_epoch=config['selected_epoch'],
        validation_selection=config['validation_selection'],exploratory=True,runs=1,
        note='Completed GRU pilot, selected by validation; not a three-seed result or the primary convolutional-head comparison.')
    (archive/'frozen_evaluation_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    det=Detector(prior.DATA/'assets');datasets,manifest=prior.data(det)
    features(None,datasets)
    model=PannsGruEventHead(False)
    model.load_state_dict(torch.load(folder/'event_head.pt',map_location='cpu',weights_only=True));model.eval()
    result=dict(metrics={split:prior.metrics(predict(model,d),d,det.config) for split,d in datasets.items()},
        plan=plan,limitations=manifest['limitations']+['Only one completed seed, no stage context; exploratory comparison'])
    (archive/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('GRU_PILOT_COMPLETE',result['metrics']['test']['all']['synthetic_macro_frame_f1'],flush=True)


if __name__=='__main__':main()
