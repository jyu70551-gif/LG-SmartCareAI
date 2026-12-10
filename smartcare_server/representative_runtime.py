"""Frozen encoder + joint 10s representatives; five-window majority inference."""
import json,time
from pathlib import Path
import numpy as np
import torch
import joblib
from detector import Detector
from audio_model_utils import sha
from representative_event import RepresentativeHead,LABELS,choose_representatives,majority_decisions
from representative_features import extract
from acoustic_lr_stage import acoustic_vectors,predict_sequence


class RepresentativeEvaluator:
    def __init__(self,model_dir=None):
        selection=json.loads((Path(__file__).parent/'selected_model.json').read_text(encoding='utf8'))
        folder=Path(model_dir) if model_dir is not None else Path(__file__).parent/selection['bundle']
        if model_dir is None and sha(folder/'bundle.json')!=selection['bundle_sha256']:raise ValueError('Selected model manifest mismatch')
        bundle=json.loads((folder/'bundle.json').read_text(encoding='utf8'))
        for name,digest in bundle['files'].items():
            path=(folder/name).resolve()
            if not path.is_relative_to(folder.resolve()) or sha(path)!=digest:raise ValueError('Model bundle integrity check failed: '+name)
        self.config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        assets=folder/'encoder'
        self.paths={name:assets/name for name in self.config['encoder_assets']}
        self.paths.update(head=folder/'model.pt',normalization=folder/'normalization.npz',config=folder/'config.json',
                          stage=folder/'stage.joblib',bundle=folder/'bundle.json')
        self.hashes={k:sha(v) for k,v in self.paths.items()}
        for k,v in self.config['encoder_assets'].items():assert self.hashes[k]==v
        assert self.hashes['head']==self.config['weights_sha256'] and self.hashes['normalization']==self.config['normalization_sha256']
        self.det=Detector(assets);self.head=RepresentativeHead()
        self.head.load_state_dict(torch.load(self.paths['head'],weights_only=True));self.head.eval()
        for p in self.head.parameters():p.requires_grad_(False)
        with np.load(self.paths['normalization']) as z:self.mean=torch.tensor(z['mean']);self.sd=torch.tensor(z['sd'])
        self.stage=joblib.load(self.paths['stage'])

    def verify_unchanged(self):assert self.hashes=={k:sha(v) for k,v in self.paths.items()}

    def evaluate(self,pcm,identity='file'):
        if pcm.dtype!=np.int16 or pcm.shape!=(800000,):raise ValueError('Expected 50s mono 16kHz PCM16')
        started=time.perf_counter();waves=pcm.reshape(5,160000).astype(np.float32)/32768
        with torch.inference_mode():
            h,e=extract(self.det,waves);prob=self.head(h,(e-self.mean)/self.sd).softmax(-1).numpy()
            stage,_=predict_sequence(self.stage,acoustic_vectors(self.det,torch.tensor(waves)))
        rule=self.config['decision'];representatives=choose_representatives(prob,rule['min_probability'],rule['min_margin'])
        decisions=majority_decisions(representatives)
        events=[dict(label=r['label'],onset=r['start_s'],offset=r['end_s'],score=r['score'],normal=r['label']=='normal',
                     event_id=identity+':'+str(i),annotation='10s representative interval, not a frame-accurate event boundary')
                for i,r in enumerate(representatives) if r['label']!='hold']
        stages=[dict(start_s=i*10,end_s=(i+1)*10,label=['inlet','wash','soak','spin'][int(p.argmax())],
                     probabilities=p.tolist()) for i,p in enumerate(stage)]
        return dict(decisions=decisions,window_representatives=representatives,events=events,stages=stages,
                    model='representative_joint_v1',rule='one representative per 10s; same kind >=3 of 5',
                    measured_inference_s=time.perf_counter()-started,weights_sha256=self.hashes['head'],
                    context_usage='External stage estimates are displayed, not a hard veto in this branch.')
