"""Independent phase CNN + reference sharp-water/metal/squeak classifier.

Explicit user policy: accepted inlet windows cannot emit coin_hits/snag_squeal.
Generic water presence is retained separately; inlet_hiss now denotes similarity
to the user's sharp-water reference, not measured pressure or human pain level.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from torch import nn
from context_event import ContextEventHead
from spectral_context_event import TargetedContextHead,inlet_spectral_features
from stage_model import StageCNN,normalize,STAGES
from detector import Detector,CLASSES

VERSION='independent-stage-sharp-water-v1'


def phase_features(x,mu,sd):
    mu=torch.as_tensor(mu,dtype=x.dtype,device=x.device).reshape(1,64,1)
    sd=torch.as_tensor(sd,dtype=x.dtype,device=x.device).reshape(1,64,1)
    power=((x*sd+mu).exp()-1e-8).clamp_min(0)
    z=torch.log(power+1e-6).reshape(len(x),64,250,2).mean(-1)
    return z.to(torch.float16).float().unsqueeze(1)


class SeparatedEventHead(TargetedContextHead):
    def __init__(self,base_out,stage_threshold=.5):
        super().__init__(base_out);self.context_dropout=0;self.stage_threshold=stage_threshold
        for p in self.parameters():p.requires_grad_(False)
        for p in self.reference_adapter.parameters():p.requires_grad_(True)
        self.sharp_water_head=nn.Sequential(nn.Linear(201,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,1))
        nn.init.zeros_(self.sharp_water_head[-1].weight);nn.init.constant_(self.sharp_water_head[-1].bias,-4.)

    def forward(self,frames,spectral,phase_probabilities):
        if phase_probabilities.shape!=(len(frames),4) or not torch.isfinite(phase_probabilities).all():raise ValueError('Invalid independent stage probabilities')
        base=ContextEventHead.forward(self,frames)
        phase=phase_probabilities[:,None,:].expand(-1,frames.shape[1],-1)
        f=(spectral-self.spectral_mean)/self.spectral_scale
        combined=torch.cat([frames,phase,f],-1)
        ref=self.reference_adapter(combined)
        water=self.sharp_water_head(combined)
        prior=base['event_logits']
        raw=torch.cat([water,prior[:,:,1:3],prior[:,:,3:5]+ref,prior[:,:,5:]],-1)
        score,index=phase_probabilities.max(-1)
        inlet=(score>=self.stage_threshold)&(index==0)
        # Deliberate user-requested eligibility rule, not a learned claim that
        # physical metal sounds can never occur during filling.
        conditioned=raw.clone()
        conditioned[:,:,3:5]=torch.where(inlet[:,None,None],torch.full_like(raw[:,:,3:5],-30),raw[:,:,3:5])
        conditioned[:,:,:1]=torch.where(inlet[:,None,None],raw[:,:,:1],torch.full_like(raw[:,:,:1],-30))
        return dict(event_logits=conditioned,raw_event_logits=raw,generic_water_logits=prior[:,:,:1],
            stage_probabilities=phase_probabilities,inlet_eligibility=inlet)


class SeparatedStageDetector(Detector):
    def __init__(self,encoder_assets,head_assets):
        super().__init__(Path(encoder_assets));folder=Path(head_assets)
        self.context_config=json.loads((folder/'config.json').read_text(encoding='utf8'));c=self.context_config
        if c['architecture']!=VERSION or c['classes']!=CLASSES or c['stages']!=STAGES:raise ValueError('Incompatible separated stage/event model')
        for name,digest in c['encoder_hashes'].items():
            with (self.assets/name).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=digest:raise ValueError('Encoder checksum mismatch')
        with (folder/'phase.pt').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=c['phase_sha256']:raise ValueError('Stage checkpoint checksum mismatch')
        self.phase_net=StageCNN('improved')
        self.phase_net.load_state_dict(torch.load(folder/'phase.pt',map_location='cpu',weights_only=True)['net'])
        self.phase_net.eval();self.phase_temperature=c['phase_temperature']
        self.context=SeparatedEventHead(self.net.out,c['stage_threshold'])
        self.context.load_state_dict(torch.load(folder/'context_head.pt',map_location='cpu',weights_only=True));self.context.eval()
        for p in [*self.net.parameters(),*self.context.parameters(),*self.phase_net.parameters()]:p.requires_grad_(False)

    def forward_normalized(self,x):
        p=(self.phase_net(phase_features(x,self.mu,self.sd))/self.phase_temperature).softmax(-1)
        return self.context(self.net.encode_frames(x),inlet_spectral_features(x,self.mu,self.sd),p)

    def detect_with_context(self,pcm):
        with torch.inference_mode():r=self.forward_normalized(self.input_features(pcm))
        probabilities=r['event_logits'][0].sigmoid().numpy();raw=r['raw_event_logits'][0].sigmoid().numpy()
        p=r['stage_probabilities'][0];score,index=p.max(0)
        return dict(events=self.events_from_probabilities(probabilities),raw_events=self.events_from_probabilities(raw),
            stage_estimate=STAGES[int(index)] if float(score)>=self.context.stage_threshold else 'unknown',
            stage_probabilities=dict(zip(STAGES,p.tolist())),stage_probabilities_calibrated=False,
            inlet_output_meaning='Similarity to user sharp-water reference; not physical fault, pressure or pain measurement',experimental=True)

    def detect(self,pcm):return self.detect_with_context(pcm)['events']
