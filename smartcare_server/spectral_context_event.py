"""CRNN soft-stage context plus learned, inlet-only spectral evidence.

Frequency descriptors are mel-power proxies, not calibrated water pressure.
No event is accepted/rejected by a frequency or stage threshold.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
import torch
from torch import nn
from detector import Detector,CLASSES
from context_event import ContextEventHead
from stage_model import STAGES

SPECTRAL_VERSION='mel-inlet-shape-v1'
FEATURE_NAMES=['power_fraction_above_2khz','power_fraction_above_4khz',
    'mel_power_centroid_over_8khz','high_band_flatness','high_low_db_relative_to_clip_median_over_20']


def inlet_spectral_features(x,mu,sd):
    if x.ndim!=3 or x.shape[1:]!=(64,500) or not torch.isfinite(x).all():
        raise ValueError('Expected finite normalized log-mel [batch,64,500]')
    mu=torch.as_tensor(mu,dtype=x.dtype,device=x.device).reshape(1,64,1)
    sd=torch.as_tensor(sd,dtype=x.dtype,device=x.device).reshape(1,64,1)
    if not torch.isfinite(mu).all() or not torch.isfinite(sd).all() or (sd<=0).any():raise ValueError('Invalid normalization statistics')
    low=2595*math.log10(1+20/700);high=2595*math.log10(1+8000/700)
    hz=700*(torch.pow(10,torch.linspace(low,high,66,device=x.device,dtype=x.dtype)[1:-1]/2595)-1)
    power=((x*sd+mu).clamp(-80,60).exp()-1e-8).clamp_min(0)
    power=.5*(power[:,:,0::2]+power[:,:,1::2])
    total=power.sum(1);hi=power[:,hz>=2000].sum(1);highest=power[:,hz>=4000].sum(1)
    floor=1e-12;centroid=(power*hz[None,:,None]).sum(1)/(total+floor)/8000
    band=power[:,hz>=2000];flat=(band+floor).log().mean(1).exp()/(band.mean(1)+floor)
    # Sum the low band directly: total-hi can become slightly negative through
    # cancellation for a nearly pure high-band tone in float32.
    lo=power[:,hz<2000].sum(1)
    ratio=10/math.log(10)*((hi+floor).log()-(lo+floor).log())
    contrast=(ratio-ratio.median(1,keepdim=True).values)/20
    result=torch.stack([hi/(total+floor),highest/(total+floor),centroid,flat,contrast],dim=-1)
    # Numerical validity floor only: does not gate or remove an event prediction.
    return torch.where((total>1e-6)[:,:,None],result,torch.zeros_like(result))


class SpectralContextHead(ContextEventHead):
    def __init__(self,base_out,use_spectral=True):
        super().__init__(base_out)
        self.use_spectral=use_spectral
        self.register_buffer('spectral_mean',torch.zeros(5))
        self.register_buffer('spectral_scale',torch.ones(5))
        self.inlet_adapter=nn.Sequential(nn.Linear(9,16),nn.ReLU(),nn.Dropout(.1),nn.Linear(16,1))
        nn.init.zeros_(self.inlet_adapter[-1].weight);nn.init.zeros_(self.inlet_adapter[-1].bias)

    def forward(self,frames,spectral):
        if spectral.shape!=(*frames.shape[:2],5) or not torch.isfinite(spectral).all():raise ValueError('Expected aligned finite inlet spectral features')
        result=super().forward(frames)
        spectral=(spectral-self.spectral_mean)/self.spectral_scale
        if not self.use_spectral:spectral=torch.zeros_like(spectral)
        phase=result['stage_probabilities'][:,None,:].expand(-1,frames.shape[1],-1)
        correction=self.inlet_adapter(torch.cat([spectral,phase],dim=-1))
        # Only inlet_hiss receives this additional residual; no hard masks.
        result['event_logits']=torch.cat([result['event_logits'][:,:,:1]+correction,result['event_logits'][:,:,1:]],dim=-1)
        return result


class TargetedContextHead(SpectralContextHead):
    """Freeze the prior context classifier; learn residuals only for 0,3,4."""
    def __init__(self,base_out):
        super().__init__(base_out,True)
        for p in self.parameters():p.requires_grad_(False)
        for p in self.inlet_adapter.parameters():p.requires_grad_(True)
        self.reference_adapter=nn.Sequential(nn.Linear(201,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,2))
        nn.init.zeros_(self.reference_adapter[-1].weight);nn.init.zeros_(self.reference_adapter[-1].bias)

    def forward(self,frames,spectral):
        r=super().forward(frames,spectral)
        phase=r['stage_probabilities'][:,None,:].expand(-1,frames.shape[1],-1)
        correction=self.reference_adapter(torch.cat([frames,phase,(spectral-self.spectral_mean)/self.spectral_scale],dim=-1))
        logits=r['event_logits']
        r['event_logits']=torch.cat([logits[:,:,:3],logits[:,:,3:5]+correction,logits[:,:,5:]],dim=-1)
        return r


class StageWeightedContextHead(TargetedContextHead):
    def __init__(self,base_out,context_gain=3.):
        super().__init__(base_out);self.context_gain=context_gain
        self.stage_correction=nn.Sequential(nn.Linear(384,32),nn.ReLU(),nn.Linear(32,4))
        nn.init.zeros_(self.stage_correction[-1].weight);nn.init.zeros_(self.stage_correction[-1].bias)

    def phase_logits_for(self,frames,mask=None):
        if mask is None:pooled=self.pool(frames)
        else:
            mask=mask.to(frames.device);denom=mask.sum(1,keepdim=True).clamp_min(1)
            pooled=torch.cat([(frames*mask[:,:,None]).sum(1)/denom,frames.masked_fill(~mask[:,:,None],-1e6).amax(1)],-1)
        return self.stage_head(pooled)+self.stage_correction(pooled)

    def forward(self,frames,spectral):
        r=ContextEventHead.forward(self,frames)
        logits=self.phase_logits_for(frames);prob=logits.softmax(-1)
        phase=prob[:,None,:].expand(-1,frames.shape[1],-1)*self.context_gain
        f=(spectral-self.spectral_mean)/self.spectral_scale
        inlet=self.inlet_adapter(torch.cat([f,phase],-1))
        ref=self.reference_adapter(torch.cat([frames,phase,f],-1))
        base=r['event_logits']
        r['event_logits']=torch.cat([base[:,:,:1]+inlet,base[:,:,1:3],base[:,:,3:5]+ref,base[:,:,5:]],-1)
        r['stage_logits']=logits;r['stage_probabilities']=prob
        return r


class SpectralContextDetector(Detector):
    def __init__(self,encoder_assets,head_assets):
        super().__init__(Path(encoder_assets));folder=Path(head_assets)
        self.context_config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        c=self.context_config
        if c['spectral_version']!=SPECTRAL_VERSION or c['stages']!=STAGES or c['classes']!=CLASSES:
            raise ValueError('Incompatible spectral/context model definition')
        for name,expected in c['encoder_hashes'].items():
            with (self.assets/name).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=expected:raise ValueError('Encoder asset checksum mismatch: '+name)
        self.context=StageWeightedContextHead(self.net.out,c.get('context_gain',3.)) if c.get('stage_weighted',False) else TargetedContextHead(self.net.out) if c.get('targeted_reference_adapter',False) else SpectralContextHead(self.net.out,c['use_spectral'])
        self.context.use_spectral=c['use_spectral']
        self.context.load_state_dict(torch.load(folder/'context_head.pt',map_location='cpu',weights_only=True))
        if not torch.equal(self.context.base_out.weight,self.net.out.weight) or not torch.equal(self.context.base_out.bias,self.net.out.bias):raise ValueError('Original event output weights mismatch')
        if not torch.isfinite(self.context.spectral_scale).all() or (self.context.spectral_scale<=0).any():raise ValueError('Invalid feature scales')
        self.context.eval()
        for p in [*self.net.parameters(),*self.context.parameters()]:p.requires_grad_(False)

    def forward_normalized(self,x):
        return self.context(self.net.encode_frames(x),inlet_spectral_features(x,self.mu,self.sd))

    def detect_with_context(self,pcm):
        with torch.inference_mode():r=self.forward_normalized(self.input_features(pcm))
        return dict(events=self.events_from_probabilities(r['event_logits'][0].sigmoid().numpy()),
            stage_probabilities=dict(zip(STAGES,r['stage_probabilities'][0].tolist())),
            stage_probabilities_calibrated=False,experimental=True)

    def detect(self,pcm):return self.detect_with_context(pcm)['events']
