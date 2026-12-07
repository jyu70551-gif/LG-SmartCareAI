"""Estimated operating context conditions event classification inside one CRNN.

This is not a stage-based event filter: the original event logits remain a
residual path, and all four stage probabilities condition a learned correction.
"""
from pathlib import Path
import copy,json,hashlib
import torch
from torch import nn
from detector import Detector
from stage_model import STAGES


class ContextEventHead(nn.Module):
    def __init__(self, base_out, use_context=True, context_dropout=.1, intensity_dim=0):
        super().__init__()
        self.base_out=copy.deepcopy(base_out)
        for p in self.base_out.parameters():p.requires_grad_(False)
        self.use_context=use_context
        self.context_dropout=context_dropout
        if intensity_dim not in (0,3):raise ValueError('Supported intensity dimensions: 0 or 3')
        self.intensity_dim=intensity_dim
        self.stage_head=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,64),nn.ReLU(),
                                      nn.Dropout(.1),nn.Linear(64,4))
        self.stage_embedding=nn.Embedding(4,8)
        nn.init.normal_(self.stage_embedding.weight,std=.05)
        self.event_adapter=nn.Sequential(nn.Linear(200+intensity_dim,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,9))
        nn.init.zeros_(self.event_adapter[-1].weight)
        nn.init.zeros_(self.event_adapter[-1].bias)

    @staticmethod
    def pool(frames):
        return torch.cat([frames.mean(1),frames.amax(1)],dim=1)

    def forward(self, frames, stage_probs_override=None, intensity=None):
        stage_logits=self.stage_head(self.pool(frames))
        probabilities=torch.softmax(stage_logits,dim=-1)
        used=probabilities if stage_probs_override is None else stage_probs_override
        if used.shape != (len(frames),4) or not torch.isfinite(used).all() or (used<0).any():
            raise ValueError('Expected a finite non-negative four-stage distribution')
        if not torch.allclose(used.sum(-1),torch.ones(len(frames),device=used.device),atol=1e-4):
            raise ValueError('Stage probabilities must sum to one')
        if self.training and self.context_dropout:
            missing=torch.rand(len(frames),1,device=frames.device)<self.context_dropout
            used=torch.where(missing,torch.full_like(used,.25),used)
        context=used@self.stage_embedding.weight
        if not self.use_context:context=torch.zeros_like(context)
        context=context[:,None,:].expand(-1,frames.shape[1],-1)
        features=[frames,context]
        if self.intensity_dim:
            if intensity is None or intensity.shape!=(*frames.shape[:2],self.intensity_dim) or not torch.isfinite(intensity).all():
                raise ValueError('Expected finite intensity features aligned to CRNN frames')
            features.append(intensity)
        elif intensity is not None:raise ValueError('Checkpoint does not use intensity features')
        correction=self.event_adapter(torch.cat(features,dim=-1))
        return dict(event_logits=self.base_out(frames)+correction,
                    stage_logits=stage_logits,stage_probabilities=probabilities)


class ContextualDetector(Detector):
    """Optional compatible detector; production server does not enable it itself."""
    def __init__(self, encoder_assets, context_assets):
        super().__init__(Path(encoder_assets))
        folder=Path(context_assets)
        self.context_config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        if self.context_config['mode']!='predicted' or self.context_config['stages']!=STAGES:
            raise ValueError('Only the predicted-context checkpoint is valid for inference')
        for name,expected in self.context_config['encoder_hashes'].items():
            with (self.assets/name).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=expected:raise ValueError(f'Context head requires matching encoder {name}')
        self.intensity_mode=self.context_config.get('intensity_mode','none')
        intensity_dim=self.context_config.get('intensity_dim',0)
        if intensity_dim:
            from intensity_features import INTENSITY_VERSION
            if intensity_dim!=3 or self.intensity_mode not in ('none','relative','full') or self.context_config.get('intensity_version')!=INTENSITY_VERSION:
                raise ValueError('Unsupported intensity feature configuration')
        elif self.intensity_mode!='none':raise ValueError('Intensity mode requires an intensity head')
        self.context=ContextEventHead(self.net.out,intensity_dim=intensity_dim)
        self.context.load_state_dict(torch.load(folder/'context_head.pt',map_location='cpu',weights_only=True))
        if not torch.equal(self.context.base_out.weight,self.net.out.weight) or not torch.equal(self.context.base_out.bias,self.net.out.bias):
            raise ValueError('Context checkpoint changed the frozen original event output')
        self.context.eval()
        for p in self.net.parameters():p.requires_grad_(False)
        for p in self.context.parameters():p.requires_grad_(False)

    def detect_with_context(self,pcm):
        with torch.inference_mode():
            x=self.input_features(pcm)
            frames=self.net.encode_frames(x)
            strength=None
            if self.context.intensity_dim:
                from intensity_features import intensity_features
                strength=intensity_features(x,self.mu,self.sd)
                if self.intensity_mode=='none':strength=torch.zeros_like(strength)
                elif self.intensity_mode=='relative':strength[:,:,0]=0
            result=self.context(frames,intensity=strength)
            probs=torch.sigmoid(result['event_logits'])[0].numpy()
            stages=result['stage_probabilities'][0].numpy()
        return dict(events=self.events_from_probabilities(probs),
                    stage_probabilities={name:float(stages[k]) for k,name in enumerate(STAGES)},
                    stage_probabilities_calibrated=False,experimental=True)

    def detect(self,pcm):
        return self.detect_with_context(pcm)['events']
