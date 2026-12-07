"""Causal stage context: current 10 seconds plus at most five past windows.

The GRU only changes phase probabilities. CRNN event weights remain frozen.
History is explicit and belongs to one uninterrupted recording/device session.
"""
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from stage_model import normalize
from separated_stage_event import SeparatedStageDetector,phase_features
from spectral_context_event import inlet_spectral_features

WINDOWS=6


def stage_vectors(cnn,x):
    h=cnn.features(normalize(x))
    stats=torch.cat([h.mean(-1),h.std(-1,correction=0)],dim=1)
    return torch.cat([stats.flatten(1),cnn.head(stats)],-1)


class CausalStageGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(516),nn.Linear(516,64),nn.ReLU())
        self.gru=nn.GRU(64,64,batch_first=True)
        self.out=nn.Linear(64,4)

    def forward(self,x,lengths):
        # Valid history is oldest-to-newest, right padding is never observed.
        packed=pack_padded_sequence(self.project(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.gru(packed)
        return self.out(hidden[-1])


def causal_windows(vectors,history=None):
    if vectors.ndim!=2 or vectors.shape[1]!=516 or len(vectors)==0:raise ValueError('Expected nonempty chronological stage vectors')
    if history is None:history=vectors[:0]
    if history.ndim!=2 or history.shape[1]!=516 or len(history)>WINDOWS-1 or not torch.isfinite(history).all():raise ValueError('Invalid session history')
    all_vectors=torch.cat([history,vectors]);n=len(history);rows=[];lengths=[]
    for i in range(len(vectors)):
        valid=all_vectors[max(0,n+i-WINDOWS+1):n+i+1];lengths.append(len(valid))
        rows.append(nn.functional.pad(valid,(0,0,0,WINDOWS-len(valid))))
    return torch.stack(rows),torch.tensor(lengths),all_vectors[-(WINDOWS-1):].detach()


class TemporalStageDetector(SeparatedStageDetector):
    def __init__(self,encoder_assets,head_assets):
        super().__init__(encoder_assets,head_assets)
        folder=Path(head_assets)
        config=self.context_config['temporal_stage']
        with (folder/'temporal_stage.pt').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if config['windows']!=WINDOWS or digest!=config['sha256']:raise ValueError('Incompatible temporal stage checkpoint')
        self.temporal_stage=CausalStageGRU()
        self.temporal_stage.load_state_dict(torch.load(folder/'temporal_stage.pt',map_location='cpu',weights_only=True))
        self.temporal_stage.eval()
        for p in self.temporal_stage.parameters():p.requires_grad_(False)

    def phase_sequence(self,x,history=None):
        vectors=stage_vectors(self.phase_net,phase_features(x,self.mu,self.sd))
        windows,lengths,history=causal_windows(vectors,history)
        return self.temporal_stage(windows,lengths).softmax(-1),history

    def forward_sequence(self,x,history=None):
        """Chronological consecutive windows only; reset history at gaps/session changes."""
        phase,history=self.phase_sequence(x,history)
        output=self.context(self.net.encode_frames(x),inlet_spectral_features(x,self.mu,self.sd),phase)
        return output,history

    def forward_normalized(self,x):
        # Existing single-window API has no history; do not mix unrelated batch items.
        vectors=stage_vectors(self.phase_net,phase_features(x,self.mu,self.sd))
        phase=self.temporal_stage(vectors[:,None,:],torch.ones(len(x),dtype=torch.long)).softmax(-1)
        return self.context(self.net.encode_frames(x),inlet_spectral_features(x,self.mu,self.sd),phase)

    def detect_with_history(self,pcm,history=None):
        """Return (result, new_history); callers own and reset per-session history."""
        from stage_model import STAGES
        with torch.inference_mode():output,history=self.forward_sequence(self.input_features(pcm),history)
        p=output['stage_probabilities'][0];score,index=p.max(0)
        result=dict(events=self.events_from_probabilities(output['event_logits'][0].sigmoid().numpy()),
            raw_events=self.events_from_probabilities(output['raw_event_logits'][0].sigmoid().numpy()),
            stage_estimate=STAGES[int(index)] if float(score)>=self.context.stage_threshold else 'unknown',
            stage_probabilities=dict(zip(STAGES,p.tolist())),stage_probabilities_calibrated=False,experimental=True)
        return result,history

    def detect_with_context(self,pcm):
        raise RuntimeError('Temporal stage inference requires detect_with_history(pcm, history); keep history per uninterrupted session')
