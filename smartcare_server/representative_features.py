"""Exact selected-model features, independent of retired experimental heads."""
import math
import numpy as np
import torch


def relative_rms_features(wave):
    if wave.ndim!=2 or wave.shape[1]!=160000 or not torch.isfinite(wave).all():raise ValueError('Expected finite 10s waves')
    frames=wave.reshape(len(wave),250,640)
    rms=frames.square().mean(-1).sqrt().clamp_min(1e-8);level=20/math.log(10)*rms.log()
    local=torch.nn.functional.pad(level[:,None,:],(12,12),mode='replicate').unfold(-1,25,1).median(-1).values[:,0]
    rise=torch.cat([torch.zeros_like(level[:,:1]),(level[:,1:]-level[:,:-1]).clamp_min(0)],1)
    peak=frames.abs().amax(-1).clamp_min(1e-8);crest=20/math.log(10)*(peak/rms).clamp_min(1).log()
    background=torch.quantile(level,.2,dim=1,keepdim=True)
    relative=torch.stack([(level-local)/20,rise/20,crest/20,(level-background)/20],-1)
    nearby=torch.nn.functional.max_pool1d(relative[:,:,:2].transpose(1,2),7,1,3).transpose(1,2)
    return torch.cat([relative,nearby],-1)


def extract(det,waves):
    hs=[];es=[]
    with torch.inference_mode():
        for a in range(0,len(waves),24):
            w=torch.tensor(np.asarray(waves[a:a+24]),dtype=torch.float32)
            mel=torch.log(det.mel(w)[:,:,:500]+1e-8)
            x=(mel-torch.from_numpy(det.mu)[None])/torch.from_numpy(det.sd)[None]
            hs.append(det.net.encode_frames(x).clone())
            shape=mel-mel.mean(1,keepdim=True);rms=relative_rms_features(w)
            es.append(torch.cat([shape.mean(-1),shape.std(-1,correction=0),rms.mean(1),rms.amax(1)],-1).clone())
    return torch.cat(hs).clone(),torch.cat(es).clone()
