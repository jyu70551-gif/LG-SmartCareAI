"""Causal acoustic stage LR; explicit history belongs to a single session."""
import numpy as np
import torch


def acoustic_vectors(detector,wave):
    if wave.ndim!=2 or wave.shape[1]!=160000 or not torch.isfinite(wave).all():
        raise ValueError('Expected finite mono 16kHz 10s wave batches')
    mel=torch.log(detector.mel(wave)+1e-8)[:,:,:500]
    rms=(wave.square().mean(1).sqrt()+1e-8).log()[:,None]
    return torch.cat([mel.mean(-1),mel.std(-1,correction=0),rms],1).numpy()


def history_features(v):
    if v.ndim!=2 or not np.isfinite(v).all():raise ValueError('Invalid acoustic vectors')
    x=np.zeros((len(v),6,v.shape[1]),np.float32);valid=np.zeros((len(v),6),np.float32)
    for i in range(len(v)):
        row=v[max(0,i-5):i+1];x[i,-len(row):]=row;valid[i,-len(row):]=1
    return np.concatenate([x.reshape(len(v),-1),valid],axis=1)


def predict_sequence(model,vectors,history=None):
    if history is None:history=vectors[:0]
    if history.ndim!=2 or history.shape[1:]!=vectors.shape[1:] or len(history)>5:
        raise ValueError('History must contain at most five windows of this session')
    if model.classes_.tolist()!=[0,1,2,3]:raise ValueError('Incompatible stage class order')
    joined=np.concatenate([history,vectors]);n=len(history)
    return model.predict_proba(history_features(joined)[n:]),joined[-5:].copy()
