"""Small audio/file helpers shared by the selected model and offline training."""
import hashlib,math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.ndimage import maximum_filter1d,gaussian_filter1d

SR=16000


def sha(path):
    with open(path,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def pcm(wave):return np.rint(np.clip(wave,-1,1-1/32768)*32768).astype('<i2')


def reference_wave(path):
    x,sr=sf.read(path,dtype='float64')
    if x.ndim==2:x=x.mean(1)
    if sr!=SR:
        g=math.gcd(sr,SR);x=resample_poly(x,SR//g,sr//g)
    if not np.isfinite(x).all() or not 0<len(x)<60*SR or np.sqrt(np.mean(x*x))<1e-8:
        raise ValueError('Invalid or silent reference '+str(path))
    n=min(round(.005*SR),len(x)//2);ramp=.5-.5*np.cos(np.linspace(0,np.pi,n))
    x[:n]*=ramp;x[-n:]*=ramp[::-1]
    return x


def repeat_to_length(reference,samples,crossfade=320):
    if reference.ndim!=1 or not np.isfinite(reference).all() or samples<1 or len(reference)<4:raise ValueError('Invalid reference')
    out=reference.copy();starts=[0];overlap=min(crossfade,len(reference)//4)
    if overlap<1:raise ValueError('Positive overlap required')
    ramp=np.linspace(0,1,overlap)
    while len(out)<samples:
        starts.append(len(out)-overlap)
        joint=out[-overlap:]*(1-ramp)+reference[:overlap]*ramp
        out=np.concatenate([out[:-overlap],joint,reference[overlap:]])
    out=out[:samples].copy();fade=min(round(.005*SR),len(out)//2)
    out[-fade:]*=(.5+.5*np.cos(np.linspace(0,np.pi,fade)))
    return out,dict(copy_start_samples=starts,copies_touched=len(starts),crossfade_samples=overlap,
                    reference_samples=len(reference),first_copy_truncated=samples<len(reference))


def peak_limited_boost(wave,gain_db=24):
    """Demo-only pre-gain, bounded peaks, and explicit measured RMS change."""
    if wave.ndim!=1 or not len(wave) or not np.isfinite(wave).all() or not np.isfinite(gain_db):
        raise ValueError('Finite mono audio and gain required')
    boosted=wave*10**(gain_db/20)
    envelope=maximum_filter1d(np.abs(boosted),size=1601,mode='nearest')
    bound=np.minimum(1.,.95/np.maximum(envelope,1e-12))
    gain=np.minimum(bound,gaussian_filter1d(bound,80,mode='nearest'))
    result=boosted*gain
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    return result,dict(requested_pre_gain_db=gain_db,peak_ceiling=.95,
                       limiter='100ms max envelope; 5ms Gaussian gain smoothing',
                       effective_rms_gain_db=float(20*np.log10(max(rms(result),1e-12)/max(rms(wave),1e-12))))
