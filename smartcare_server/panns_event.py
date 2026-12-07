"""PANNs CNN14_16k feature transfer with a temporal nine-event output head.

Encoder structure/preprocessing follows the author's Cnn14_16k and ConvBlock:
https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py
Full official state dictionaries are loaded strictly, including original tagging
layers; the new temporal output is trained separately, not a pretrained SED model.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from detector import Detector,CLASSES

FEATURE_VERSION='cnn14-16k-block3-block6-temporal-v1'
HEAD_VERSION='temporal-convolution-stage-v1'


def load_official_state(checkpoint):
    """Legacy official checkpoint has NumPy statistics alongside tensor weights.

    Verify the distribution's checksum first, keep weights_only=True, and allow
    only named NumPy array/scalar constructors instead of arbitrary pickle code.
    """
    with Path(checkpoint).open('rb') as f:md5=hashlib.file_digest(f,'md5').hexdigest()
    if md5!='362fc5ff18f1d6ad2f6d464b45893f2c':raise ValueError('Official PANNs checkpoint MD5 mismatch')
    allowed=[(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),
             (np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.ndarray,np.dtype]
    allowed += [type(np.dtype(t)) for t in (np.float64,np.float32,np.int64,np.int32,np.uint8,np.bool_)]
    with torch.serialization.safe_globals(allowed):
        return torch.load(Path(checkpoint),map_location='cpu',weights_only=True)['model']


class ConvBlock(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.conv1=nn.Conv2d(ci,co,3,padding=1,bias=False)
        self.conv2=nn.Conv2d(co,co,3,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(co);self.bn2=nn.BatchNorm2d(co)

    def forward(self,x,pool):
        x=F.relu_(self.bn1(self.conv1(x)))
        x=F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x,pool)


class PannsEncoder(nn.Module):
    def __init__(self,checkpoint):
        super().__init__()
        from torchlibrosa.stft import Spectrogram,LogmelFilterBank
        self.spectrogram_extractor=Spectrogram(n_fft=512,hop_length=160,win_length=512,
            window='hann',center=True,pad_mode='reflect',freeze_parameters=True)
        self.logmel_extractor=LogmelFilterBank(sr=16000,n_fft=512,n_mels=64,fmin=50,fmax=8000,
            ref=1.,amin=1e-10,top_db=None,freeze_parameters=True)
        self.bn0=nn.BatchNorm2d(64)
        for k,(ci,co) in enumerate(zip([1,64,128,256,512,1024],[64,128,256,512,1024,2048]),1):
            setattr(self,f'conv_block{k}',ConvBlock(ci,co))
        self.fc1=nn.Linear(2048,2048)
        self.fc_audioset=nn.Linear(2048,527)
        self.load_state_dict(load_official_state(checkpoint),strict=True)
        self.eval()
        for p in self.parameters():p.requires_grad_(False)

    def temporal_maps(self,wave):
        if wave.ndim!=2 or wave.shape[1]!=160000 or not torch.isfinite(wave).all():
            raise ValueError('Expected finite 10-second mono waveform [batch,160000] at 16kHz')
        if self.training:raise ValueError('The pretrained feature encoder must remain frozen in eval mode')
        x=self.logmel_extractor(self.spectrogram_extractor(wave))
        x=self.bn0(x.transpose(1,3)).transpose(1,3)
        fine=None
        for k in range(1,7):
            x=getattr(self,f'conv_block{k}')(x,(2,2) if k<6 else (1,1))
            if k==3:fine=x.mean(3)
        return fine,x.mean(3)

    def forward(self,wave):
        fine,deep=self.temporal_maps(wave)
        deep=F.interpolate(deep,size=fine.shape[-1],mode='linear',align_corners=False)
        return torch.cat([fine,deep],dim=1).transpose(1,2)

    def original_tagging(self,wave):
        _,deep=self.temporal_maps(wave)
        pooled=deep.amax(2)+deep.mean(2)
        return torch.sigmoid(self.fc_audioset(F.relu_(self.fc1(pooled))))


class PannsGruEventHead(nn.Module):
    def __init__(self,use_context=True):
        super().__init__();self.use_context=use_context
        self.project=nn.Sequential(nn.LayerNorm(2304),nn.Linear(2304,128),nn.ReLU(),nn.Dropout(.2))
        self.stage_head=nn.Sequential(nn.Linear(256,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,4))
        self.stage_embedding=nn.Embedding(4,8)
        self.rnn=nn.GRU(136,64,batch_first=True,bidirectional=True)
        self.out=nn.Linear(128,9)

    def forward(self,features):
        if features.ndim!=3 or features.shape[1:]!=(125,2304) or not torch.isfinite(features).all():
            raise ValueError('Expected finite PANNs temporal features [batch,125,2304]')
        x=self.project(features)
        pooled=torch.cat([x.mean(1),x.amax(1)],dim=-1)
        stage_logits=self.stage_head(pooled)
        probabilities=stage_logits.softmax(-1)
        context=probabilities@self.stage_embedding.weight
        if not self.use_context:context=torch.zeros_like(context)
        x=self.rnn(torch.cat([x,context[:,None,:].expand(-1,len(x[0]),-1)],dim=-1))[0]
        logits=self.out(x).transpose(1,2)
        # Output spacing is 40ms for decoder compatibility. Underlying shallow
        # features are 80ms and deep features 320ms; interpolation adds no detail.
        logits=F.interpolate(logits,size=250,mode='linear',align_corners=False).transpose(1,2)
        return dict(event_logits=logits,stage_logits=stage_logits,stage_probabilities=probabilities)


class PannsEventHead(nn.Module):
    """Parallel temporal convolutions over pretrained maps, with soft context."""
    def __init__(self,use_context=True):
        super().__init__();self.use_context=use_context
        self.project=nn.Sequential(nn.LayerNorm(2304),nn.Linear(2304,128),nn.ReLU(),nn.Dropout(.2))
        self.stage_head=nn.Sequential(nn.Linear(256,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,4))
        self.stage_embedding=nn.Embedding(4,8)
        self.temporal=nn.Sequential(nn.Conv1d(136,128,3,padding=1),nn.ReLU(),nn.Dropout(.2),
            nn.Conv1d(128,128,3,padding=4,dilation=4),nn.ReLU())
        self.out=nn.Linear(128,9)

    def forward(self,features):
        if features.ndim!=3 or features.shape[1:]!=(125,2304) or not torch.isfinite(features).all():
            raise ValueError('Expected finite PANNs temporal features [batch,125,2304]')
        x=self.project(features)
        stage_logits=self.stage_head(torch.cat([x.mean(1),x.amax(1)],dim=-1))
        probabilities=stage_logits.softmax(-1)
        context=probabilities@self.stage_embedding.weight
        if not self.use_context:context=torch.zeros_like(context)
        x=torch.cat([x,context[:,None,:].expand(-1,x.shape[1],-1)],dim=-1).transpose(1,2)
        x=self.temporal(x).transpose(1,2)
        logits=F.interpolate(self.out(x).transpose(1,2),size=250,mode='linear',align_corners=False).transpose(1,2)
        return dict(event_logits=logits,stage_logits=stage_logits,stage_probabilities=probabilities)


class PannsDetector:
    def __init__(self,checkpoint,head_assets):
        folder=Path(head_assets);self.config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        if self.config['feature_version']!=FEATURE_VERSION or self.config['classes']!=CLASSES:
            raise ValueError('Incompatible PANNs feature/class definition')
        with Path(checkpoint).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=self.config['encoder_sha256']:raise ValueError('PANNs encoder checksum mismatch')
        self.encoder=PannsEncoder(checkpoint)
        version=self.config.get('head_version','gru-v1')
        if version not in (HEAD_VERSION,'gru-v1'):raise ValueError('Incompatible PANNs event head version')
        self.head=(PannsEventHead if version==HEAD_VERSION else PannsGruEventHead)(self.config['use_context'])
        self.head.load_state_dict(torch.load(folder/'event_head.pt',map_location='cpu',weights_only=True))
        self.head.eval()
        for p in self.head.parameters():p.requires_grad_(False)
        # Reuse the existing decoder without loading a second CRNN network.
        self.decoder=Detector.__new__(Detector)
        self.decoder.config=self.config['postproc']

    def detect_with_context(self,pcm):
        wave=np.frombuffer(pcm,dtype='<i2')
        if len(wave)!=160000:raise ValueError('Expected exactly 10 seconds of 16kHz mono PCM16')
        with torch.inference_mode():
            result=self.head(self.encoder(torch.from_numpy(wave.astype(np.float32)/32768)[None]))
        return dict(events=self.decoder.events_from_probabilities(torch.sigmoid(result['event_logits'])[0].numpy()),
            stage_probabilities=dict(zip(['inlet','wash','soak','spin'],result['stage_probabilities'][0].tolist())),
            stage_probabilities_calibrated=False,experimental=True)

    def detect(self,pcm):return self.detect_with_context(pcm)['events']
