"""Check our frozen encoder against the author's official eval implementation."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import json,sys,time,importlib.util
import requests
import numpy as np
import torch
from prepare_panns_transfer import OUT,WEIGHT,digest
from panns_event import PannsEncoder,load_official_state


def main():
    torch.set_num_threads(2)
    folder=OUT/'upstream_verification';folder.mkdir(exist_ok=True)
    record={}
    for filename in ['models.py','pytorch_utils.py']:
        url='https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/pytorch/'+filename
        response=requests.get(url,timeout=(15,30));response.raise_for_status()
        path=folder/filename;path.write_bytes(response.content)
        record[filename]=dict(url=url,sha256=digest(path))
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('official_panns_verification',folder/'models.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    official=module.Cnn14_16k(16000,512,160,64,50,8000,527).eval()
    checkpoint=OUT/'pretrained'/WEIGHT
    official.load_state_dict(load_official_state(checkpoint),strict=True)
    ours=PannsEncoder(checkpoint)
    wave=np.load(OUT/'train_pcm16.npy',mmap_mode='r')[:1].astype(np.float32)/32768
    x=torch.from_numpy(wave)
    with torch.inference_mode():
        expected=official(x)['clipwise_output'];actual=ours.original_tagging(x)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        timings=[]
        for _ in range(3):
            started=time.perf_counter();h=ours(x);timings.append(time.perf_counter()-started)
    result=dict(official_tagging_equivalent=True,max_abs_error=float((expected-actual).abs().max()),
        feature_shape=list(h.shape),cpu_10s_encoder_seconds=timings,threads=2,
        encoder_sha256=digest(checkpoint),upstream_source_snapshots=record)
    (OUT/'encoder_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('ENCODER_VERIFIED',json.dumps(result),flush=True)


if __name__=='__main__':main()
