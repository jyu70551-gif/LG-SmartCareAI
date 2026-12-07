"""Fetch official weights and reconstruct/verify the existing paired wave dataset."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import sys,json,hashlib,tempfile,importlib.util
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('SMARTCARE_DATA_ROOT',str(ROOT))).resolve()
OUT=DATA/'outputs/larco_eval/panns_transfer';OUT.mkdir(parents=True,exist_ok=True)
WEIGHT='Cnn14_16k_mAP=0.438.pth'
EXPECTED_MD5='362fc5ff18f1d6ad2f6d464b45893f2c'
URL='https://zenodo.org/records/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1'


def digest(path,algorithm='sha256'):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,algorithm).hexdigest()


def download():
    folder=OUT/'pretrained';folder.mkdir(exist_ok=True);path=folder/WEIGHT
    if not path.exists():
        partial=path.with_suffix('.download')
        size=358668570;step=8*1024*1024
        with partial.open('wb') as f:f.truncate(size)
        def fetch(start):
            end=min(size,start+step)-1
            response=requests.get(URL,headers={'Range':f'bytes={start}-{end}'},timeout=(20,60))
            response.raise_for_status()
            if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}' or len(response.content)!=end-start+1:
                raise ValueError('Server did not return the requested checkpoint range')
            with partial.open('r+b') as f:f.seek(start);f.write(response.content)
            return len(response.content)
        written=0
        with ThreadPoolExecutor(max_workers=3) as pool:
            for task in as_completed([pool.submit(fetch,start) for start in range(0,size,step)]):
                written+=task.result()
                print('DOWNLOAD_MB',round(written/1024**2),flush=True)
        if digest(partial,'md5')!=EXPECTED_MD5:raise ValueError('Official checkpoint MD5 mismatch')
        partial.replace(path)
    assert digest(path,'md5')==EXPECTED_MD5
    provenance=dict(url=URL,official_repository='https://github.com/qiuqiangkong/audioset_tagging_cnn',
        filename=WEIGHT,bytes=path.stat().st_size,official_md5=EXPECTED_MD5,sha256=digest(path))
    (folder/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
    print('CHECKPOINT_VERIFIED',path.stat().st_size,flush=True)


def waves():
    manifest=OUT/'wave_dataset.json'
    if manifest.exists():
        info=json.loads(manifest.read_text(encoding='utf8'))
        for split,row in info['splits'].items():assert digest(OUT/f'{split}_pcm16.npy')==row['file_sha256']
        print('VERIFIED_WAVE_CACHE',flush=True);return
    # Reuse the previously inspected offline recipe, without modifying its cache.
    recipe=DATA/'outputs/larco_eval/train_internal.py'
    sys.path.insert(0,str(recipe.parent))
    spec=importlib.util.spec_from_file_location('panns_original_recipe',recipe)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ev.AnomalyDetector=lambda:None  # recipe's unused k-NN object is unnecessary
    from detector import Detector
    det=Detector(DATA/'assets');torch.set_num_threads(2)
    captured=[];original_features=module.features
    def capture(detector,wave):
        captured.append(np.rint(wave*32768).astype('<i2'))
        return original_features(detector,wave)
    module.features=capture
    with tempfile.TemporaryDirectory(prefix='panns_recipe_') as scratch:
        module.OUT=Path(scratch)
        (module.OUT/'additional_recordings.json').write_bytes((DATA/'outputs/larco_eval/model_finetune/additional_recordings.json').read_bytes())
        datasets,reconstructed=module.prepare(det,['train','validation','test'])
    old=DATA/'outputs/larco_eval/model_finetune'
    a=json.loads((old/'dataset_manifest_train_validation.json').read_text(encoding='utf8'))
    b=json.loads((old/'dataset_manifest_test.json').read_text(encoding='utf8'))
    expected={**a['samples'],**b['samples']}
    assert reconstructed['samples']==expected,'Recipe/source mismatch; cannot make a paired comparison'
    # prepare() emits all recording backgrounds first, then all prior-domain anchors.
    by_split={s:[] for s in expected};cursor=0
    for anchor in (False,True):
        for split,rows in expected.items():
            n=sum(r['anchor']==anchor for r in rows)
            by_split[split].extend(captured[cursor:cursor+n]);cursor+=n
    assert cursor==len(captured)
    records={}
    for split,rows in expected.items():
        path=old/('dataset_test.npz' if split=='test' else 'dataset_train_validation.npz')
        with np.load(path) as z:
            assert np.array_equal(datasets[split][0].astype(np.float16),z[split+'_x']),('Logmel mismatch',split)
            assert np.array_equal(datasets[split][1],z[split+'_y']),('Target mismatch',split)
        pcm=np.stack(by_split[split]);assert pcm.shape==(len(rows),160000)
        # Every captured signal is already the exact PCM-quantized float waveform
        # seen by the earlier CRNN feature extractor, not another gain-normalized copy.
        target=OUT/f'{split}_pcm16.npy';np.save(target,pcm)
        records[split]=dict(n=len(rows),file_sha256=digest(target),
            exact_old_logmel_verified=True,exact_old_targets_verified=True)
        print('WAVE_DATASET_VERIFIED',split,len(rows),flush=True)
    for s,t in [('train','validation'),('train','test'),('validation','test')]:
        assert not {r['source_recording'] for r in expected[s]}&{r['source_recording'] for r in expected[t]}
        assert not {r['wave_sha256'] for r in expected[s]}&{r['wave_sha256'] for r in expected[t]}
    info=dict(splits=records,recipe_sha256=digest(recipe),
        old_manifest_hashes={p.name:digest(p) for p in [old/'dataset_manifest_train_validation.json',old/'dataset_manifest_test.json']},
        sample_rate=16000,seconds=10,pcm='signed little-endian int16',source_recording_disjoint=True,
        note='Original recipe regenerated; normalized CRNN log-mel cache and event targets match bit-for-bit. Existing synthetic labels are not verified machine faults.')
    manifest.write_text(json.dumps(info,indent=2),encoding='utf8')


if __name__=='__main__':
    download()
    waves()
