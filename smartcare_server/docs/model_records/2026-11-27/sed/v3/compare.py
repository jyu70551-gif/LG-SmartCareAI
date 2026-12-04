"""Compare v2 (old data) vs v3-FA vs v3-FA+FMS on the v4 test set and on full unseen recordings.
All three use thresholds tuned / calibrated on the v4 validation set (same rule for every model)."""
import os, sys, json, subprocess, numpy as np, pandas as pd, torch, torchaudio, glob
sys.path.insert(0, '/home/claude/sedm3')
from crnn import CRNN, CLASSES
from evaluate import to_events, GAP
torch.set_num_threads(2)
D = '/home/claude/sed_ds4'; R = '/home/claude/sedm3'
MODELS = {'v2 (기존)': ('v2', '/home/claude/sedm2/norm.npz'), 'v3 FilterAugment': ('fa', f'{R}/norm.npz'), 'v3 FA+Freq-MixStyle': ('fams', f'{R}/norm.npz')}
NEW_TEST = ['6.14bed quilt cover2.3KG.mp3', '7.6summer clothes2.55KG.mp3', '6.27shirt2KG.mp3', '170405_2040.mp3', '190923_1936.mp3', '191016_2011.mp3', '191105_2043.mp3']
ALERT = ['coin_hits', 'unbalance_knock', 'rattle_buzz', 'snag_squeal', 'inlet_hiss', 'bearing_wear']

CL = pd.read_csv(f'{D}/meta/clips_test.csv'); CL['cid'] = CL.filename.str.replace('.flac', '', regex=False)
CL['true'] = CL.types.fillna('').apply(lambda s: set(t for t in s.split(',') if t))
src = {json.load(open(f))['clip']: json.load(open(f))['file'] for f in glob.glob(f'{D}/lab/test/*.json')}
CL['new_rec'] = CL.cid.map(lambda c: src[c] in NEW_TEST)
def rise_of(r, cl):
    for kv in str(r).split(';'):
        if kv.startswith(cl + ':'): return float(kv.split(':')[1])

mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=320, n_mels=64, f_min=20, f_max=8000)
DATA = glob.glob('/mnt/user-data/uploads/세탁기_오디오_데이터셋_r9984s6rxd-1/*/*/data')[0]
raw_feats = {}
for f in NEW_TEST:                                 # every 10 s clip of each unseen recording, nothing added
    from scipy.signal import resample_poly
    y = resample_poly(np.load(f'/home/claude/exp/audio/{f}.32000.npy').astype(np.float32) / 32768, 1, 2).astype(np.float32)
    n = len(y) // 160000; keep = [i for i in range(n) if 20 * np.log10(np.sqrt(np.mean(y[i * 160000:(i + 1) * 160000] ** 2)) + 1e-9) > -60]
    raw_feats[f] = torch.stack([torch.log(mel(torch.from_numpy(y[i * 160000:(i + 1) * 160000].copy())) + 1e-8)[:, :500] for i in keep])

rows_a, rows_b, rows_u = [], [], []
for name, (d, normp) in MODELS.items():
    W = f'{R}/{d}'; det = json.load(open(f'{W}/test_detections.json')); cal = json.load(open(f'{W}/calibration.json'))
    pp = json.load(open(f'{W}/postproc.json'))
    sc = lambda c, t: max([e['score'] for e in det[c] if e['event_label'] == t], default=0.0)
    alert = lambda c, t: sc(c, t) >= cal[t]['score_thr'] if t in cal else sc(c, t) > 0
    for grp, sub in [('기존 녹음 3개', CL[~CL.new_rec]), ('새 녹음 7개(학습X)', CL[CL.new_rec])]:
        bg = sub[sub.n_types == 0]
        r = {'모델': name, '테스트 녹음': grp}
        for t in ALERT:
            pos = sub[sub.true.apply(lambda s: t in s)]
            r[t] = round(float(np.mean([alert(c, t) for c in pos.cid])), 3)
        r['오알람(무이벤트 클립)'] = round(float(np.mean([any(alert(c, t) for t in ALERT) for c in bg.cid])), 3)
        rows_a.append(r)
    # bearing level + bearing/squeal confusion (single-type clips)
    b1 = CL[CL.true.apply(lambda s: s == {'bearing_wear'})].copy(); b1['rise'] = b1.band_rise_db.apply(lambda x: rise_of(x, 'bearing_wear'))
    sq = CL[CL.true.apply(lambda s: s == {'snag_squeal'})]
    rows_b.append({'모델': name,
                   '약한 베어링(≤1.2dB) 검출': round(float(np.mean([alert(c, 'bearing_wear') for c in b1[b1.rise <= 1.2].cid])), 3),
                   '기본 베어링(1.5~2.5dB) 검출': round(float(np.mean([alert(c, 'bearing_wear') for c in b1[b1.rise >= 1.5].cid])), 3),
                   '베어링→끽끽 오인': round(float(np.mean([alert(c, 'snag_squeal') for c in b1.cid])), 3),
                   '끽끽→베어링 오인': round(float(np.mean([alert(c, 'bearing_wear') for c in sq.cid])), 3)})
    # full unseen recordings
    net = CRNN(); net.load_state_dict(torch.load(f'{W}/best.pt')); net.eval()
    z = np.load(normp); mu, sd = torch.from_numpy(z['mu'][:, None]), torch.from_numpy(z['sd'][:, None])
    hits = {t: [] for t in ALERT}; anyh = []
    for f, X in raw_feats.items():
        with torch.no_grad(): P = torch.cat([torch.sigmoid(net((X[i:i + 64] - mu) / sd)) for i in range(0, len(X), 64)]).numpy()
        for i in range(len(P)):
            a = {}
            for t in ALERT:
                k = CLASSES.index(t); ev = to_events(P[i, :, k], pp[t]['thr'], pp[t]['med'], GAP[t])
                s = max([float(P[i, int(x / .04):max(int(y / .04), int(x / .04) + 1), k].mean()) for x, y in ev], default=0)
                a[t] = s >= cal[t]['score_thr']; hits[t].append(a[t])
            anyh.append(any(a.values()))
    rows_u.append({'모델': name, '클립 수': len(anyh), **{t: round(float(np.mean(v)), 3) for t, v in hits.items()}, '아무 유형이나': round(float(np.mean(anyh)), 3)})

A, B, U = pd.DataFrame(rows_a), pd.DataFrame(rows_b), pd.DataFrame(rows_u)
pd.set_option('display.width', 250)
print('== A. 테스트셋 클립 검출률 (알림 기준 적용) ==\n', A.to_string(index=False))
print('\n== B. 베어링 약한 신호 / 베어링-끽끽 혼동 ==\n', B.to_string(index=False))
print('\n== C. 학습에 없는 녹음 7개 전체 (아무 소리도 안 섞음) 알림 비율 ==\n', U.to_string(index=False))
A.to_csv(f'{R}/compare_testset.csv', index=False); B.to_csv(f'{R}/compare_bearing.csv', index=False); U.to_csv(f'{R}/compare_unseen_recordings.csv', index=False)
