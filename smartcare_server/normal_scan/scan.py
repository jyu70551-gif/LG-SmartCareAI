"""정상 세탁 녹음 전체를 서버와 같은 방식(처음부터 10초씩, CRNN detect)으로 돌려 이벤트음 검출을 확인한다.

- 입력: data/10초_라벨링_결과/.../labels_10s.csv 순서대로 10초 클립(+끝자투리)을 이어 붙여 원 녹음을 복원
- 처리: replay.py와 같은 변환(모노 평균, 16kHz resample_poly, PCM16) → 10초 창마다 Detector.detect
- 알림: server.py AlertGate와 같은 규칙(세탁 1회에서 이상 유형별 첫 검출만 알림)
- 출력: detections.csv, windows.csv, summary.json, clips/*.wav(검출 창 앞뒤 10초 포함 30초), index.html

사용: smartcare_server 폴더에서  .venv\\Scripts\\python.exe normal_scan\\scan.py  ->  normal_scan\\build_page.py
결과 폴더: outputs/normal_full_scan (Git 제외: clips는 제공 녹음에서 잘라낸 음원). 2026-12-08 이전 CRNN의 결과표는
docs/model_records/2026-12-08/normal_full_scan에 보존
"""
import csv, json, sys, time
from collections import defaultdict, Counter
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SERVER = Path(__file__).resolve().parents[1]
HERE = SERVER / 'outputs/normal_full_scan'
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SERVER))
from detector import Detector  # noqa: E402

DATA = SERVER.parent / 'data/10초_라벨링_결과/10초_라벨링_결과'
CLIPS = DATA / '10초_클립'
SR, WIN = 16000, 160000
CONTEXT = 10  # 청취용 클립에 앞뒤로 붙이는 초


def to16k(path):
    y, sr = sf.read(path, dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def main():
    rows = list(csv.DictReader(open(DATA / 'labels_10s.csv', encoding='utf-8-sig')))
    paths = {p.name: p for p in CLIPS.rglob('*.mp3')}
    byfile = defaultdict(list)
    for r in rows: byfile[r['file']].append(r)
    tails = defaultdict(list)
    for p in (CLIPS / '_자투리(10초 미만)').glob('*.mp3'):
        tails[p.name.rsplit('_seg_', 1)[0]].append(p)

    det = Detector(SERVER / 'assets')
    out_clips = HERE / 'clips'; out_clips.mkdir(exist_ok=True)
    detections, windows, per_file = [], [], []
    t0 = time.time()
    for fi, (fname, rs) in enumerate(byfile.items(), 1):
        rs.sort(key=lambda r: int(r['clip_idx']))
        missing = [r['clip_name'] for r in rs if r['clip_name'] not in paths]
        parts = [to16k(paths[r['clip_name']]) for r in rs if r['clip_name'] in paths]
        parts += [to16k(p) for p in sorted(tails.get(fname.rsplit('.mp3', 1)[0], []))]
        audio = np.concatenate(parts)
        pcm_all = (np.clip(audio, -1, 1) * 32767).astype('<i2')
        n = len(pcm_all) // WIN
        states = {int(r['clip_idx']): (r['state'] or ('전환:' + r['transition_in_clip'])) for r in rs}
        seen, file_dets = set(), []
        for w in range(n):
            pcm = pcm_all[w * WIN:(w + 1) * WIN].tobytes()
            events = det.detect(pcm)
            abn = [e for e in events if not e['normal']]
            windows.append(dict(file=fname, window=w, start_s=w * 10, state=states.get(w, ''),
                                n_events=len(events), n_abnormal=len(abn),
                                labels='|'.join(e['label'] for e in events)))
            for e in events:
                notify = (not e['normal']) and e['label'] not in seen
                if notify: seen.add(e['label'])
                d = dict(file=fname, group=rs[0]['group'], reliability=rs[0]['reliability'], window=w,
                         start_s=w * 10, state=states.get(w, ''), label=e['label'], normal=e['normal'],
                         onset=e['onset'], offset=e['offset'], score=e['score'], would_notify=notify, clip='')
                if not e['normal']:
                    a = max(0, (w * 10 - CONTEXT) * SR); b = min(len(audio), ((w + 1) * 10 + CONTEXT) * SR)
                    name = f'{fi:02d}_w{w:04d}.wav'
                    if not (out_clips / name).exists():
                        sf.write(out_clips / name, audio[a:b], SR, subtype='PCM_16')
                    d.update(clip=f'clips/{name}', clip_start_s=a / SR)
                detections.append(d); file_dets.append(d)
        per_file.append(dict(file=fname, idx=fi, group=rs[0]['group'], reliability=rs[0]['reliability'],
                             duration_s=round(len(audio) / SR, 1), windows=n, missing_clips=len(missing),
                             abnormal_windows=len({d['window'] for d in file_dets if not d['normal']}),
                             abnormal_events=sum(not d['normal'] for d in file_dets),
                             notified_labels=sorted(seen)))
        print(f'[{fi}/{len(byfile)}] {fname}: {n}창, 이상 {per_file[-1]["abnormal_events"]}건, '
              f'알림 {sorted(seen)}  ({time.time() - t0:.0f}s)', flush=True)

    cols = ['file', 'group', 'reliability', 'window', 'start_s', 'state', 'label', 'normal', 'onset', 'offset',
            'score', 'would_notify', 'clip', 'clip_start_s']
    with open(HERE / 'detections.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, cols); wr.writeheader(); wr.writerows(detections)
    with open(HERE / 'windows.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, list(windows[0])); wr.writeheader(); wr.writerows(windows)
    abn = [d for d in detections if not d['normal']]
    summary = dict(
        recordings=len(per_file), windows=len(windows), hours=round(len(windows) * 10 / 3600, 2),
        abnormal_events=len(abn), abnormal_windows=len({(d['file'], d['window']) for d in abn}),
        recordings_with_alert=sum(bool(p['notified_labels']) for p in per_file),
        alerts_total=sum(len(p['notified_labels']) for p in per_file),
        abnormal_by_label=Counter(d['label'] for d in abn),
        alerts_by_label=Counter(l for p in per_file for l in p['notified_labels']),
        abnormal_by_state=Counter(d['state'] if not d['state'].startswith('전환') else '전환구간' for d in abn),
        normal_events_by_label=Counter(d['label'] for d in detections if d['normal']),
        per_file=per_file)
    (HERE / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_file'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
