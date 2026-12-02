"""제품과 같은 '소리만' 경로의 세탁 전체 특징 캐시 (레드팀 점검 1).

평가에 쓴 기존 캐시(outputs/cache/dense)는 센서로 만든 단계 구간표와 센서 모터 신호(세탁 단계의 드럼 멈춤 창 제외)를 썼다.
제품에는 센서가 없으므로, 여기서는 세탁 전체를 3초 창으로 자르고 단계는 단계 구분 CNN(soundcare.stage)이 정한다. 창은 하나도 빼지 않는다.
  저장: outputs/cache/dense_sound/<세탁>.npz (F [n,80], start [n], stage [n], level [n])
  주의: 단계 CNN(outputs/models/stage_cnn.pt)은 LARCO 4기종 전체로 학습해 이 기기들을 이미 봤다 → 단계 정확도는 여전히 낙관적이다.
실행: python tools/build_sound_only_cache.py [작업 프로세스 수=3]
평가: SOUNDCARE_DENSE=dense_sound python tools/evaluate.py 40
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from soundcare.config import CACHE, AUDIO_DIR, AUDIO_META, SR, WIN_S
from soundcare.features import window_feats
from soundcare.level import window_level

DST = CACHE / "dense_sound"
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]


def one(args):
    cycle, path = args
    out = DST / f"{cycle}.npz"
    if out.exists():
        return 0
    from soundcare.stage import StageClassifier
    y, _ = sf.read(path, dtype="float32")
    F, S = window_feats(y)
    st = StageClassifier().predict(y)[:len(F)]; F, S = F[:len(st)], S[:len(st)]
    L = window_level(y, S)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, F=F.astype(np.float32), start=S, stage=np.asarray(st, np.int8), level=L.astype(np.float32))
    tmp.replace(out)
    return len(F)


if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    flac = {p.stem: p for p in AUDIO_DIR.rglob("*.flac")}
    jobs = [(c, flac[c]) for c in am[am.machine.isin(MACHINES)].cycle if c in flac and not (DST / f"{c}.npz").exists()]
    print(f"남은 세탁 {len(jobs)}", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        for k, _ in enumerate(ex.map(one, jobs), 1):
            if k % 20 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    print("done", flush=True)
