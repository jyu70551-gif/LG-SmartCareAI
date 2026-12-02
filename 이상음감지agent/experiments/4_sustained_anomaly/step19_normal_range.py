"""STEP 19. ②-c 정상 작동 범위 판정 (정상 녹음만으로 학습, 범위 밖 = '미확인 이상음, 판단 보류').

모델: 단계(급수/세탁/배수)별 3초 창 특징의 정상 분포 → 마할라노비스 거리(Ledoit-Wolf 공분산).
  특징 80개: MFCC c1~c39 시간 평균(c0 평균 = 절대 크기는 녹음 이득에 좌우되어 제외),
            c0~c39 시간 표준편차, c0 프레임 간 최대 상승(순간 충격음).
  임계값: 학습 창 점수의 99.5 백분위.
평가 (기기 하나 빼기, 정상기 KUBO·KUNFT·becken):
  A. 오탐: 학습에 안 쓴 정상기 창 중 '범위 밖' 비율. 고장기(becken-flt)도 소리로는 정상 작동음이므로 함께 본다.
  B. 탐지: 빠진 기기 창에 LG 정상 작동음 A 8종(소음 문의형)을 SNR +6/0/-6/-12 dB로 섞어 '범위 밖' 비율.
  C. 대조: 같은 방식으로 LG 공식 '정상 작동음' 5종을 섞음. B와 비슷하게 잡히면 이상음이 아니라
     '다른 마이크로 녹음한 소리'를 잡는 것이다.
출력: outputs/step19_report.txt, outputs/step19_scores.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import os, glob
import numpy as np, pandas as pd, soundfile as sf, librosa
from sklearn.covariance import LedoitWolf
from common import OUT, SR, cycle_files, DATA

N_MFCC, NFFT, HOP, WIN = 40, 1024, 256, 3
STAGES = ["급수", "세탁", "배수"]
NORMALS = ["KUBO-1_KBWM8321", "KUNFT_KWM5316", "becken_BWM5381IX"]
FAULTY = "becken-flt_BWM5381IX"
SNRS = [6, 0, -6, -12]
N_MIX = 240  # 빠진 기기에서 섞기 시험에 쓸 창 수 (단계별 80)
ANOM = ["03_세탁시_철퍼덕", "04_세탁시_철퍼덕", "04_세탁통을_흔들면", "05_세탁_시_우~웅",
        "06_급탈수_시_간헐적_쇠갈림", "07_탈수_시_타다닥", "08_탈수_초반_텅텅", "09_탈수_할_때_덜덜덜"]
NORM_LG = ["01_도어_잠금", "02_급수시", "03_급수시", "05_세탁_헹굼_중_물_순환", "06_탈수_배수_동작_중"]
rng = np.random.default_rng(0)


def feats(M):
    M = M.astype(np.float64)
    return np.r_[M[1:].mean(1), M.std(1), np.diff(M[0]).max()]


def mfcc(y):
    return librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=NFFT, hop_length=HOP)


def lg_clip(prefix):
    f = [p for p in glob.glob(str(DATA / "lg_audio" / "*.mp3")) if os.path.basename(p).startswith(prefix)][0]
    y, _ = librosa.load(f, sr=SR)
    n = WIN * SR
    if len(y) < n:
        y = np.tile(y, int(np.ceil(n / len(y))))
    e = np.convolve(y ** 2, np.ones(n), "valid")[::SR // 4]  # 가장 소리가 큰 3초
    s = int(np.argmax(e)) * (SR // 4)
    return y[s:s + n].astype(np.float32)


class StageModel:
    def fit(self, F, stage):
        self.m = {}
        for st in STAGES:
            Z = F[stage == st]
            mu, sd = Z.mean(0), Z.std(0) + 1e-9
            lw = LedoitWolf().fit((Z - mu) / sd)
            P = lw.precision_
            d = self._d((Z - mu) / sd, P)
            self.m[st] = (mu, sd, P, np.percentile(d, 99.5))
        return self

    @staticmethod
    def _d(Z, P):
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, P, Z))

    def score(self, F, stage):
        out = np.empty(len(F))
        for st in STAGES:
            k = stage == st
            if k.any():
                mu, sd, P, th = self.m[st]
                out[k] = self._d((F[k] - mu) / sd, P) / th  # >1 이면 범위 밖
        return out


def main():
    meta = pd.read_csv(OUT / "mfcc_windows_meta.csv", encoding="utf-8-sig")
    X = np.load(OUT / "mfcc_windows.npz")["X"]
    F = np.stack([feats(x) for x in X])
    stage = meta.stage.values
    files = cycle_files()
    clips = {p: lg_clip(p) for p in ANOM + NORM_LG}
    lines, rows = [], []

    def log(s=""):
        print(s, flush=True); lines.append(s)

    log("②-c 정상 작동 범위 — 기기 하나 빼기 (학습: 나머지 정상기, 임계값 = 학습 점수 99.5 백분위)")
    for held in NORMALS:
        tr = meta.machine.isin([m for m in NORMALS if m != held]).values
        model = StageModel().fit(F[tr], stage[tr])
        log(f"\n[빠진 기기 {held}]  학습 창 {tr.sum()}")
        # A. 오탐
        for name in [held] + ([FAULTY] if held == "becken_BWM5381IX" else []):
            te = (meta.machine == name).values
            s = model.score(F[te], stage[te])
            per = " / ".join(f"{st} {np.mean(s[stage[te] == st] > 1) * 100:.1f}%" for st in STAGES)
            cyc = pd.Series(s > 1).groupby(meta.cycle.values[te]).mean()
            log(f"  A. 오탐 {name}: 창 {np.mean(s > 1) * 100:.1f}% ({per}); "
                f"사이클별 범위 밖 비율 중앙값 {cyc.median() * 100:.1f}%, 최대 {cyc.max() * 100:.1f}%")
            for c, v in zip(meta.cycle.values[te], s):
                rows.append(dict(fold=held, kind="normal", machine=name, cycle=c, score=v))
        # B, C. 섞기
        idx = np.concatenate([rng.choice(np.where((meta.machine == held).values & (stage == st))[0], N_MIX // 3, replace=False)
                              for st in STAGES])
        base = []
        for i in idx:
            r = meta.iloc[i]
            y, _ = sf.read(files[r.cycle][0], start=int(r.start) * SR, stop=(int(r.start) + WIN) * SR, dtype="float32")
            base.append(y)
        res = {}
        for p, c in clips.items():
            for snr in SNRS:
                Fm = []
                for y in base:
                    g = np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(c ** 2)) + 1e-12) * 10 ** (snr / 20)
                    Fm.append(feats(mfcc(y + g * c)))
                s = model.score(np.stack(Fm), stage[idx])
                res[(p, snr)] = np.mean(s > 1)
                rows += [dict(fold=held, kind=("anomaly" if p in ANOM else "lg_normal"), machine=p, cycle=f"snr{snr}", score=v) for v in s]
        for grp, names in [("B. LG 정상 작동음 A 8종(소음 문의형, 이름만 보고 이상음으로 잘못 분류했던 묶음)", ANOM), ("C. LG 정상 작동음 B 5종", NORM_LG)]:
            log(f"  {grp} 섞었을 때 범위 밖 비율: " +
                ", ".join(f"SNR {snr:+d} dB {np.mean([res[(p, snr)] for p in names]) * 100:.0f}%" for snr in SNRS))
        log("    소리별 (SNR 0 dB): " + ", ".join(f"{p.split('_', 1)[1][:10]} {res[(p, 0)] * 100:.0f}%" for p in ANOM + NORM_LG))
    pd.DataFrame(rows).to_csv(OUT / "step19_scores.csv", index=False, encoding="utf-8-sig")
    (OUT / "step19_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
