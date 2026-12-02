"""STEP 21. ②-c 정상 작동 범위 — 자기 기준선판 (같은 기기의 처음 K회 세탁으로 범위 학습).

배경(step19): 다른 기기로 학습한 범위는 오탐 33~57%, 이상음을 섞어도 범위 밖 비율이 늘지 않음
  → '처음 보는 기기'를 잡을 뿐, 이상음을 잡지 못한다. ②-b(step20)처럼 그 기기 자신을 기준으로 바꿔 본다.
방법
  - 특징·모델은 step19와 같음(단계별 MFCC 80차원 → Ledoit-Wolf 마할라노비스 거리).
  - 기기별 시간순. 처음 K회 세탁 = 기준. 임계값 = 기준 세탁 하나씩 빼기로 얻은 '처음 보는 세탁' 점수의 99.5 백분위.
평가 (기기 4대 각각)
  A. 오탐: 기준 이후 세탁의 창 중 범위 밖 비율(단계별), 세탁별 범위 밖 비율 분포
  B. 탐지: 기준 이후 창에 LG 이상음 8종을 SNR +6/0/-6/-12 dB로 섞었을 때 범위 밖 비율
  C. 대조: LG 정상 작동음 5종을 섞었을 때. B≈C면 '다른 녹음'을 잡는 것이지 이상음을 잡는 것이 아님
출력: outputs/step21_report.txt, outputs/step21_scores.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, AUDIO_META
from step19_normal_range import feats, mfcc, lg_clip, StageModel, STAGES, ANOM, NORM_LG, SNRS, WIN

K = 10           # 기준 세탁 수 [확인 필요]
N_MIX = 240
MACHINES = ["KUBO-1_KBWM8321", "KUNFT_KWM5316", "becken_BWM5381IX", "becken-flt_BWM5381IX"]
rng = np.random.default_rng(0)


class CalibModel(StageModel):
    """임계값을 기준 세탁 하나씩 빼기 점수로 다시 잡는다."""
    def fit_cv(self, F, stage, cyc):
        oos = []
        for c in np.unique(cyc):
            tr = cyc != c
            m = StageModel().fit(F[tr], stage[tr])
            for st in STAGES:
                k = (cyc == c) & (stage == st)
                if k.any():
                    mu, sd, P, _ = m.m[st]
                    oos.append((st, self._d((F[k] - mu) / sd, P)))
        self.fit(F, stage)
        for st in STAGES:
            d = np.concatenate([v for s, v in oos if s == st])
            mu, sd, P, _ = self.m[st]
            self.m[st] = (mu, sd, P, np.percentile(d, 99.5))
        return self


def main():
    meta = pd.read_csv(OUT / "mfcc_windows_meta.csv", encoding="utf-8-sig")
    X = np.load(OUT / "mfcc_windows.npz")["X"]
    F = np.stack([feats(x) for x in X])
    stage = meta.stage.values
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    t = pd.to_datetime(am.set_index("cycle").timestamp).dt.tz_localize(None)
    files = cycle_files()
    clips = {p: lg_clip(p) for p in ANOM + NORM_LG}
    lines, rows = [], []

    def log(s=""):
        print(s, flush=True); lines.append(s)

    log(f"②-c 자기 기준선: 기기별 처음 {K}회 세탁으로 범위 학습, 임계값 = 기준 세탁 하나씩 빼기 점수 99.5 백분위")
    for mch in MACHINES:
        mk = (meta.machine == mch).values
        order = t.loc[np.unique(meta.cycle[mk])].sort_values().index
        base = set(order[:K])
        b = mk & meta.cycle.isin(base).values
        te = mk & ~meta.cycle.isin(base).values
        model = CalibModel().fit_cv(F[b], stage[b], meta.cycle.values[b])
        s = model.score(F[te], stage[te])
        per = " / ".join(f"{st} {np.mean(s[stage[te] == st] > 1) * 100:.1f}%" for st in STAGES)
        cyc = pd.Series(s > 1).groupby(meta.cycle.values[te]).mean()
        log(f"\n[{mch}] 기준 세탁 {len(base)}(창 {b.sum()}), 평가 세탁 {len(order) - K}(창 {te.sum()})")
        log(f"  A. 오탐: 창 {np.mean(s > 1) * 100:.1f}% ({per}); 세탁별 범위 밖 비율 중앙값 {cyc.median() * 100:.1f}%, "
            f"90% {cyc.quantile(.9) * 100:.1f}%, 최대 {cyc.max() * 100:.1f}%")
        # 시간에 따른 오탐(기준에서 멀어질수록 늘어나는지)
        tt = pd.Series(cyc.index.map(lambda c: list(order).index(c)), index=cyc.index)
        q = pd.qcut(tt, 3, labels=["초반", "중반", "후반"])
        log("     평가 기간 3등분 오탐: " + ", ".join(f"{k} {v * 100:.1f}%" for k, v in cyc.groupby(q, observed=True).mean().items()))
        for c, v in zip(meta.cycle.values[te], s):
            rows.append(dict(machine=mch, kind="normal", cycle=c, score=v))
        idx = np.concatenate([rng.choice(np.where(te & (stage == st))[0], N_MIX // 3, replace=False) for st in STAGES])
        basey = []
        for i in idx:
            r = meta.iloc[i]
            y, _ = sf.read(files[r.cycle][0], start=int(r.start) * SR, stop=(int(r.start) + WIN) * SR, dtype="float32")
            basey.append(y)
        res = {}
        for p, c in clips.items():
            for snr in SNRS:
                Fm = [feats(mfcc(y + np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(c ** 2)) + 1e-12) * 10 ** (snr / 20) * c))
                      for y in basey]
                sc = model.score(np.stack(Fm), stage[idx])
                res[(p, snr)] = np.mean(sc > 1)
                rows += [dict(machine=mch, kind=("anomaly" if p in ANOM else "lg_normal"), cycle=f"{p}|snr{snr}", score=v) for v in sc]
        for grp, names in [("B. LG 정상 작동음 A 8종(소음 문의형, 이름만 보고 이상음으로 잘못 분류했던 묶음)", ANOM), ("C. LG 정상 작동음 B 5종", NORM_LG)]:
            log(f"  {grp}: " + ", ".join(f"SNR {snr:+d} dB {np.mean([res[(p, snr)] for p in names]) * 100:.0f}%" for snr in SNRS))
        log("    소리별 (SNR 0 dB): " + ", ".join(f"{p.split('_', 1)[1][:10]} {res[(p, 0)] * 100:.0f}%" for p in ANOM + NORM_LG))
    pd.DataFrame(rows).to_csv(OUT / "step21_scores.csv", index=False, encoding="utf-8-sig")
    (OUT / "step21_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
