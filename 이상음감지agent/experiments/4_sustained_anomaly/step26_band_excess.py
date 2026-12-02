"""STEP 26. ②-c 특징 개선 시험: '대역별 추가 에너지' 점수 vs 기존 MFCC 마할라노비스(step25와 같은 클립).

새 특징(3초 창): 로그 멜 48대역 × (프레임 평균, 프레임 상위 5%) = 96차원.
  창마다 '대역 평균의 중앙값'을 빼 전체 음량(녹음 이득)을 제거 → 스펙트럼 모양만 남김.
점수: 단계별 기준(기기 처음 K회 세탁)의 대역별 중앙값·MAD로 로버스트 z → 양수(올라간 쪽)만, 상위 3개 평균.
  고장은 대체로 '소리가 더해지는' 형태라 올라간 대역만 본다.
임계값: 기준 세탁 7회로 맞추고 나머지 3회 점수의 99.5 백분위 (그 뒤 10회 전체로 다시 맞춤).
평가: step25와 같은 방식의 개발용 클립(정상 40 / 더미 고장 40, 기기별) + 정상 세탁 20회(세탁 단위 오탐).
      같은 클립·세탁에 기존 방식도 계산해 나란히 비교. 두 점수 결합(둘 중 큰 값)도 본다.
출력: outputs/step26_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf, torch, librosa
from common import OUT, SR, cycle_files, DATA, AUDIO_META
from fault_scenarios import make as make_s, mix
from raw_fault_scenarios import make as make_r
from step23b_course_baseline_events import load, runs
from sound_judge import Judge, stage_model, windows, STAGES
from make_blind_quiz import FAULTS
from step25_threshold_sweep import clip, L

N_MELS, HOP = 48, 256
FPW = int(3 * SR / HOP)
MS = [2, 3, 5]
N_CLIP, N_WASH = 40, 20
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
rng = np.random.default_rng(11)


def band_feats(y):
    """이어진 3초 창들 → [n, 96]."""
    Mm = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=N_MELS, fmin=40, fmax=5500))
    out = []
    for k in range(len(y) // (3 * SR)):
        w = Mm[:, int(k * 3 * SR / HOP):int(k * 3 * SR / HOP) + FPW]
        if w.shape[1] < FPW // 2:
            break
        mu, p95 = w.mean(1), np.percentile(w, 95, 1)
        ref = np.median(mu)
        out.append(np.r_[mu - ref, p95 - ref])
    return np.array(out)


def wash_band(c, seg):
    """세탁 전체의 3초 창 대역 특징 + 단계(센서) + 시작초. 600초 덩어리로 읽음."""
    flac = cycle_files()[c][0]
    F, S, ST = [], [], []
    for r in seg[seg.cycle == c].itertuples():
        st = {"급수": 0, "세탁": 1, "배수": 2, "탈수": 2}.get(r.stage)
        if st is None: continue
        for c0 in range(r.start, r.end - 3 + 1, 600):
            c1 = min(r.end, c0 + 600)
            y, _ = sf.read(flac, start=c0 * SR, stop=c1 * SR, dtype="float32")
            if len(y) < 3 * SR: continue
            f = band_feats(y)
            F.append(f); S += [c0 + 3 * k for k in range(len(f))]; ST += [st] * len(f)
    return np.concatenate(F), np.array(S), np.array(ST)


class BandModel:
    def fit(self, F, st):
        self.m = {}
        for s in range(3):
            Z = F[st == s]
            med = np.median(Z, 0); mad = 1.4826 * np.median(np.abs(Z - med), 0) + 0.3
            self.m[s] = (med, mad)
        return self

    def raw(self, F, st):
        out = np.zeros(len(F))
        for s in range(3):
            k = st == s
            if k.any():
                med, mad = self.m[s]
                z = np.clip((F[k] - med) / mad, 0, None)
                out[k] = np.sort(z, 1)[:, -3:].mean(1)
        return out

    def calibrate(self, F, st):
        self.th = {s: np.percentile(self.raw(F[st == s], st[st == s]), 99.5) for s in range(3)}

    def score(self, F, st):
        r = self.raw(F, st)
        return r / np.array([self.th[s] for s in st])


def event(sc, S, st, m):
    return any(r["n"] >= m for r in runs(sc > 1, S, st))


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    quiz = set(pd.read_csv(DATA / "blind_quiz" / "_정답_채점전에_열지_마세요.csv", encoding="utf-8-sig")["세탁"])
    seg = pd.read_csv(OUT / "segments.csv").sort_values(["cycle", "start"])
    pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= L + 4) & pl.rpm.between(350, 1480)]
    sm = stage_model()
    res = []
    for mch in MACHINES:
        J = Judge(mch)
        base = [wash_band(c, seg) for c in J.base_cycles]
        cat = lambda parts, i: np.concatenate([p[i] for p in parts])
        bm = BandModel().fit(cat(base[:7], 0), cat(base[:7], 2)); bm.calibrate(cat(base[7:], 0), cat(base[7:], 2))
        th = bm.th; bm.fit(cat(base, 0), cat(base, 2)); bm.th = th
        cyc = [c for c in J.judged_cycles if c not in quiz]
        mdl = lambda c: J.models.get(J.courses[c], J.models["*"])
        # 세탁 단위 오탐
        fw = {k: {m: [] for m in MS} for k in ["기존", "대역", "결합"]}
        for c in rng.permutation(cyc)[:N_WASH]:
            Fb, Sb, stb = wash_band(c, seg)
            Fo, So, sto = load(c)
            so = pd.Series(mdl(c).score(Fo.astype(np.float64), np.array(STAGES, dtype=object)[sto]), index=So)
            sb = bm.score(Fb, stb)
            sc = {"기존": (so.values, So, sto), "대역": (sb, Sb, stb),
                  "결합": (np.maximum(sb, so.reindex(Sb).fillna(0).values), Sb, stb)}
            for k, v in sc.items():
                for m in MS:
                    fw[k][m].append(event(*v, m))
        # 클립
        clips = []
        while len(clips) < 2 * N_CLIP:
            is_fault = len(clips) % 2 == 1
            stage = ["급수", "세탁", "배수", "탈수"][rng.integers(4)]
            c = cyc[rng.integers(len(cyc))]
            t = clip(c, stage, seg, pl)
            if t is None: continue
            t0, f_rot = t
            y, _ = sf.read(cycle_files()[c][0], start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
            if len(y) < L * SR: continue
            if is_fault:
                scn = FAULTS[stage][rng.integers(len(FAULTS[stage]))]
                y = mix(y, (make_s if scn[0] == "S" else make_r)(scn, len(y), SR, f_rot, rng), int(rng.choice([0, -6])))
            W = windows(y)
            with torch.no_grad():
                P = torch.softmax(sm[0](torch.from_numpy(sm[1](np.stack([w[0] for w in W])))), 1).numpy()
            stw = P.argmax(1); Sw = np.array([w[2] for w in W])
            so = mdl(c).score(np.stack([w[1] for w in W]).astype(np.float64), np.array(STAGES, dtype=object)[stw])
            Fb = band_feats(y)[:len(W)]
            sb = bm.score(Fb, stw[:len(Fb)])
            clips.append((is_fault, {"기존": (so, Sw, stw), "대역": (sb, Sw[:len(sb)], stw[:len(sb)]),
                                     "결합": (np.maximum(so[:len(sb)], sb), Sw[:len(sb)], stw[:len(sb)])}))
        log(f"\n[{mch}] 클립 정상 {N_CLIP} / 더미 고장 {N_CLIP}, 정상 세탁 {N_WASH}")
        for k in ["기존", "대역", "결합"]:
            for m in MS:
                det = np.mean([event(*d[k], m) for f, d in clips if f]); fpc = np.mean([event(*d[k], m) for f, d in clips if not f])
                res.append(dict(machine=mch, 방식=k, M=m, 탐지=det, 클립오탐=fpc, 세탁오탐=np.mean(fw[k][m])))
                log(f"  {k} M={m}({m * 3}초): 더미 고장 탐지 {det * 100:3.0f}% | 정상 클립 오탐 {fpc * 100:3.0f}% | 정상 세탁 중 사건 {np.mean(fw[k][m]) * 100:3.0f}%")
    R = pd.DataFrame(res)
    log("\n[정상기 3대 평균, %]")
    log(R.groupby(["방식", "M"])[["탐지", "클립오탐", "세탁오탐"]].mean().mul(100).round(0).to_string())
    (OUT / "step26_report.txt").write_text("\n".join(lines), encoding="utf-8")
