"""STEP 28. ②-c 개선: 프레임 오토인코더(짧은 소리용) vs 기존 MFCC 분포 — step26과 같은 클립·세탁으로 비교.

입력: 로그멜 64대역(40~5500 Hz, hop 256 ≈ 23 ms), 연속 5프레임(≈0.1초) = 320차원, 묶음 평균을 빼 음량 제거.
모델: 기기·단계(급수/세탁/배수)별 MLP 오토인코더 320-128-128-8-128-128-320 (DCASE 기준 구조), 정상만 학습.
  학습 = 기준 세탁 처음 7회, 임계값 = 나머지 3회 창 점수의 99.5 백분위.
창 점수: 3초 창(129프레임) 안 프레임 복원 오차의 상위 5% 평균 → 짧은 충격도 창 점수에 남는다.
사건: 범위 밖 창 M개 연속 (step26과 같음).
평가: step26과 같은 시드로 같은 개발용 클립(정상 40 / 더미 고장 40, 기기별) + 같은 정상 세탁 20회.
      기존 방식은 step26 출력과 같은 계산. 비교는 세탁 단위 오탐이 비슷한 지점에서의 탐지율로.
출력: outputs/step28_report.txt, outputs/ae_models/<기기>.pt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn, librosa
from common import OUT, SR, cycle_files, DATA
from fault_scenarios import make as make_s, mix
from raw_fault_scenarios import make as make_r
from step23b_course_baseline_events import load, runs
from sound_judge import Judge, stage_model, windows, STAGES
from make_blind_quiz import FAULTS
from step25_threshold_sweep import clip, L

torch.set_num_threads(8)
N_MELS, HOP, CTX = 64, 256, 5
FPW = int(3 * SR / HOP)
MS = [1, 2, 3, 5]
N_CLIP, N_WASH = 40, 20
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
STG = {"급수": 0, "세탁": 1, "배수": 2, "탈수": 2}
AE_DIR = OUT / "ae_models"


def logmel(y):
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=N_MELS, fmin=40, fmax=5500))
    return M.T.astype(np.float32)                       # [프레임, 64]


def contexts(Mt):
    n = len(Mt) - CTX + 1
    if n <= 0:
        return np.zeros((0, N_MELS * CTX), np.float32)
    X = np.stack([Mt[i:i + n] for i in range(CTX)], 1).reshape(n, -1)
    return X - X.mean(1, keepdims=True)


def wash_windows(c, seg, keep=1.0, rng=None):
    """세탁 → [(단계, 시작초, 컨텍스트 [~125,320])]. keep<1 이면 창 일부만."""
    flac = cycle_files()[c][0]; out = []
    for r in seg[seg.cycle == c].itertuples():
        st = STG.get(r.stage)
        if st is None: continue
        for c0 in range(r.start, r.end - 3 + 1, 600):
            c1 = min(r.end, c0 + 600)
            y, _ = sf.read(flac, start=c0 * SR, stop=c1 * SR, dtype="float32")
            if len(y) < 3 * SR: continue
            Mt = logmel(y)
            for k in range(len(y) // (3 * SR)):
                if keep < 1 and rng.random() > keep: continue
                f0 = int(k * 3 * SR / HOP)
                X = contexts(Mt[f0:f0 + FPW])
                if len(X) > 20:
                    out.append((st, c0 + 3 * k, X))
    return out


class AE(nn.Module):
    def __init__(self, d=N_MELS * CTX):
        super().__init__()
        h = lambda i, o: [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU()]
        self.net = nn.Sequential(*h(d, 128), *h(128, 128), *h(128, 8), *h(8, 128), *h(128, 128), nn.Linear(128, d))

    def forward(self, x):
        return self.net(x)


def train_ae(X, epochs=15, bs=512, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    Xn = torch.from_numpy((X - mu) / sd)
    m = AE(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(epochs):
        m.train(); idx = torch.randperm(len(Xn))
        for i in range(0, len(Xn), bs):
            b = Xn[idx[i:i + bs]]
            loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m, mu, sd


@torch.no_grad()
def win_score(model, X):
    m, mu, sd = model
    Xn = torch.from_numpy((X - mu) / sd)
    e = ((m(Xn) - Xn) ** 2).mean(1).numpy()
    k = max(1, int(len(e) * 0.05))
    return float(np.sort(e)[-k:].mean())


class FrameAE:
    def __init__(self, train_ws, cal_ws):
        self.models, self.th = {}, {}
        for s in range(3):
            X = np.concatenate([w[2] for w in train_ws if w[0] == s])
            if len(X) > 300000:
                X = X[np.random.default_rng(0).choice(len(X), 300000, replace=False)]
            self.models[s] = train_ae(X)
            cal = [win_score(self.models[s], w[2]) for w in cal_ws if w[0] == s]
            self.th[s] = np.percentile(cal, 99.5)

    def score(self, ws):
        return np.array([win_score(self.models[s], X) / self.th[s] for s, _, X in ws])


def event(sc, S, st, m):
    return any(r["n"] >= m for r in runs(sc > 1, np.asarray(S), np.asarray(st)))


if __name__ == "__main__":
    AE_DIR.mkdir(exist_ok=True)
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    rng = np.random.default_rng(11)                        # step26과 같은 시드·같은 순서로 세탁·클립을 뽑는다
    quiz = set(pd.read_csv(DATA / "blind_quiz" / "_정답_채점전에_열지_마세요.csv", encoding="utf-8-sig")["세탁"])
    seg = pd.read_csv(OUT / "segments.csv").sort_values(["cycle", "start"])
    pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= L + 4) & pl.rpm.between(350, 1480)]
    sm = stage_model()
    res = []
    for mch in MACHINES:
        J = Judge(mch)
        srng = np.random.default_rng(hash(mch) % 2 ** 32)
        tr = sum([wash_windows(c, seg, keep=0.3, rng=srng) for c in J.base_cycles[:7]], [])
        cal = sum([wash_windows(c, seg) for c in J.base_cycles[7:]], [])
        fae = FrameAE(tr, cal)
        torch.save({s: fae.models[s][0].state_dict() for s in range(3)}, AE_DIR / f"{mch}.pt")
        log(f"[{mch}] 오토인코더 학습 창 {len(tr)}, 임계값 창 {len(cal)}")
        cyc = [c for c in J.judged_cycles if c not in quiz]
        mdl = lambda c: J.models.get(J.courses[c], J.models["*"])
        fw = {k: {m: [] for m in MS} for k in ["기존", "AE", "결합"]}
        for c in rng.permutation(cyc)[:N_WASH]:
            ws = wash_windows(c, seg)
            sa = fae.score(ws); Sa = [w[1] for w in ws]; sta = [w[0] for w in ws]
            Fo, So, sto = load(c)
            so = pd.Series(mdl(c).score(Fo.astype(np.float64), np.array(STAGES, dtype=object)[sto]), index=So)
            comb = np.maximum(sa, so.reindex(Sa).fillna(0).values)
            for k, v in {"기존": (so.values, So, sto), "AE": (sa, Sa, sta), "결합": (comb, Sa, sta)}.items():
                for m in MS:
                    fw[k][m].append(event(*v, m))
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
            Mt = logmel(y)
            ws = [(stw[k], Sw[k], contexts(Mt[int(k * 3 * SR / HOP):int(k * 3 * SR / HOP) + FPW])) for k in range(len(W))]
            ws = [w for w in ws if len(w[2]) > 20]
            sa = fae.score(ws); n = len(sa)
            clips.append((is_fault, {"기존": (so, Sw, stw), "AE": (sa, Sw[:n], stw[:n]), "결합": (np.maximum(so[:n], sa), Sw[:n], stw[:n])}))
        for k in ["기존", "AE", "결합"]:
            for m in MS:
                det = np.mean([event(*d[k], m) for f, d in clips if f]); fpc = np.mean([event(*d[k], m) for f, d in clips if not f])
                res.append(dict(machine=mch, 방식=k, M=m, 탐지=det, 클립오탐=fpc, 세탁오탐=np.mean(fw[k][m])))
                log(f"  {k} M={m}({m * 3}초): 더미 고장 탐지 {det * 100:3.0f}% | 정상 클립 오탐 {fpc * 100:3.0f}% | 정상 세탁 중 사건 {np.mean(fw[k][m]) * 100:3.0f}%")
    R = pd.DataFrame(res); R.to_csv(OUT / "step28_grid.csv", index=False)
    log("\n[정상기 3대 평균, %]")
    log(R.groupby(["방식", "M"])[["탐지", "클립오탐", "세탁오탐"]].mean().mul(100).round(0).to_string())
    (OUT / "step28_report.txt").write_text("\n".join(lines), encoding="utf-8")
