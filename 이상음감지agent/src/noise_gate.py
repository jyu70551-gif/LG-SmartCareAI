"""2단계: 생활 소음 판별기 (딥러닝, CRNN = CNN + GRU).

k-NN 판정기가 '평소와 다르다'고 한 10초 조각에 생활 소음(말소리·TV, 기침, 발소리, 문소리, 청소기 등)이
섞였는지 판단한다. 섞였으면 그 조각은 '판정 보류'로 돌리고 고장 카운트에 넣지 않는다.

입력 : 10초 조각의 프레임 멜 (Hann 2048 / hop 512 -> 215 프레임, 멜 128 -> 64칸으로 합침)
       채널 1 = 로그 멜을 세탁기 소리 평균·표준편차로 맞춘 값
       채널 2 = 로그 멜 - 그 조각 안의 칸별 중앙값 (10초 안에서 켜졌다 꺼지는 소리가 드러남)
출력 : 생활 소음이 섞였을 확률 (0~1)

학습 데이터 (고장 녹음은 쓰지 않는다)
  세탁기 소리 : LARCO becken 정상, 실내 25℃·32℃ 녹음 (27회). 16℃ 정상 30회는 파이프라인 시험용으로 남긴다.
  생활 소음   : ESC-50 의 집 안 소리 24종 (fold 1~3 학습, 4 검증, 5 시험)
                Mini LibriSpeech dev-clean-2 말소리 (TV·대화 대신, 화자 단위로 학습/검증/시험 나눔)
  만드는 법   : 세탁기 10초 + 소음 (세기: 300~3400Hz 기준 세탁기 대비 -10~+10dB, 10초 전체 또는 2~8초만)
                '소음 아님' 예시에는 세탁기 소리 자체를 바꾼 것(무작위 음색 변화, 좁은 봉우리, 전체 크기)도 넣는다
                -> 세탁기 소리가 변한 것(고장일 수 있음)은 소음으로 보지 않도록.
  기준값      : 검증용 '소음 없음' 조각의 98% 지점 (소음 없는 조각을 소음으로 볼 확률 약 2%)

사용법: python noise_gate.py prepare   (소음·세탁기 조각 특징 만들기, data/noise 필요)
        python noise_gate.py train     (학습·평가 -> outputs/model/noise_crnn.pt, outputs/results/noise_gate/)
"""
import sys
import time
import zlib

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from common import HOP, N_FFT, OUT, RESULT_DIR, ROOT, SR

NOISE_DATA = ROOT / "data" / "noise"
CACHE = OUT / "noise"
MODEL_PATH = OUT / "model" / "noise_crnn.pt"
RES = RESULT_DIR / "noise_gate"

SEG_FRAMES = 215            # 10초 = 10 * 11025 / 512 = 215.3 프레임
N_IN = 64                   # 멜 128칸을 2칸씩 합쳐 64칸
LEVEL_BAND = (300, 3400)    # 소음 세기를 잴 대역
HOUSEHOLD = ["dog", "cat", "crying_baby", "sneezing", "clapping", "breathing", "coughing", "footsteps",
             "laughing", "brushing_teeth", "snoring", "drinking_sipping", "door_wood_knock", "mouse_click",
             "keyboard_typing", "door_wood_creaks", "can_opening", "vacuum_cleaner", "clock_alarm",
             "clock_tick", "glass_breaking", "toilet_flush", "water_drops", "pouring_water"]


# ---------------------------------------------------------------- 프레임 특징 (실시간과 같은 계산)
def _mel_fb():
    from realtime import MEL_FB, WIN
    return MEL_FB, WIN


def frame_power(y):
    """소리 -> 프레임별 멜 파워 (n, 128). 프레임 k 는 k*HOP 에서 시작 (extract_features.py 와 같은 틀)."""
    MEL_FB, WIN = _mel_fb()
    y = np.asarray(y, np.float32)
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    n = (len(y) - N_FFT) // HOP + 1
    V = np.lib.stride_tricks.sliding_window_view(y, N_FFT)
    out = np.empty((n, MEL_FB.shape[0]), np.float32)
    for s in range(0, n, 8192):
        e = min(n, s + 8192)
        out[s:e] = (np.abs(np.fft.rfft(V[s * HOP:e * HOP:HOP][:e - s] * WIN, axis=1)) ** 2) @ MEL_FB.T
    return out


def pool64(P):
    """멜 파워 128칸 -> 64칸 (이웃 2칸 합)."""
    P = np.asarray(P, np.float32)
    return P.reshape(*P.shape[:-1], N_IN, 2).sum(-1)


def mel64_freqs():
    from realtime import MEL_F   # SmartCare 서버 안에서는 이름이 같은 다른 detector.py 가 있어 realtime 을 거친다
    return MEL_F.reshape(N_IN, 2).mean(1)


LEVEL_MASK = None


def level_mask():
    global LEVEL_MASK
    if LEVEL_MASK is None:
        f = mel64_freqs()
        LEVEL_MASK = (f >= LEVEL_BAND[0]) & (f < LEVEL_BAND[1])
    return LEVEL_MASK


def to_input(P64, stats):
    """프레임 멜 파워 (T, 64) -> 모델 입력 (2, T, 64)."""
    L = 10 * np.log10(np.asarray(P64, np.float32) + 1e-10)
    c1 = (L - stats["mean"]) / stats["std"]
    c2 = (L - np.median(L, axis=0, keepdims=True)) / 6.0
    return np.stack([c1, c2]).astype(np.float32)


def fit_len(P, T=SEG_FRAMES):
    """프레임 수를 T 로 맞춤 (자르거나 마지막 프레임 반복)."""
    if len(P) >= T:
        return P[:T]
    return np.concatenate([P, np.repeat(P[-1:], T - len(P), axis=0)])


# ---------------------------------------------------------------- 모델
def build_model():
    import torch.nn as nn

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            self.cnn = nn.Sequential(block(2, 16), block(16, 32), block(32, 64))     # (64, T/8, 8)
            self.proj = nn.Linear(64 * (N_IN // 8), 64)
            self.rnn = nn.GRU(64, 64, batch_first=True, bidirectional=True)
            self.head = nn.Linear(128, 1)

        def forward(self, x):                    # x: (B, 2, T, 64)
            h = self.cnn(x)                      # (B, 64, T', 8)
            h = h.permute(0, 2, 1, 3).flatten(2)  # (B, T', 512)
            h, _ = self.rnn(self.proj(h).relu())
            return self.head(h.max(1).values).squeeze(1)   # 로짓

    return CRNN()


class NoiseGate:
    """학습된 생활 소음 판별기. prob(프레임 멜 파워 (T,128)) -> 0~1."""

    def __init__(self, path=MODEL_PATH):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model()
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.stats, self.thr = ck["stats"], ck["thr"]
        self.torch = torch

    def prob(self, P128):
        return float(self.probs([P128])[0])

    def probs(self, list_P128):
        if not len(list_P128):
            return np.zeros(0)
        X = np.stack([to_input(fit_len(pool64(P)), self.stats) for P in list_P128])
        with self.torch.no_grad():
            return self.torch.sigmoid(self.model(self.torch.from_numpy(X))).numpy()

    def is_noise(self, P128):
        p = self.prob(P128)
        return p >= self.thr, p


# ---------------------------------------------------------------- 데이터 준비
def _load_audio(path):
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def prepare_noise():
    rows, clips = [], []
    meta = pd.read_csv(NOISE_DATA / "ESC-50-master" / "meta" / "esc50.csv")
    meta = meta[meta.category.isin(HOUSEHOLD)]
    for r in meta.itertuples():
        y = _load_audio(NOISE_DATA / "ESC-50-master" / "audio" / r.filename)
        clips.append(frame_power(y).astype(np.float32))          # 128칸 그대로 저장 (파이프라인 시험에도 씀)
        rows.append({"source": "ESC-50", "category": r.category,
                     "split": {5: "test", 4: "val"}.get(r.fold, "train")})
    spk_dirs = sorted((NOISE_DATA / "LibriSpeech" / "dev-clean-2").iterdir())
    n = len(spk_dirs)
    for i, d in enumerate(spk_dirs):
        split = "train" if i < int(n * 0.55) else ("val" if i < int(n * 0.7) else "test")
        for f in sorted(d.rglob("*.flac"))[:12]:          # 화자당 최대 12문장
            clips.append(frame_power(_load_audio(f)).astype(np.float32))
            rows.append({"source": "LibriSpeech", "category": "speech", "split": split})
    meta = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / "noise_clips.npz", clips=np.array(clips, dtype=object), allow_pickle=True)
    meta.to_csv(CACHE / "noise_clips.csv", index=False, encoding="utf-8-sig")
    print(meta.groupby(["source", "split"]).size())


def washer_windows(cycles, per_cycle, seed, phases_ok=None):
    """세탁 회차 목록에서 10초 조각을 뽑아 프레임 멜(64칸, 파워)로. 단계가 이어지는 10초만."""
    from common import FEAT_DIR, PHASES
    from dataset import load_index
    idx = load_index("all").set_index("cycle_id")
    rng = np.random.default_rng(seed)
    out, meta = [], []
    for cid in cycles:
        ph = np.array(PHASES, dtype=object)[np.load(FEAT_DIR / f"{cid}.npz")["phase"]]
        ok = [s for s in range(0, len(ph) - 10, 10) if ph[s] != "정지" and (ph[s:s + 10] == ph[s]).all()
              and (phases_ok is None or ph[s] in phases_ok)]
        pick = rng.choice(ok, size=min(per_cycle, len(ok)), replace=False)
        path = ROOT / idx.loc[cid, "audio_path"]
        for s in sorted(pick):
            y, _ = sf.read(str(path), start=s * SR, stop=(s + 10) * SR + N_FFT, dtype="float32")
            out.append(fit_len(pool64(frame_power(y))).astype(np.float32))
            meta.append({"cycle_id": cid, "start": int(s), "phase": ph[s]})
    return np.stack(out), pd.DataFrame(meta)


def prepare_washer():
    from dataset import load_index
    idx = load_index("all")
    train_pool = idx[(idx.label == 0) & (idx["실내온도"].isin([25, 32]))].cycle_id.values
    rng = np.random.default_rng(0)
    val_c = rng.choice(train_pool, 4, replace=False)
    tr_c = [c for c in train_pool if c not in set(val_c)]
    base = idx[(idx["실내온도"] == 16) & (idx["녹음설정"] == "A")]
    sets = {"train": (tr_c, 160), "val": (val_c, 80),
            "test_normal16": (base[base.label == 0].cycle_id.values, 30),     # 시험만 (학습 안 함)
            "test_faultA": (base[base.label == 1].cycle_id.values, 60)}       # 시험만 (학습 안 함)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (cyc, n) in sets.items():
        t0 = time.time()
        W, meta = washer_windows(cyc, n, seed=zlib.crc32(name.encode()))
        np.save(CACHE / f"washer_{name}.npy", W.astype(np.float32))
        meta.to_csv(CACHE / f"washer_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"{name}: 회차 {len(cyc)}, 조각 {len(W)} ({time.time() - t0:.0f}초)", flush=True)


def load_clips():
    """소음 클립 (프레임 멜 파워 128칸 목록), 정보표."""
    clips = np.load(CACHE / "noise_clips.npz", allow_pickle=True)["clips"]
    return list(clips), pd.read_csv(CACHE / "noise_clips.csv")


# ---------------------------------------------------------------- 섞기 (학습용)
def place_noise(T, clip, rng, mode):
    """소음 클립을 길이 T 프레임 안에 놓기 -> (T, 64) 파워. mode: full(10초 전체) / burst(2~8초)."""
    if mode == "full":
        start, dur = 0, T
    else:
        dur = int(rng.integers(43, 172))          # 2~8초
        start = int(rng.integers(0, T - dur + 1))
    reps = int(np.ceil(dur / len(clip))) + 1
    off = int(rng.integers(0, len(clip)))
    seg = np.tile(clip, (reps, 1))[off:off + dur]
    N = np.zeros((T, clip.shape[1]), np.float32)
    N[start:start + len(seg)] = seg
    return N


def noise_gain(washer_P, N, level_db):
    """소음이 켜진 프레임의 300~3400Hz 평균 파워가 세탁기(그 조각 중앙값)보다 level_db 가 되도록."""
    m = level_mask()
    on = N[:, m].sum(1) > 0
    if not on.any():
        return 0.0
    w = np.median(washer_P[:, m].sum(1))
    n = N[on][:, m].sum(1).mean()
    return w * 10 ** (level_db / 10) / max(n, 1e-20)


def machine_change(P, rng):
    """세탁기 소리 자체의 변화 (소음 아님): 무작위 음색(완만한 굴곡) / 좁은 봉우리 / 둘 다."""
    f = np.log(mel64_freqs())
    g = np.zeros(N_IN, np.float32)
    kind = rng.integers(0, 3)
    if kind in (0, 2):
        for _ in range(int(rng.integers(1, 4))):
            c, w, a = rng.uniform(f[2], f[-2]), rng.uniform(0.2, 0.8), rng.uniform(-8, 8)
            g += a * np.exp(-0.5 * ((f - c) / w) ** 2)
    if kind in (1, 2):
        g[int(rng.integers(4, N_IN - 2))] += rng.uniform(3, 15)
    return P * 10 ** (g / 10)


def make_example(W, clips, rng):
    """세탁기 조각 하나 + (반은) 소음 -> (파워, 라벨)."""
    P = W.copy()
    if rng.random() < 0.5:
        P = machine_change(P, rng)
    y = 0
    if rng.random() < 0.5:
        clip = clips[int(rng.integers(0, len(clips)))]
        N = place_noise(len(P), clip, rng, "full" if rng.random() < 0.4 else "burst")
        P = P + noise_gain(P, N, rng.uniform(-10, 10)) * N
        y = 1
    if rng.random() < 0.3:
        P = P * 10 ** (rng.uniform(-6, 6) / 10)       # 전체 크기
    return P, y


# ---------------------------------------------------------------- 학습·평가
def train():
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(8)
    torch.manual_seed(0)
    t0 = time.time()
    clips, cmeta = load_clips()
    sp = {s: [pool64(clips[i]) for i in np.flatnonzero(cmeta.split == s)] for s in ("train", "val", "test")}
    Wtr, Wva = np.load(CACHE / "washer_train.npy"), np.load(CACHE / "washer_val.npy")
    L = 10 * np.log10(Wtr + 1e-10)
    stats = {"mean": L.mean((0, 1)).astype(np.float32), "std": (L.std((0, 1)) + 1e-3).astype(np.float32)}

    def batch_set(W, cl, n, seed):
        rng = np.random.default_rng(seed)
        X, Y = [], []
        for _ in range(n):
            P, y = make_example(W[int(rng.integers(0, len(W)))], cl, rng)
            X.append(to_input(P, stats))
            Y.append(y)
        return np.stack(X), np.array(Y, np.float32)

    Xva, Yva = batch_set(Wva, sp["val"], 1500, 999)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    best, best_state = -1, None
    for ep in range(14):
        X, Y = batch_set(Wtr, sp["train"], 6000, ep)
        model.train()
        perm = np.random.default_rng(ep).permutation(len(X))
        for b in range(0, len(X), 64):
            i = perm[b:b + 64]
            opt.zero_grad()
            loss = lossf(model(torch.from_numpy(X[i])), torch.from_numpy(Y[i]))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.from_numpy(Xva))).numpy()
        auc = roc_auc_score(Yva, pv)
        print(f"  epoch {ep + 1:2d}: 검증 AUC {auc:.4f}  ({time.time() - t0:.0f}초)", flush=True)
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(torch.from_numpy(Xva))).numpy()
    thr = float(np.percentile(pv[Yva == 0], 98))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "stats": stats, "thr": thr,
                "info": {"val_auc": best, "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
                         "data": "washer: LARCO becken 정상 25/32℃, noise: ESC-50 집 안 소리 24종 + Mini LibriSpeech"}},
               MODEL_PATH)
    print(f"저장: {MODEL_PATH} (검증 AUC {best:.4f}, 기준값 {thr:.3f})")
    evaluate(sp["test"], cmeta[cmeta.split == "test"].reset_index(drop=True))


def evaluate(test_clips, test_meta):
    """시험: 학습에 안 쓴 16℃ 정상 조각 + 학습에 안 쓴 소음 클립. 고장 A 조각은 '소음 아님'이어야 한다."""
    from sklearn.metrics import roc_auc_score
    gate = NoiseGate()
    rng = np.random.default_rng(7)
    Wn, Wf = np.load(CACHE / "washer_test_normal16.npy"), np.load(CACHE / "washer_test_faultA.npy")

    def probs(Ps):
        out = []
        for b in range(0, len(Ps), 256):
            X = np.stack([to_input(P, gate.stats) for P in Ps[b:b + 256]])
            with gate.torch.no_grad():
                out.append(gate.torch.sigmoid(gate.model(gate.torch.from_numpy(X))).numpy())
        return np.concatenate(out)

    lines = [f"생활 소음 판별기 시험 (기준값 {gate.thr:.3f} = 검증 '소음 없음'의 98% 지점)", ""]
    p_clean = probs(list(Wn))
    p_fault = probs(list(Wf))
    lines.append(f"[소음 없음] 16℃ 정상 조각 {len(Wn)}개: 소음으로 잘못 본 비율 {np.mean(p_clean >= gate.thr) * 100:.1f}%")
    lines.append(f"[소음 없음] 고장 A 조각 {len(Wf)}개 (학습에 안 씀): 소음으로 잘못 본 비율 {np.mean(p_fault >= gate.thr) * 100:.1f}%")
    # 세탁기 소리를 시험 케이스 방식으로 바꾼 것 (학습 때의 변화와 다른 모양)
    from realtime import MEL_F   # SmartCare 서버 안에서는 이름이 같은 다른 detector.py 가 있어 realtime 을 거친다
    f64 = mel64_freqs()
    for name, lo, hi, db in [("베어링 흉내 200~2000Hz +6dB", 200, 2000, 6), ("충격음 흉내 1000~5500Hz +6dB", 1000, 5500, 6),
                             ("배수 펌프 흉내 100~300Hz +6dB", 100, 300, 6)]:
        b = (f64 >= lo) & (f64 < hi)
        Ps = []
        for W in Wn:
            P = W.copy()
            ref = np.median(P[:, b], axis=0)
            P[:, b] += ref * (10 ** (db / 10) - 1)
            Ps.append(P)
        lines.append(f"[소음 없음] 정상 + {name}: 소음으로 잘못 본 비율 {np.mean(probs(Ps) >= gate.thr) * 100:.1f}%")
    # 끊겼다 났다 (20초 켜짐/40초 꺼짐 -> 10초 안에서는 일부만 켜짐)
    b = (f64 >= 200) & (f64 < 2000)
    Ps = []
    for W in Wn:
        P, s = W.copy(), int(rng.integers(0, 150))
        P[s:s + 65, b] += np.median(W[:, b], axis=0) * (10 ** 0.6 - 1)
        Ps.append(P)
    lines.append(f"[소음 없음] 정상 + 베어링 흉내 +6dB 3초만 켜짐: 소음으로 잘못 본 비율 {np.mean(probs(Ps) >= gate.thr) * 100:.1f}%")
    lines.append("")
    rows = []
    for lv in (-10, -5, 0, 5):
        for mode in ("full", "burst"):
            Ps, cats = [], []
            for i in range(len(Wn)):
                j = int(rng.integers(0, len(test_clips)))
                N = place_noise(SEG_FRAMES, test_clips[j], rng, mode)
                Ps.append(Wn[i] + noise_gain(Wn[i], N, lv) * N)
                cats.append(test_meta.category[j])
            p = probs(Ps)
            det = p >= gate.thr
            yy = np.r_[np.zeros(len(p_clean)), np.ones(len(p))]
            rows.append({"세기": lv, "방식": mode, "잡은 비율%": det.mean() * 100,
                         "AUC": roc_auc_score(yy, np.r_[p_clean, p]),
                         "말소리 잡은%": det[np.array(cats) == "speech"].mean() * 100,
                         "집 안 소리 잡은%": det[np.array(cats) != "speech"].mean() * 100})
    df = pd.DataFrame(rows)
    lines.append("[소음 있음] 16℃ 정상 조각 + 학습에 안 쓴 소음 클립 (세기 = 300~3400Hz 기준 세탁기 대비 dB, full=10초 전체, burst=2~8초)")
    lines.append(df.round(3).to_string(index=False))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare_noise()
        prepare_washer()
    elif cmd == "train":
        train()
    elif cmd == "eval":
        cl, cm = load_clips()
        evaluate([pool64(cl[i]) for i in np.flatnonzero(cm.split == "test")], cm[cm.split == "test"].reset_index(drop=True))
    else:
        print(__doc__)
