"""소리 판정 공통 모듈: 오디오 → ① 단계 → ②-c 평소와 다른 소리(자기 기준선) → ②-b 탈수 rpm.

- ① 단계: 3초 창 MFCC CNN (stage_cnn_noBWM.pt = KUBO·KUNFT로만 학습, becken에는 처음 보는 기기)
- ②-c: 그 기기의 처음 K회 세탁(+코스별 처음 KC회)으로 만든 단계별 정상 범위(step23b fit). 범위 밖 M창(3초×M) 이상 연속 → 사건
- ②-b: 배수 단계에서 회전음 기본주파수 추적(step10) → rpm, 기기 기준 rpm 단계와 비교(0.5% 넘게 느리면 '느림')
기준 모델은 outputs/judge_models/<기기>.pkl 로 캐시.
결과는 '정상 범위 / 평소와 다른 소리(미확인, 판단 보류)'다. 고장 종류나 고장 확정은 말하지 않는다.
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import pickle
import numpy as np, pandas as pd, torch, librosa
from common import OUT, SR, AUDIO_META
from cnn import MfccCNN, Norm
from step19_normal_range import feats, N_MFCC, NFFT, HOP
from step23a_dense_features import D
from step23b_course_baseline_events import fit, runs, K, KC
from step11_rpm_analysis import centers_from

STAGES = ["급수", "세탁", "배수"]
M_EVENT = 3
SLOW = 0.995
MD = OUT / "judge_models"


def stage_model():
    ck = torch.load(OUT / "stage_cnn_noBWM.pt", weights_only=False)
    m = MfccCNN(3); m.load_state_dict(ck["state"]); m.eval()
    n = Norm(); n.mu, n.sd = ck["mu"], ck["sd"]
    return m, n


def windows(y):
    """3초 창마다 (MFCC [40,130], 특징 80차원, 시작초)."""
    out = []
    for k in range(len(y) // (3 * SR)):
        w = y[k * 3 * SR:(k + 1) * 3 * SR]
        Mf = librosa.feature.mfcc(y=w, sr=SR, n_mfcc=N_MFCC, n_fft=NFFT, hop_length=HOP)
        out.append((Mf, feats(Mf), 3 * k))
    return out


class Judge:
    def __init__(self, machine):
        self.machine = machine
        MD.mkdir(exist_ok=True)
        f = MD / f"{machine}.pkl"
        if f.exists():
            self.__dict__.update(pickle.loads(f.read_bytes())); return
        am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
        am["t"] = pd.to_datetime(am.timestamp)
        am = am[(am.machine == machine) & am.cycle.map(lambda c: (D / f"{c}.npz").exists())].sort_values("t").set_index("cycle")
        self.base_cycles = list(am.index[:K])
        self.models = {"*": fit(self.base_cycles)}
        cb = am.groupby("program_name").head(KC)
        self.course_base = {p: list(g.index) for p, g in cb.groupby("program_name") if len(g) == KC}
        for p, cs in self.course_base.items():
            self.models[p] = fit(cs)
        pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
        pl = pl[pl.cycle.isin(self.base_cycles) & (pl.sharp >= 15) & (pl.end - pl.start >= 20) & (pl.rpm.between(300, 1600))]
        self.rpm_centers = centers_from(pl.rpm.values, tol=0.006, min_n=3) if len(pl) >= 3 else np.array([])
        self.judged_cycles = [c for c in am.index if c not in set(self.base_cycles) and c not in set(cb.index)]
        self.courses = am.program_name.to_dict()
        f.write_bytes(pickle.dumps({k: v for k, v in self.__dict__.items()}))

    def judge(self, y, course=None, stage=None, sm=None):
        """y: SR=11025 float 오디오. course: 코스 이름(있으면 코스별 기준), stage: 알면 단계 고정(없으면 ①로 추정)."""
        W = windows(y)
        if not W:
            return dict(error="3초보다 짧음")
        F = np.stack([w[1] for w in W]); S = np.array([w[2] for w in W])
        if stage is None:
            sm = sm or stage_model()
            with torch.no_grad():
                P = torch.softmax(sm[0](torch.from_numpy(sm[1](np.stack([w[0] for w in W])))), 1).numpy()
            st = P.argmax(1)
        else:
            st = np.full(len(W), STAGES.index(stage)); P = None
        mdl = self.models.get(course, self.models["*"]) if course else self.models["*"]
        sc = mdl.score(F.astype(np.float64), np.array(STAGES, dtype=object)[st])
        out = sc > 1
        rr = [r for r in runs(out, S, st) if r["n"] >= M_EVENT]
        res = dict(stage=STAGES[np.bincount(st, minlength=3).argmax()], stage_share=np.bincount(st, minlength=3) / len(st),
                   out_frac=out.mean(), longest_run_s=max([r["n"] for r in runs(out, S, st)] or [0]) * 3,
                   event=bool(rr), events=[(int(r["first"]), int(r["last"]) + 3, STAGES[r["st"]]) for r in rr],
                   baseline="코스별" if course and course in self.models else "기기", score_max=float(sc.max()))
        res.update(self.rpm(y) if res["stage"] == "배수" else {})
        return res

    def rpm(self, y):
        from step10_spin_rpm_audio import frame_track, plateaus
        if len(y) < 20 * SR or len(self.rpm_centers) == 0:
            return {}
        tr = frame_track(y.astype(np.float32), notch=True)
        if len(tr) == 0:
            return {}
        ps = [p for p in plateaus(tr, 0) if p["sharp"] >= 10]
        if not ps:
            return dict(rpm=None)
        hum = np.median([p["hum"] for p in ps])
        r = np.array([p["f0"] * 60 * 100.0 / hum for p in ps])
        r = r[(r < 1480) | (r > 1520)]
        if not len(r):
            return dict(rpm=None)
        near = np.abs(r[:, None] / self.rpm_centers[None] - 1)
        ok = near.min(1) < 0.03
        if not ok.any():
            return dict(rpm=float(np.median(r)), rpm_ratio=None)
        ratio = float(np.median(r[ok] / self.rpm_centers[near[ok].argmin(1)]))
        return dict(rpm=float(np.median(r[ok])), rpm_ratio=ratio, slow=ratio < SLOW)


def verdict(res):
    if "error" in res:
        return res["error"]
    s = "평소와 다른 소리(미확인 · 판단 보류)" if res["event"] else "정상 범위"
    if res.get("slow"):
        s += " + 탈수 느림"
    return s
