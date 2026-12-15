"""
[프로토콜 16 — 결과 보기 전 고정] 조용민 님 검출기 후보를 LARCO 처음 보는 기종에서 비교
- 검출기 3종(가중치는 받은 그대로, 학습 없음):
  CRNN = 서버 assets/best.pt (프로토콜 7·14 결과 재사용)
  PANNS = panns_transfer/temporal_conv_v1/context/20261209 (용민 님 selection.json의 주 후보) + 공식 Cnn14_16k
  TEMPORAL = temporal_stage_no_lg_squeak_v1/spectral (NOTE-18 최신 후보, 회차마다 이력 새로 시작, 연속 10초 창)
- 오경보: 정상기 159회 전체, 10초 창(프로토콜 7과 같은 자르기·16kHz 변환). 이상 6종 이벤트가 있는 창 비율, 회차 평균.
- 놓침: 프로토콜 15와 같은 삽입(시드 5000 + 회차 번호, 같은 합성 순서) → 같은 섞인 소리를 각 검출기에 넣음.
  TEMPORAL은 삽입 창 앞의 원 녹음 5개 창으로 이력을 만든 뒤 섞인 창을 넣음.
- 거름: none / H(프로토콜 15, 실시간 CE 10초 지연, 평가 A 예측).
- 판단(거름 none 기준, 후보−CRNN, 회차 부트스트랩): 오경보 차이 CI 상한 < 0 그리고 재현율 차이 CI 하한 > -0.05 이면 'LARCO에서 CRNN보다 나음'.
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate2 as G2  # noqa: E402

Y = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "yongmin_larco_eval", "larco_eval")
SRV = G2.SRV
OUTD = os.path.join(HERE, "det16")
NAMES = ["PANNS", "TEMPORAL"]
_det = {}


def get(name):
    import torch
    torch.set_num_threads(1)
    if name not in _det:
        sys.path.insert(0, SRV)
        if name == "PANNS":
            from panns_event import PannsDetector
            _det[name] = PannsDetector(os.path.join(Y, "panns_transfer", "pretrained", "Cnn14_16k_mAP=0.438.pth"),
                                       os.path.join(Y, "panns_transfer", "temporal_conv_v1", "context", "20261209"))
        else:
            from temporal_stage import TemporalStageDetector
            sp = os.path.join(Y, "temporal_stage_no_lg_squeak_v1", "spectral")
            _det[name] = TemporalStageDetector(os.path.join(sp, "encoder_assets"), sp)
    return _det[name]


def to_pcm(y16):
    return (np.clip(y16, -1, 1) * 32767).astype("<i2").tobytes()


def read16(f, sr, start_s):
    import torch
    import torchaudio
    f.seek(int(start_s) * sr)
    x = f.read(10 * sr, dtype="float32")
    if len(x) < 10 * sr:
        return None
    return torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()[:160000]


def detect(name, pcm, history):
    d = get(name)
    if name == "PANNS":
        return d.detect(pcm), None
    r, h = d.detect_with_history(pcm, history)
    return r["events"], h


def fa_job(args):
    name, cid, path = args
    o = os.path.join(OUTD, name, cid + ".json")
    if os.path.exists(o):
        return cid
    import torch
    import torchaudio
    ev, k, hist = [], 0, None
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        while True:
            y = f.read(10 * sr, dtype="float32")
            if len(y) < 10 * sr:
                break
            y = torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000]
            es, hist = detect(name, to_pcm(y), hist)
            for e in es:
                ev.append([k * 10, e["label"], float(e["onset"]), float(e["offset"]), bool(e["normal"])])
            k += 1
    json.dump({"windows": k, "events": ev}, open(o, "w"))
    return cid


def pos_job(args):
    """gate2.worker와 같은 난수 순서로 같은 섞인 소리를 만들고 두 후보 검출기에 넣음."""
    cid, path, ysens, ph, seed = args
    import torch
    import torchaudio
    sys.path.insert(0, G2.SYN)
    import synth_v5 as S
    rng = np.random.default_rng(seed)
    sr = sf.info(path).samplerate
    out = []
    with sf.SoundFile(path) as f:
        for typ in G2.TYPES6:
            starts, ok, sp = G2.candidates(ysens, ph, typ)
            if not starts:
                continue
            for s in rng.choice(starts, size=min(2, len(starts)), replace=False):
                f.seek(int(s) * sr)
                x = f.read(10 * sr, dtype="float32")
                if len(x) < 10 * sr:
                    continue
                clean = torchaudio.functional.resample(torch.from_numpy(x), sr, S.SR).numpy().astype(np.float64)[:10 * S.SR]
                m = np.repeat(ok[s:s + 10], S.SR)[:len(clean)]
                cfg = S.TYPES[typ]
                kw = {}
                if cfg.get("rate_fn"):
                    state = "탈수" if ysens[s] == 5 else "세탁"
                    kw["rate"] = cfg["rate_fn"](state, float(sp[s]), rng)
                rot = S.rotation_core(m) if cfg.get("rot") else m
                if cfg.get("rot") and rot.sum() < 1.5 * S.SR:
                    continue
                fz, mk = cfg["gen"](len(clean), rng, rot, **kw)
                if cfg.get("rot"):
                    fz = fz * m
                    mk = mk & m
                if not mk.any():
                    continue
                rise = float(rng.uniform(*cfg["rise"]))
                y = S.mix_rise(clean, clean.copy(), fz, mk, cfg["band"], rise, rng)
                ivs = S.intervals(mk, cfg["gap"])
                y = y / max(1.0, np.abs(y).max() / 0.98)
                y16 = torchaudio.functional.resample(torch.from_numpy(y.astype(np.float32)), S.SR, 16000).numpy()[:160000]
                rec = dict(cid=cid, type=typ, start=int(s), rise=rise, ivs=ivs)
                for name in NAMES:
                    hist = None
                    if name == "TEMPORAL":
                        for ps in range(max(0, int(s) - 50), int(s), 10):
                            yy = read16(f, sr, ps)
                            if yy is not None:
                                _, hist = detect(name, to_pcm(yy), hist)
                    evs, _ = detect(name, to_pcm(y16), hist)
                    rec[name] = [(e["onset"], e["offset"]) for e in evs if e["label"] == typ
                                 and any(e["onset"] < off + 0.5 and e["offset"] > on - 0.5 for on, off in ivs)]
                out.append(rec)
    return out


if __name__ == "__main__":
    from seg_larco_tcn import macro_labels
    for n in NAMES:
        os.makedirs(os.path.join(OUTD, n), exist_ok=True)
    feats = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal = sorted(c for c in feats if "flt" not in c)
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    pos_file = os.path.join(OUTD, "positives.json")
    with Pool(7) as p:
        if not os.path.exists(pos_file):
            jobs = []
            for i, c in enumerate(normal):
                ph = np.load(feats[c])["ph"].astype(int)
                jobs.append((c, paths[c], macro_labels(ph), ph, 1000 + i + 5000))
            pos = []
            for k, r in enumerate(p.imap_unordered(pos_job, jobs), 1):
                pos.extend(r)
                if k % 20 == 0:
                    print("삽입", k, flush=True)
            json.dump(pos, open(pos_file, "w"), ensure_ascii=False)
        jobs = [(n, c, paths[c]) for n in ["TEMPORAL", "PANNS"] for c in normal]
        for k, r in enumerate(p.imap_unordered(fa_job, jobs), 1):
            if k % 20 == 0:
                print("오경보", k, len(jobs), flush=True)
    # ---- 집계 ----
    pos = json.load(open(pos_file))
    base = {(q["cid"], q["type"], q["start"]): q for q in json.load(open(os.path.join(HERE, "gate2_positives_seed5000.json")))}
    assert all((q["cid"], q["type"], q["start"]) in base for q in pos), "삽입 재현 실패"
    for q in pos:
        q["CRNN"] = base[(q["cid"], q["type"], q["start"])]["hits"]
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    evdir = {"CRNN": os.path.join(HERE, "events"), "PANNS": os.path.join(OUTD, "PANNS"), "TEMPORAL": os.path.join(OUTD, "TEMPORAL")}
    DETS = ["CRNN", "PANNS", "TEMPORAL"]
    fa, rec, rect, lab = {}, {}, {}, {}
    for dn in DETS:
        for gv in ("none", "H"):
            fa[(dn, gv)] = {}
            for c in normal:
                d = json.load(open(os.path.join(evdir[dn], c + ".json")))
                fl = set()
                for s, l, on, off, nrm in d["events"]:
                    if not nrm and G2.keep(l, s + on, s + off, gv, *ctx[c]):
                        fl.add(s)
                        if gv == "none":
                            lab.setdefault(dn, {}).setdefault(l, 0)
                            lab[dn][l] += 1
                fa[(dn, gv)][c] = len(fl) / max(1, d["windows"])
            rec[(dn, gv)] = {}
            rect[(dn, gv)] = {t: [] for t in G2.TYPES6}
            for q in pos:
                okk = any(G2.keep(q["type"], q["start"] + on, q["start"] + off, gv, *ctx[q["cid"]]) for on, off in q[dn])
                rec[(dn, gv)].setdefault(q["cid"], []).append(okk)
                rect[(dn, gv)][q["type"]].append(okk)
    cs = sorted(rec[("CRNN", "none")])
    res = {"삽입_수": len(pos)}
    for dn in DETS:
        for gv in ("none", "H"):
            res[f"{dn}+{gv}"] = dict(오경보율=round(float(np.mean(list(fa[(dn, gv)].values()))), 4),
                                    재현율=round(float(np.mean([x for c in cs for x in rec[(dn, gv)][c]])), 4),
                                    종류별_재현율={t: round(float(np.mean(v)), 3) for t, v in rect[(dn, gv)].items() if v})
        res[f"{dn}_정상기_이상음종류"] = lab.get(dn, {})
    for dn in ["PANNS", "TEMPORAL"]:
        for gv in ("none", "H"):
            res[f"{dn}-CRNN 오경보 ({gv})"] = G2.boot_mean([fa[(dn, gv)][c] - fa[("CRNN", gv)][c] for c in normal])
            diffs = np.array([[sum(rec[(dn, gv)][c]) - sum(rec[("CRNN", gv)][c]), len(rec[(dn, gv)][c])] for c in cs], float)
            bs = []
            for i in range(2000):
                ix = np.random.RandomState(i).randint(0, len(cs), len(cs))
                bs.append(diffs[ix, 0].sum() / diffs[ix, 1].sum())
            res[f"{dn}-CRNN 재현율 ({gv})"] = [round(float(diffs[:, 0].sum() / diffs[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
        res[f"{dn}_LARCO에서_더나음"] = bool(res[f"{dn}-CRNN 오경보 (none)"][1][1] < 0 and res[f"{dn}-CRNN 재현율 (none)"][1][0] > -0.05)
    json.dump(res, open(os.path.join(HERE, "det16_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
