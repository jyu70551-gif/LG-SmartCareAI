"""
[프로토콜 14 — 결과 보기 전 고정] 실시간 단계(CE, 10초 지연)로 이상음 거르기: 오경보와 놓침
- 단계 출처: none / oracle(센서 큰 단계) / CE 10초 지연(pred13, 평가 A=처음 보는 기종이 주, B는 보고)
- 거름 방식:
  act10 = GATE-01(급수음→급수, 쏠림·덜덜·동전·베어링→탈수, 마찰음→세탁·헹굼·탈수), 이벤트 ±10초에 허용 동작
  act30 = 같은 규칙, ±30초
  period = 큰 기간으로: 급수음→세탁·헹굼 기간, 쏠림·덜덜·동전·베어링→헹굼 기간·최종 탈수, 마찰음→항상, ±10초
  oracle = act10 규칙을 센서 정답 단계로
- 오경보: 정상기 159회 원 녹음의 검출 이벤트(events/, 프로토콜 7)를 거른 뒤 '인정 이상음이 있는 10초 구간' 비율, 회차 평균.
- 놓침: 정상기 159회에 용민 님 합성기(SED v3 synth_v5)로 이상음 6종을 넣음. 회차·종류마다 조건 맞는 10초 구간 최대 2개(시드 0).
  넣는 조건(센서 정답): 급수음 = 급수 ≥ 6초 / 쏠림 = 탈수 시작 60초 이내 / 덜덜·동전 = 탈수 / 베어링 = 탈수 60초 이후 / 마찰음 = 회전 또는 탈수.
  세기는 합성기 범위에서 균등 추출. 검출 = 같은 종류 이벤트가 넣은 구간(±0.5초)과 겹침. 재현율 = 검출되고 거름을 통과한 비율.
  단계 추정은 원 녹음 기준(10초 삽입이 단계 추정을 바꾸는 효과는 무시, 한계로 기록).
- 선택 규칙(평가 A): {act10, act30, period} 중 (재현율 차이 vs none) 회차 부트스트랩 CI 하한 > -0.05 인 것 가운데 오경보 최저. 없으면 none.
[프로토콜 15 추가 — 프로토콜 14 결과를 본 뒤 정함, 새 삽입으로 확인]
- 프로토콜 14에서 어떤 방식도 선택 규칙을 넘지 못함(period 재현율 차이 CI 하한 -0.056). 손실이 쏠림음(탈수 시작 경계)에 몰림.
- 새 규칙 H(사후 설계): 급수음→세탁·헹굼 기간 / 덜덜·동전·베어링→헹굼 기간·최종 탈수 / 쏠림·마찰음→거르지 않음, ±10초.
- 사후 설계라 놓침은 새 시드(GATE2_SEED_OFFSET=5000)로 새로 넣은 이상음으로만 판단. 오경보 데이터는 같음(한계).
- 채택: 평가 A에서 (H-none) 재현율 CI 하한 > -0.05.
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LARCO")
SYN = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LG_audio_data", "10초_라벨링_결과", "SED_합성데이터셋_v3", "meta")
SRV = os.environ.get("SMARTCARE_SERVER", os.path.join(HERE, "..", "..", "..", "..", "smartcare_server"))
TYPES6 = ["inlet_hiss", "unbalance_knock", "rattle_buzz", "coin_hits", "bearing_wear", "snag_squeal"]
ACT_ALLOWED = {"inlet_hiss": {0}, "unbalance_knock": {5}, "rattle_buzz": {5}, "coin_hits": {5}, "bearing_wear": {5}, "snag_squeal": {2, 3, 5}}
PER_ALLOWED = {"inlet_hiss": {0, 1}, "unbalance_knock": {1, 2}, "rattle_buzz": {1, 2}, "coin_hits": {1, 2}, "bearing_wear": {1, 2}, "snag_squeal": {0, 1, 2}}
VARIANTS = ["none", "oracle", "act10", "act30", "period", "H"]
H_ALLOWED = {"inlet_hiss": {0, 1}, "rattle_buzz": {1, 2}, "coin_hits": {1, 2}, "bearing_wear": {1, 2}}


def period(y):
    sys.path.insert(0, HERE)
    import seg_larco as L
    p = np.zeros(len(y), int)
    spins = [(s, e) for t, s, e in L.runs(y) if t == 5 and e - s >= 30]
    if spins:
        p[spins[0][0]:] = 1
        p[spins[-1][0]:] = 2
    return p


def allowed_in(ctx, allowed, on, off, margin):
    a, b = max(0, int(on) - margin), min(len(ctx), int(np.ceil(off)) + margin + 1)
    return bool(np.isin(ctx[a:b], list(allowed)).any())


def keep(label, on, off, var, gt, ce, cep):
    if label not in ACT_ALLOWED:
        return False
    if var == "none":
        return True
    if var == "oracle":
        return allowed_in(gt, ACT_ALLOWED[label], on, off, 10)
    if var == "act10":
        return allowed_in(ce, ACT_ALLOWED[label], on, off, 10)
    if var == "act30":
        return allowed_in(ce, ACT_ALLOWED[label], on, off, 30)
    if var == "period":
        return allowed_in(cep, PER_ALLOWED[label], on, off, 10)
    if var == "H":
        return True if label not in H_ALLOWED else allowed_in(cep, H_ALLOWED[label], on, off, 10)


def candidates(y, ph, typ):
    """조건을 만족하는 10초 구간 시작(초)과 그 안의 허용 마스크(초 단위)."""
    T = len(y)
    sp = np.zeros(T, int)  # 탈수 구간 안에서 몇 초째인지
    run = 0
    for t in range(T):
        run = run + 1 if y[t] == 5 else 0
        sp[t] = run
    if typ == "inlet_hiss":
        ok = ph == 0
        need = 6
    elif typ == "unbalance_knock":
        ok = (y == 5) & (sp <= 60)
        need = 4
    elif typ in ("rattle_buzz", "coin_hits"):
        ok = y == 5
        need = 6
    elif typ == "bearing_wear":
        ok = (y == 5) & (sp > 60)
        need = 6
    else:
        ok = np.isin(ph, [2, 3, 5])
        need = 6
    starts = [s for s in range(0, T - 10, 10) if ok[s:s + 10].sum() >= need]
    return starts, ok, sp


def worker(args):
    cid, path, ysens, ph, seed = args
    import torch
    import torchaudio
    torch.set_num_threads(1)
    sys.path.insert(0, SRV)
    sys.path.insert(0, SYN)
    from detector import Detector
    import synth_v5 as S
    det = Detector()
    rng = np.random.default_rng(seed)
    info = sf.info(path)
    sr = info.samplerate
    out = []
    with sf.SoundFile(path) as f:
        for typ in TYPES6:
            starts, ok, sp = candidates(ysens, ph, typ)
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
                evs = det.detect((np.clip(y16, -1, 1) * 32767).astype("<i2").tobytes())
                hits = [(e["onset"], e["offset"]) for e in evs if e["label"] == typ
                        and any(e["onset"] < off + 0.5 and e["offset"] > on - 0.5 for on, off in ivs)]
                out.append(dict(cid=cid, type=typ, start=int(s), rise=rise, ivs=ivs, hits=hits))
    return out


def boot_mean(d):
    d = np.asarray(d, float)
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    return [round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]]


if __name__ == "__main__":
    OFF = int(os.environ.get("GATE2_SEED_OFFSET", "0"))
    TAG = f"_seed{OFF}" if OFF else ""
    sys.path.insert(0, HERE)
    from seg_larco_tcn import macro_labels
    feats = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal = sorted(c for c in feats if "flt" not in c)
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(B, "audio", "washing_machine", "*", "*", "*.flac"))}
    jobs = []
    for i, c in enumerate(normal):
        ph = np.load(feats[c])["ph"].astype(int)
        jobs.append((c, paths[c], macro_labels(ph), ph, 1000 + i + OFF))
    pos_file = os.path.join(HERE, f"gate2_positives{TAG}.json")
    if not os.path.exists(pos_file):
        pos = []
        with Pool(7) as p:
            for k, r in enumerate(p.imap_unordered(worker, jobs), 1):
                pos.extend(r)
                if k % 20 == 0:
                    print("삽입", k, len(normal), flush=True)
        json.dump(pos, open(pos_file, "w"), ensure_ascii=False)
    pos = json.load(open(pos_file))
    res = {"삽입_수": {t: sum(1 for p in pos if p["type"] == t) for t in TYPES6},
           "검출기_재현율(거름 전)": {t: round(float(np.mean([bool(p["hits"]) for p in pos if p["type"] == t])), 3) for t in TYPES6}}
    for ev in ("A", "B"):
        ctx = {}
        for c in normal:
            z = np.load(os.path.join(HERE, "pred13", f"{ev}_{c}.npz"))
            ce = z["CE-lag10"].astype(int)
            ctx[c] = (z["gt"].astype(int), ce, period(ce))
        # 오경보
        fa = {v: {} for v in VARIANTS}
        for c in normal:
            d = json.load(open(os.path.join(HERE, "events", c + ".json")))
            fl = {v: set() for v in VARIANTS}
            for s, lab, on, off, nrm in d["events"]:
                if nrm:
                    continue
                for v in VARIANTS:
                    if keep(lab, s + on, s + off, v, *ctx[c]):
                        fl[v].add(s)
            for v in VARIANTS:
                fa[v][c] = len(fl[v]) / max(1, d["windows"])
        # 놓침
        rec = {v: {} for v in VARIANTS}
        rec_t = {v: {t: [] for t in TYPES6} for v in VARIANTS}
        for p in pos:
            for v in VARIANTS:
                ok = any(keep(p["type"], p["start"] + on, p["start"] + off, v, *ctx[p["cid"]]) for on, off in p["hits"])
                rec[v].setdefault(p["cid"], []).append(ok)
                rec_t[v][p["type"]].append(ok)
        cs = sorted(rec["none"])
        R = {}
        for v in VARIANTS:
            R[v] = dict(오경보율=round(float(np.mean(list(fa[v].values()))), 4),
                        재현율=round(float(np.mean([x for c in cs for x in rec[v][c]])), 4),
                        종류별_재현율={t: round(float(np.mean(rec_t[v][t])), 3) for t in TYPES6 if rec_t[v][t]})
        for v in VARIANTS[1:]:
            R[f"{v}-none 오경보"] = boot_mean([fa[v][c] - fa["none"][c] for c in normal])
            # 회차 묶음 부트스트랩: 회차별 (맞은 수, 전체 수)
            diffs = np.array([[sum(rec[v][c]) - sum(rec["none"][c]), len(rec[v][c])] for c in cs], float)
            bs = []
            for i in range(2000):
                ix = np.random.RandomState(i).randint(0, len(cs), len(cs))
                bs.append(diffs[ix, 0].sum() / diffs[ix, 1].sum())
            R[f"{v}-none 재현율"] = [round(float(diffs[:, 0].sum() / diffs[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
        res[ev] = R
        print(ev, json.dumps(R, ensure_ascii=False), flush=True)
    A = res["A"]
    res["H_채택"] = bool(A["H-none 재현율"][1][0] > -0.05)
    print("H 채택", res["H_채택"])
    cand = [v for v in ("act10", "act30", "period") if A[f"{v}-none 재현율"][1][0] > -0.05]
    res["선택"] = min(cand, key=lambda v: A[v]["오경보율"]) if cand else "none"
    print("선택", res["선택"])
    json.dump(res, open(os.path.join(HERE, f"gate2{TAG}_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
