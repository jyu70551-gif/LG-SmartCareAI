"""
[프로토콜 17 — 결과 보기 전 고정] 조용민 님 최종 선택 모델 representative_joint_v1(main 5d61bf6)을 LARCO 정상기에서 평가
- 모델: smartcare_server/selected_model.json 묶음 그대로(해시 검증, 학습·문턱 변경 없음).
  10초마다 대표 1개(점수 0.6, 차이 0.1 미만은 보류) → 최근 5구간 중 같은 종류 3개 이상이면 최종 경보.
  최종 판정은 5구간이 모인 뒤(5번째 창부터)만 낸다(서비스 입력이 50초).
- 제외: 이 모델 학습·검증·평가 배경에 쓰인 LARCO 회차 3개(becken cold_cotton_0_4, warm_delicate_30_6, hot_eco_40-60_2).
- 집단: 새 기종(KUBO-1+KUNFT, 학습에 한 번도 안 쓰임) / becken(위 3개 제외).
- 비교 기준 CRNN: 프로토콜 7의 events/ 그대로. 창마다 이상 6종 이벤트가 있으면 그 종류에 1표 → 같은 3/5 규칙.
- 거름: none / H(프로토콜 15, 실시간 CE 10초 지연, 평가 A 예측). 표 하나하나에 적용(대표 창 [s, s+10]).
- 지표
  F1 창 오경보(원시): 이상 표가 있는 창 비율, 회차 평균
  F2 최종 오경보: 판정 시점 중 최종 경보가 하나라도 난 비율, 회차 평균
  F3 회차 오경보: 최종 경보가 한 번이라도 난 정상 회차 비율(세탁 종료 요약 알림 기준)
  R1 창 재현율: 프로토콜 15와 같은 10초 합성 삽입(같은 시드·순서)에서 그 창 대표가 목표 종류인 비율. 3/5는 한 창 삽입으로는 원리상 불가하므로 창 단위만 봄.
  R2 지속음 재현율: 이 PC에 있는 학습 참고음 2개(삼성 금속 2–13초=coin_hits, LG 마찰 4–8초=snag_squeal)를
     50초로 반복해 회차마다 임의 5구간(창 경계 맞춤)에 0dB·+6dB(배경 RMS 대비)로 섞음(시드 7000+회차번호).
     삽입 구간에 걸치는 판정 시점 중 목표 종류가 3/5 통과하면 성공. 다른 종류 동시 통과도 따로 셈.
     참고음은 학습에 재사용된 원본이므로 '처음 보는 배경에서의 개발 확인'이지 새 고장음 일반화가 아님.
- 판단(새 기종, 거름 none, 회차 부트스트랩): 대표모델 F2 − CRNN(3/5) F2의 95% CI 상한 < 0 이면 '새 기종 최종 오경보 감소'.
  재현율은 판단에 넣지 않고 그대로 보고(R2는 CRNN 비교 없음).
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
import det_eval as D  # noqa: E402

SRV = os.environ["SMARTCARE_SERVER"]
OUTD = os.path.join(HERE, "rep17")
TRAIN_CYCLES = {"wm_becken_BWM5381IX_cold_cotton_0_4", "wm_becken_BWM5381IX_warm_delicate_30_6",
                "wm_becken_BWM5381IX_hot_eco_40-60_2"}
RA = os.path.join(os.environ["USERPROFILE"], "Downloads", "becken_정상범위_이탈_판정기", "LG_SmartCareAI", "outputs", "reference_audio")
REFS = {"coin_hits": (os.path.join(RA, "samsung_running_metallic_noise_original.mp3"), (2, 13),
                      "3c0c9d422f6e37c472aacd6c26c22ae9af5af3793a28c500794072adb5d73519"),
        "snag_squeal": (os.path.join(RA, "lg_squeak_model_segment_04-08s.wav"), None,
                        "a9eb27ad2891d7eec418f2119a3f50d14909c6650e9614683487fba1d04f4898")}
LEVELS = [0, 6]
ABN = set(G2.TYPES6)
_m = {}


def model():
    if not _m:
        import torch
        sys.path.insert(0, SRV)
        from representative_runtime import RepresentativeEvaluator
        from representative_event import choose_representatives
        from representative_features import extract
        from audio_model_utils import reference_wave, repeat_to_length, sha
        ev = RepresentativeEvaluator()
        torch.set_num_threads(1)
        refs = {}
        for t, (p, cut, h) in REFS.items():
            assert sha(p) == h, "참고음 해시 불일치 " + p
            w = reference_wave(p)
            if cut:
                w = w[cut[0] * 16000:cut[1] * 16000]
            refs[t] = repeat_to_length(w, 50 * 16000)[0]
        _m.update(ev=ev, choose=choose_representatives, extract=extract, refs=refs)
    return _m


def q16(w):
    return np.rint(np.clip(w, -1, 1 - 1 / 32768) * 32768).astype(np.int16).astype(np.float32) / 32768


def classify(waves):
    import torch
    m = model()
    ev = m["ev"]
    rule = ev.config["decision"]
    out = []
    for a in range(0, len(waves), 24):
        h, e = m["extract"](ev.det, np.asarray(waves[a:a + 24], np.float32))
        with torch.inference_mode():
            p = ev.head(h, (e - ev.mean) / ev.sd).softmax(-1).numpy()
        out += [r["label"] for r in m["choose"](p, rule["min_probability"], rule["min_margin"])]
    return out


def votes_rep(labels, gv, ctx):
    return [{l} if l in ABN and G2.keep(l, k * 10, k * 10 + 10, gv, *ctx) else set() for k, l in enumerate(labels)]


def votes_crnn(d, gv, ctx):
    v = [set() for _ in range(d["windows"])]
    for s, l, on, off, nrm in d["events"]:
        if not nrm and l in ABN and G2.keep(l, s + on, s + off, gv, *ctx):
            v[s // 10].add(l)
    return v


def passes(v, dpt):
    """판정 시점 dpt(창 번호, 4 이상): 창 dpt-4..dpt 중 3개 이상 같은 종류."""
    cnt = {}
    for k in range(dpt - 4, dpt + 1):
        for l in v[k]:
            cnt[l] = cnt.get(l, 0) + 1
    return {l for l, c in cnt.items() if c >= 3}


def fa_metrics(v):
    n = len(v)
    raw = float(np.mean([bool(x) for x in v])) if n else 0.0
    dp = [bool(passes(v, d)) for d in range(4, n)]
    return raw, (float(np.mean(dp)) if dp else 0.0), bool(any(dp))


def cycle_job(args):
    cid, path, seed = args
    o = os.path.join(OUTD, cid + ".json")
    if os.path.exists(o):
        return cid
    import torch
    import torchaudio
    m = model()
    rng = np.random.default_rng(seed)
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = f.frames // (10 * sr)
        spans = {}
        for t in REFS:
            for lv in LEVELS:
                spans[(t, lv)] = int(rng.integers(0, n - 4))
        need = {k for s in spans.values() for k in range(s, s + 5)}
        kept, labels, buf = {}, [], []
        for k in range(n):
            y = f.read(10 * sr, dtype="float32")
            if y.ndim == 2:
                y = y.mean(1)
            y = q16(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000])
            buf.append(y)
            if k in need:
                kept[k] = y
            if len(buf) == 24:
                labels += classify(buf)
                buf = []
        if buf:
            labels += classify(buf)
    ins = []
    for (t, lv), s0 in spans.items():
        bg = np.concatenate([kept[k] for k in range(s0, s0 + 5)]).astype(np.float64)
        sig = m["refs"][t]
        scale = np.sqrt(np.mean(bg ** 2) + 1e-12) / np.sqrt(np.mean(sig ** 2) + 1e-12) * 10 ** (lv / 20)
        mix = bg + sig * scale
        mix *= min(1.0, 0.95 / max(np.abs(mix).max(), 1e-6))
        lab5 = classify([q16(mix[i * 160000:(i + 1) * 160000]) for i in range(5)])
        ins.append(dict(type=t, level=lv, start=s0, labels=lab5))
    json.dump({"windows": n, "labels": labels, "ins": ins}, open(o, "w"))
    return cid


def rep_detect(name, pcm, history):
    l = classify([np.frombuffer(pcm, "<i2").astype(np.float32) / 32768])[0]
    return ([{"label": l, "onset": 0.0, "offset": 10.0, "normal": l == "normal"}] if l in ABN else []), None


def pos_job(args):
    D.NAMES = ["REP"]
    D.detect = rep_detect
    return D.pos_job(args)


def boot_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    return [round(float(d.mean()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]


def group(c):
    return "새기종" if ("KUBO" in c or "KUNFT" in c) else "becken"


if __name__ == "__main__":
    from seg_larco_tcn import macro_labels
    os.makedirs(OUTD, exist_ok=True)
    feats = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal_all = sorted(c for c in feats if "flt" not in c)
    normal = [c for c in normal_all if c not in TRAIN_CYCLES]
    assert len(normal_all) - len(normal) == 3
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    pos_file = os.path.join(OUTD, "positives.json")
    with Pool(7) as p:
        jobs = [(c, paths[c], 7000 + normal_all.index(c)) for c in normal]
        for k, _ in enumerate(p.imap_unordered(cycle_job, jobs), 1):
            if k % 20 == 0:
                print("회차", k, len(jobs), flush=True)
        if not os.path.exists(pos_file):
            jobs = []
            for i, c in enumerate(normal_all):
                if c in TRAIN_CYCLES:
                    continue
                ph = np.load(feats[c])["ph"].astype(int)
                jobs.append((c, paths[c], macro_labels(ph), ph, 1000 + i + 5000))
            pos = []
            for k, r in enumerate(p.imap_unordered(pos_job, jobs), 1):
                pos.extend(r)
                if k % 20 == 0:
                    print("삽입", k, flush=True)
            json.dump(pos, open(pos_file, "w"), ensure_ascii=False)
    # ---- 집계 ----
    model()["ev"].verify_unchanged()
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    R = {c: json.load(open(os.path.join(OUTD, c + ".json"))) for c in normal}
    C = {c: json.load(open(os.path.join(HERE, "events", c + ".json"))) for c in normal}
    res = {"모델": "representative_joint_v1 (main 5d61bf6)", "회차수": {g: sum(group(c) == g for c in normal) for g in ("새기종", "becken")}}
    per = {}
    for gv in ("none", "H"):
        for c in normal:
            assert R[c]["windows"] == C[c]["windows"], c
            per[("REP", gv, c)] = fa_metrics(votes_rep(R[c]["labels"], gv, ctx[c]))
            per[("CRNN", gv, c)] = fa_metrics(votes_crnn(C[c], gv, ctx[c]))
        for g in ("새기종", "becken"):
            cs = [c for c in normal if group(c) == g]
            for dn in ("REP", "CRNN"):
                a = np.array([per[(dn, gv, c)] for c in cs], float)
                res[f"{g}|{dn}|{gv}"] = dict(창오경보_원시=round(a[:, 0].mean(), 4), 최종오경보=round(a[:, 1].mean(), 4),
                                            경보난_정상회차=round(a[:, 2].mean(), 4))
            for j, nm in enumerate(["창오경보_원시", "최종오경보", "경보난_정상회차"]):
                res[f"{g}|REP-CRNN {nm}|{gv}"] = boot_diff([per[("REP", gv, c)][j] for c in cs], [per[("CRNN", gv, c)][j] for c in cs])
    # 정상기에서 나온 대표 종류
    from collections import Counter
    for g in ("새기종", "becken"):
        res[f"{g}|REP_대표분포"] = dict(Counter(l for c in normal if group(c) == g for l in R[c]["labels"]))
    # R2 지속음
    for gv in ("none", "H"):
        for g in ("새기종", "becken"):
            out = {}
            for t in REFS:
                for lv in LEVELS:
                    hit, other = [], []
                    for c in normal:
                        if group(c) != g:
                            continue
                        ins = next(x for x in R[c]["ins"] if x["type"] == t and x["level"] == lv)
                        labels = list(R[c]["labels"])
                        labels[ins["start"]:ins["start"] + 5] = ins["labels"]
                        v = votes_rep(labels, gv, ctx[c])
                        dps = [d for d in range(max(4, ins["start"]), min(len(labels), ins["start"] + 9))]
                        ps = set().union(*[passes(v, d) for d in dps]) if dps else set()
                        hit.append(t in ps)
                        other.append(bool(ps - {t}))
                    out[f"{t}@{lv:+d}dB"] = dict(통과=round(float(np.mean(hit)), 3), 다른종류동시통과=round(float(np.mean(other)), 3))
            res[f"{g}|R2 지속음 3/5|{gv}"] = out
    # R1 창 재현율
    pos = json.load(open(pos_file))
    base = {(q["cid"], q["type"], q["start"]): q for q in json.load(open(os.path.join(HERE, "gate2_positives_seed5000.json")))}
    for q in pos:
        q["CRNN"] = base[(q["cid"], q["type"], q["start"])]["hits"]
    for gv in ("none", "H"):
        for g in ("새기종", "becken"):
            out = {}
            for dn in ("REP", "CRNN"):
                by = {}
                for q in pos:
                    if group(q["cid"]) != g:
                        continue
                    okk = any(G2.keep(q["type"], q["start"] + on, q["start"] + off, gv, *ctx[q["cid"]]) for on, off in q[dn])
                    by.setdefault(q["type"], []).append(okk)
                out[dn] = dict(전체=round(float(np.mean([x for v in by.values() for x in v])), 3),
                               **{t: round(float(np.mean(v)), 3) for t, v in by.items()})
            res[f"{g}|R1 창 재현율|{gv}"] = out
    res["판단_새기종_최종오경보감소"] = bool(res["새기종|REP-CRNN 최종오경보|none"][1][1] < 0)
    json.dump(res, open(os.path.join(HERE, "rep17_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
