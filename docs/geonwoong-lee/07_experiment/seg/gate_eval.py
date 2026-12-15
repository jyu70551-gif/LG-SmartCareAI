"""
[프로토콜 4 — 결과 보기 전 고정] 단계 정보로 이상음 거르기
- 거름 규칙(sound_types.csv '발생 단계', LG 고객지원 안내 기반):
    급수음 → 급수 / 쏠림·덜덜·동전·베어링 → 탈수 / 마찰음 → 세탁·헹굼·탈수
  이벤트 구간 ±10초 안에 허용 단계가 1초라도 있으면 인정(평가3 경계오차 근거).
- 단계 출처: none(거름 없음) / labels(기존 자동 라벨) / free(순서 없는 HMM) / v2(코스 문법 v2)
- 분류기: A그룹 녹음은 자기 녹음을 뺀 11개로 학습, 나머지는 A그룹 12개로 학습.
- 오경보: 정상 녹음 전체 10초 구간 중 '인정된 이상음'이 있는 구간 비율. 녹음 단위 짝지은 부트스트랩.
- 놓침: 합성 test 클립의 이상음 이벤트(모델 클래스 6종) 재현율. 같은 라벨 검출이 구간과 겹치고 거름 통과해야 검출.
  단계는 원 녹음의 해당 10초를 클립 소리로 바꾼 뒤 다시 풀어서 얻음. 클립 단위 짝지은 부트스트랩.
- 합격: v2의 오경보 감소 CI 상한 < 0 이고, v2의 재현율 차이 CI가 0을 포함(유의한 손실 없음).
"""
import csv, json, os, sys
import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_seg as S_

HERE = os.path.dirname(os.path.abspath(__file__))
B = S_.B
ALLOWED = {"inlet_hiss": {0}, "unbalance_knock": {4}, "rattle_buzz": {4}, "coin_hits": {4},
           "bearing_wear": {4}, "snag_squeal": {1, 2, 4}}
MARGIN = 10
CTX = ["none", "labels", "free", "v2"]

allf = sorted(f[:-4] for f in os.listdir(os.path.join(HERE, "feats")))
basef = {f: np.load(os.path.join(HERE, "feats", f + ".npy")) for f in allf}
labeled = {r["file"] for r in S_.rows}

# 분류기 준비
ysA = {f: S_.sec_labels(f, len(S_.base[f])) for f in S_.A}
FA_ = {f: S_.featurize(S_.base[f]) for f in S_.A}
models = {}


def model_for(fn):
    key = fn if fn in S_.A else "__all__"
    if key not in models:
        tr = [f for f in S_.A if f != fn]
        mn, mean = S_.durations([ysA[f] for f in tr])
        clf = S_.Clf().fit(np.concatenate([FA_[f] for f in tr]), np.concatenate([ysA[f] for f in tr]))
        models[key] = (clf, mn, mean, S_.grammar2(mn, mean), S_.free(mn, mean))
    return models[key]


def contexts(fn, X):
    clf, mn, mean, g2, fr = model_for(fn)
    Xf = S_.featurize(X)
    E = clf.logpost(Xf) - clf.logprior
    out = {}
    y, c = S_.viterbi(E, g2)
    out["v2"] = S_.five(y, c)
    y, _ = S_.viterbi(E, fr)
    out["free"] = S_.five(y, S_.cycles_by_rule(y))
    if fn in labeled:
        lab = S_.sec_labels(fn, len(X))
        out["labels"] = S_.five(lab, S_.cycles_by_rule(S_.ffill(lab)))
    out["none"] = None
    return out


def passes(label, ctx, on, off):
    if label not in ALLOWED:
        return False
    if ctx is None:
        return True
    a, b = max(0, int(on) - MARGIN), min(len(ctx), int(np.ceil(off)) + MARGIN + 1)
    return bool(np.isin(ctx[a:b], list(ALLOWED[label])).any())


def boot(d, n=2000):
    d = np.asarray(d, float)
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(n)]
    return round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]


if __name__ == "__main__":
    res = {}
    # ---- 오경보 (정상 녹음)
    summ = json.load(open(os.path.join(HERE, "..", "full_summary.json"), encoding="utf-8"))
    evs = {}
    for r in csv.DictReader(open(os.path.join(HERE, "..", "full_events.csv"), encoding="utf-8-sig")):
        if r["normal"] == "0":
            evs.setdefault(r["file"], []).append(r)
    per = {}
    for fn in allf:
        if fn not in summ:
            continue
        ctx = contexts(fn, basef[fn])
        nwin = summ[fn]["windows"]
        flagged = {k: set() for k in ctx}
        for r in evs.get(fn, []):
            s = int(r["start_s"])
            on, off = s + float(r["onset"]), s + float(r["offset"])
            for k, cx in ctx.items():
                if passes(r["label"], cx, on, off):
                    flagged[k].add(s)
        per[fn] = {k: len(v) / nwin for k, v in flagged.items()}
        per[fn]["_n"] = nwin
        print("FA", fn, {k: round(v, 3) for k, v in per[fn].items()}, flush=True)
    both = [f for f in per if "labels" in per[f]]
    res["오경보_녹음수"] = {"전체": len(per), "기존라벨있음": len(both)}
    res["오경보율_평균(녹음별)"] = {k: round(float(np.mean([per[f][k] for f in both])), 4) for k in CTX}
    res["오경보율_v2_전체녹음"] = {k: round(float(np.mean([per[f][k] for f in per])), 4) for k in ["none", "free", "v2"]}
    for k in ["none", "labels", "free"]:
        res[f"오경보차이_v2-{k}"] = boot([per[f]["v2"] - per[f][k] for f in both])
    # ---- 놓침 (합성 test 클립)
    D = os.path.join(B, "10초_라벨링_결과", "SED_합성데이터셋_v3")
    clips = list(csv.DictReader(open(os.path.join(D, "meta", "clips_test.csv"), encoding="utf-8-sig")))
    strong = {}
    for r in csv.DictReader(open(os.path.join(D, "meta", "strong_test.tsv"), encoding="utf-8-sig"), delimiter="\t"):
        if r["event_label"] in ALLOWED:
            strong.setdefault(r["filename"], []).append((r["event_label"], float(r["onset"]), float(r["offset"])))
    det = json.load(open(os.path.join(HERE, "test_clip_events.json")))
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=320, n_mels=64, f_min=20, f_max=8000)

    def clip_feat(path):
        y, _ = sf.read(path, dtype="float32")
        y = torch.from_numpy(np.pad(y[:160000], (0, max(0, 160000 - len(y)))))
        m = torch.log(mel(y) + 1e-8).numpy()[:, :500].reshape(64, 10, 50)
        r = y.reshape(10, 16000).pow(2).mean(1).add(1e-10).log().numpy()
        return np.concatenate([m.mean(2).T, m.std(2).T, r[:, None]], 1)

    hits = {k: [] for k in CTX}
    bycls = {k: {} for k in CTX}
    for i, c in enumerate(clips):
        ev = strong.get(c["filename"])
        if not ev:
            continue
        src, s0 = c["source_recording"], int(float(c["source_start_s"]))
        X = basef[src].copy()
        X[s0:s0 + 10] = clip_feat(os.path.join(D, "audio", "test", c["filename"]))[: len(X[s0:s0 + 10])]
        ctx = contexts(src, X)
        for lab, on, off in ev:
            for k in CTX:
                cx = ctx.get(k, "missing")
                if isinstance(cx, str):
                    continue
                ok = any(e["label"] == lab and e["onset"] < off and e["offset"] > on and
                         passes(lab, cx, s0 + e["onset"], s0 + e["offset"]) for e in det[c["filename"]])
                hits[k].append(ok)
                bycls[k].setdefault(lab, []).append(ok)
        if i % 100 == 0:
            print("clip", i, flush=True)
    res["재현율"] = {k: round(float(np.mean(v)), 4) for k, v in hits.items()}
    res["재현율_클래스별"] = {k: {l: f"{sum(v)}/{len(v)}" for l, v in d.items()} for k, d in bycls.items()}
    for k in ["none", "labels", "free"]:
        if len(hits[k]) == len(hits["v2"]):
            res[f"재현율차이_v2-{k}"] = boot(np.array(hits["v2"], float) - np.array(hits[k], float))
    json.dump(dict(res=res, per_file=per), open(os.path.join(HERE, "gate_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
