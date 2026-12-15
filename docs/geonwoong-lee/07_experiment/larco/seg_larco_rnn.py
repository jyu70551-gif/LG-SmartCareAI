"""
[프로토콜 27 — 결과 보기 전 고정] CE의 TCN을 RNN(GRU)으로 바꾸면 나아지는가
- 질문: 실시간 단계 추정(CE, 프로토콜 13)에서 '과거만 보는 TCN' 대신 '한 방향 GRU'를 쓰면 처음 보는 세탁기에서 더 정확한가.
- 바꾸는 것은 신경망 한 부분뿐. 나머지는 프로토콜 13과 동일:
  특징(1초 129차원), 누적 정규화(학습 평균 60초 사전), 학습 설정(30에포크 × 25배치 × 16개, 3600초 구간, 시드 0, 검증 15%,
  검증 macro-F1 최고 에포크), 클래스 가중치, 특징 비틀기(U1), 문법 v3 전진 디코딩, 판정 지연 10초.
- RNN 구조(고정): 입력 129 → 선형 64 → GRU 2층(은닉 128, 층 사이 드롭아웃 0.2, 한 방향) → 선형 6.
  파라미터 약 18만 개로 CE의 TCN(약 19만 개)과 비슷하게 맞춤. 한 방향이라 과거만 본다(기억 길이 제한 없음).
- 모델: RT1(비틀기 없음), RU1(비틀기 U1), RE = 두 로그확률 평균(0.5/0.5). CE와 같은 짝 구성.
- 평가: 평가 A(기종 하나 빼기, 3겹)만. 서비스의 LG 세탁기는 처음 보는 기종이라 A가 주 지표다. 평가 B는 시간 때문에 생략.
  비교 대상은 pred13/A_*.npz에 저장된 CE·CT1(지연 10초) 예측. 같은 회차·같은 정답으로 짝지어 회차 부트스트랩 2000회.
- 지표: 동작 정확도(6종), 큰 기간 정확도(세탁·헹굼·최종 탈수), 급수→탈수 오판 비율 (seg_larco_aug2.act_metrics).
- 판단(RE가 CE를 대체할지):
  R1: RE−CE 동작 정확도 CI 하한 > 0
  R2: RE−CE 큰 기간 정확도 CI 하한 > −1%p
  R3: RE−CE 급수→탈수 CI 상한 < +3%p
  셋 다 통과 → 'RNN으로 교체 권고'. 하나라도 실패 → 'CE(TCN) 유지'.
- 보고용(판단에 안 씀): RT1−CT1(비틀기 없는 단일 모델끼리 구조만 비교), 10초 실시간 입력 1회 처리 시간.
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seg_larco as L  # noqa: E402
import seg_larco_adapt as A  # noqa: E402
import seg_larco_aug2 as G  # noqa: E402
import seg_larco_causal as C  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

OUT = os.path.join(HERE, "pred27")


class RNet(nn.Module):
    def __init__(self, i=129, c=64, h=128):
        super().__init__()
        self.inp = nn.Linear(i, c)
        self.rnn = nn.GRU(c, h, num_layers=2, dropout=0.2, batch_first=True)
        self.out = nn.Linear(h, 6)

    def forward(self, x, state=None):
        y, state = self.rnn(torch.relu(self.inp(x)), state)
        return self.out(y), state


def train(tr_ids, data, aug, mu, sd):
    # 프로토콜 13 C.train과 같은 순서·설정. 모델만 RNet.
    rng = np.random.RandomState(0)
    ids = list(rng.permutation(tr_ids))
    nv = max(1, int(0.15 * len(ids)))
    va, tr = ids[:nv], ids[nv:]
    Xn = {c: C.causal_norm(data[c]["X"], mu, sd) for c in tr_ids}
    ya = {c: L.P7_TO_ACT[data[c]["y"]] for c in tr_ids}
    w = A.class_w([ya[c] for c in tr])
    torch.manual_seed(0)
    net = RNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    best = (-1, None, -1)
    for ep in range(30):
        net.train()
        for b in range(25):
            xs, ys = A.batch_from(tr, Xn, ya, 16, rng, aug)
            m = min(len(v) for v in xs)
            x = torch.tensor(np.stack([v[:m] for v in xs]))
            y = torch.tensor(np.stack([v[:m] for v in ys]))
            loss = nn.functional.cross_entropy(net(x)[0].reshape(-1, 6), y.reshape(-1), weight=w)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)  # RNN 학습 안정용 (TCN에는 없던 유일한 학습 차이)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([A.macro_f1(net(torch.tensor(Xn[c])[None])[0][0].argmax(1).numpy(), ya[c], 6) for c in va]))
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2]


def fold(args):
    k, tr, te = args
    torch.set_num_threads(2)
    o = os.path.join(OUT, f"fold{k}.npz")
    if os.path.exists(o):
        return k
    data = load()
    mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    allX = np.concatenate([data[c]["X"] for c in tr]).astype(np.float64)
    mu, sd = allX.mean(0), allX.std(0)
    lp, info = {}, {}
    for name, aug in (("RT1", False), ("RU1", True)):
        t0 = time.time()
        net, vf, ep = train(tr, data, aug, mu, sd)
        with torch.no_grad():
            lp[name] = [torch.log_softmax(net(torch.tensor(C.causal_norm(data[c]["X"], mu, sd))[None])[0][0], 1).numpy() for c in te]
        info[name] = dict(val_f1=round(vf, 4), epoch=ep, sec=round(time.time() - t0))
        print(f"  [A{k}] {name} 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
        if name == "RT1":
            # 실시간 처리 시간: 은닉 상태를 이어가며 10초씩 넣기
            x = torch.tensor(C.causal_norm(data[te[0]]["X"], mu, sd))[None]
            state, ts = None, []
            with torch.no_grad():
                for s in range(0, min(len(x[0]), 3600), 10):
                    t1 = time.perf_counter()
                    _, state = net(x[:, s:s + 10], state)
                    ts.append(time.perf_counter() - t1)
            info["sec_per_10s"] = round(float(np.median(ts)), 5)
    lp["RE"] = [0.5 * (a + b) for a, b in zip(lp["RT1"], lp["RU1"])]
    preds = {}
    for name in ("RE", "RT1"):
        for c, l in zip(te, lp[name]):
            preds[f"{name}|{c}"] = C.online_decode((l, g3, [10]))[10].astype(np.int8)
    np.savez_compressed(o, info=json.dumps(info), **preds)
    return k


_data = None


def load():
    global _data
    if _data is None:
        _data = {}
        for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
            z = np.load(f)
            ph = z["ph"].astype(int)
            _data[os.path.basename(f)[:-4]] = dict(X=z["X"], y=macro_labels(ph))
    return _data


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    data = load()
    ids = sorted(data)
    machines = sorted({L.machine(c) for c in ids})
    folds = [(k, [c for c in ids if L.machine(c) != m], [c for c in ids if L.machine(c) == m]) for k, m in enumerate(machines)]
    print("평가 A", [(m, len(f[2])) for m, f in zip(machines, folds)], flush=True)
    with Pool(3) as p:
        for k in p.imap_unordered(fold, folds):
            print("fold 완료", k, flush=True)
    pred, info = {"RE": {}, "RT1": {}}, {}
    for k, _, te in folds:
        z = np.load(os.path.join(OUT, f"fold{k}.npz"))
        info[machines[k]] = json.loads(str(z["info"]))
        for c in te:
            for n in pred:
                pred[n][c] = z[f"{n}|{c}"].astype(int)
    for c in ids:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        assert (z["gt"].astype(int) == data[c]["y"]).all(), c
        pred.setdefault("CE", {})[c] = z["CE-lag10"].astype(int)
        pred.setdefault("CT1", {})[c] = z["CT1-lag10"].astype(int)
    met = {n: {c: G.act_metrics(pred[n][c], data[c]["y"]) for c in ids} for n in pred}
    res = {"학습정보": info, "평균": {}}
    for n in pred:
        w = np.array([met[n][c]["w2s_n"] for c in ids])
        res["평균"][n] = dict(동작정확도=round(float(np.mean([met[n][c]["act_acc"] for c in ids])), 4),
                            동작F1=round(float(np.mean([met[n][c]["act_f1"] for c in ids])), 4),
                            큰기간정확도=round(float(np.mean([met[n][c]["period_acc"] for c in ids])), 4),
                            급수to탈수=round(float(w[:, 0].sum() / w[:, 1].sum()), 4))

    def diff(a, b, key):
        d = [met[a][c][key] - met[b][c][key] for c in ids if not (np.isnan(met[a][c][key]) or np.isnan(met[b][c][key]))]
        return A.boot(d)

    res["RE-CE"] = {k: diff("RE", "CE", k) for k in ("act_acc", "period_acc", "w2s")}
    res["RT1-CT1(보고용)"] = {k: diff("RT1", "CT1", k) for k in ("act_acc", "period_acc", "w2s")}
    r1 = res["RE-CE"]["act_acc"][1][0] > 0
    r2 = res["RE-CE"]["period_acc"][1][0] > -0.01
    r3 = res["RE-CE"]["w2s"][1][1] < 0.03
    res["판단"] = dict(R1=bool(r1), R2=bool(r2), R3=bool(r3))
    res["결론"] = "RNN으로 교체 권고" if (r1 and r2 and r3) else "CE(TCN) 유지"
    json.dump(res, open(os.path.join(HERE, "rnn27_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
