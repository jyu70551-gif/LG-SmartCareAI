"""
[프로토콜 18 — 결과 보기 전 고정] representative_joint_v1 위에 덜덜 진동·베어링 재확인 보정층(veto)을 얹어 LARCO 정상 오경보를 줄일 수 있는가
- 용민 님 모델(가중치·문턱·3/5 규칙)은 그대로. 대표가 rattle_buzz 또는 bearing_wear일 때만 보정층이 다시 판단하고,
  보정 확률 < 문턱이면 그 창 대표를 normal로 바꾼다. 다른 종류·보류는 손대지 않음.
- 보정층 입력: 대표 출력부의 은닉층(96차원, 첫 Linear+ReLU 출력) + 7종 로그확률. 로지스틱 회귀(C=1, 표준화, class_weight=balanced).
- 학습 자료
  양성: 용민 님 학습 분할 rattle 60 + bearing 60(모델 학습과 같은 선택식). 문턱은 검증 분할 양성 44개 중 95% 이상을 살리는 최대값.
  음성: LARCO 정상 회차 중 학습 기종의 창 가운데 대표가 rattle/bearing인 창(어려운 음성).
- 평가: 기종 하나 빼기(KUBO-1 / KUNFT / becken). 용민 님 모델 학습에 쓰인 becken 3회차는 전부 제외.
- 지표(빼둔 기종에서): 프로토콜 17의 F1·F2·F3(거름 none·H2), R1 rattle·bearing 창 재현율(프로토콜 15 합성 삽입 재생성),
  용민 님 평가 분할 양성 60개(rattle 30·bearing 30) 재현율(3개 보정층 평균).
- 판단(새 기종 = KUBO-1·KUNFT 빼기 결과 합침, 거름 H2, 회차 부트스트랩):
  F3(경보 난 정상 회차) 차이 CI 상한 < 0 그리고 R1 rattle+bearing 재현율 차이 CI 하한 > -0.05 그리고 용민 평가 양성 재현율 >= 0.90
  이면 '보정층 채택 제안'.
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
import rep_eval as R  # noqa: E402

OUTD = os.path.join(HERE, "rep18")
ZX = os.path.join(HERE, "zipx")
RB = ("rattle_buzz", "bearing_wear")
H2 = {"rattle_buzz": {1, 2}, "bearing_wear": {1, 2}}


def feats(waves):
    """(라벨 목록, 은닉96+로그확률7) — 대표 판정은 R.classify와 같은 식."""
    import torch
    m = R.model()
    ev = m["ev"]
    rule = ev.config["decision"]
    labs, zs = [], []
    for a in range(0, len(waves), 24):
        h, e = m["extract"](ev.det, np.asarray(waves[a:a + 24], np.float32))
        with torch.inference_mode():
            hd = ev.head
            x = hd.local(hd.norm(h).transpose(1, 2))
            cat = torch.cat([x.mean(-1), x.amax(-1), (e - ev.mean) / ev.sd], -1)
            pen = hd.out[1](hd.out[0](cat))
            p = hd.out[3](pen).softmax(-1)
            p2 = hd(h, (e - ev.mean) / ev.sd).softmax(-1)
            assert torch.allclose(p, p2, atol=1e-5)
        p = p.numpy()
        labs += [r["label"] for r in m["choose"](p, rule["min_probability"], rule["min_margin"])]
        zs.append(np.concatenate([pen.numpy(), np.log(p + 1e-6)], 1))
    return labs, np.concatenate(zs).astype(np.float32)


def cycle_job(args):
    cid, path = args
    o = os.path.join(OUTD, "cyc", cid + ".npz")
    if os.path.exists(o):
        return cid
    import torch
    import torchaudio
    labs, zs, buf = [], [], []
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        for k in range(f.frames // (10 * sr)):
            y = f.read(10 * sr, dtype="float32")
            if y.ndim == 2:
                y = y.mean(1)
            buf.append(R.q16(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000]))
            if len(buf) == 24:
                l, z = feats(buf)
                labs += l
                zs.append(z)
                buf = []
        if buf:
            l, z = feats(buf)
            labs += l
            zs.append(z)
    np.savez(o, labels=np.array(labs), z=np.concatenate(zs))
    return cid


_cap = []


def cap_detect(name, pcm, history):
    l, z = feats([np.frombuffer(pcm, "<i2").astype(np.float32) / 32768])
    _cap.append((l[0], z[0].tolist()))
    return ([{"label": l[0], "onset": 0.0, "offset": 10.0, "normal": l[0] == "normal"}] if l[0] in R.ABN else []), None


def pos_job(args):
    D.NAMES = ["REP"]
    D.detect = cap_detect
    _cap.clear()
    out = D.pos_job(args)
    assert len(out) == len(_cap)
    keep = []
    for q, (l, z) in zip(out, _cap):
        if q["type"] in RB:
            q["label"] = l
            q["z"] = z
            keep.append(q)
    return keep


def machine(c):
    return "KUBO-1" if "KUBO" in c else ("KUNFT" if "KUNFT" in c else "becken")


def yong_pos():
    """용민 님 분할별 rattle·bearing 양성(모델 학습 선택식과 동일)."""
    o = os.path.join(OUTD, "yong_pos.npz")
    if os.path.exists(o):
        z = np.load(o)
        return {k: z[k] for k in z.files}
    out = {}
    for s in ("train", "validation", "test"):
        f = "test" if s == "test" else "train_validation"
        t = np.load(os.path.join(ZX, f"larco_eval_model_finetune_dataset_{f}.npz"), allow_pickle=False)[s + "_y"].astype(bool)
        cache = np.load(os.path.join(ZX, f"larco_eval_panns_transfer_{s}_pcm16.npy"), mmap_mode="r", allow_pickle=False)
        ix = []
        for c in (2, 5):
            ix += list(np.flatnonzero(t[:, :, c].any(1) & ~t[:, :, 3].any(1) & ~t[:, :, 4].any(1)))
        labs, z = feats([cache[i].astype(np.float32) / 32768 for i in ix])
        out[s + "_z"] = z
        out[s + "_lab"] = np.array(labs)
    np.savez(o, **out)
    return out


def boot(a, b=None):
    d = np.asarray(a, float) - (0 if b is None else np.asarray(b, float))
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    return [round(float(d.mean()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]


if __name__ == "__main__":
    from seg_larco_tcn import macro_labels
    os.makedirs(os.path.join(OUTD, "cyc"), exist_ok=True)
    fe = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal_all = sorted(c for c in fe if "flt" not in c)
    normal = [c for c in normal_all if c not in R.TRAIN_CYCLES]
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    pos_file = os.path.join(OUTD, "r1.json")
    with Pool(7) as p:
        for k, _ in enumerate(p.imap_unordered(cycle_job, [(c, paths[c]) for c in normal]), 1):
            if k % 20 == 0:
                print("회차", k, len(normal), flush=True)
        if not os.path.exists(pos_file):
            jobs = []
            for i, c in enumerate(normal_all):
                if c in R.TRAIN_CYCLES:
                    continue
                ph = np.load(fe[c])["ph"].astype(int)
                jobs.append((c, paths[c], macro_labels(ph), ph, 1000 + i + 5000))
            pos = []
            for k, r in enumerate(p.imap_unordered(pos_job, jobs), 1):
                pos.extend(r)
                if k % 20 == 0:
                    print("삽입", k, flush=True)
            json.dump(pos, open(pos_file, "w"))
    Y = yong_pos()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    C = {c: np.load(os.path.join(OUTD, "cyc", c + ".npz")) for c in normal}
    r17 = {c: json.load(open(os.path.join(HERE, "rep17", c + ".json")))["labels"] for c in normal}
    same = np.mean([np.array_equal(C[c]["labels"], np.array(r17[c])) for c in normal])
    pos = json.load(open(pos_file))
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    res = {"대표판정_프로토콜17과_일치_회차비율": round(float(same), 4)}
    per, r1, yrec = {}, {}, []
    for held in ("KUBO-1", "KUNFT", "becken"):
        trc = [c for c in normal if machine(c) != held]
        neg = np.concatenate([C[c]["z"][np.isin(C[c]["labels"], RB)] for c in trc])
        X = np.concatenate([Y["train_z"], neg])
        y = np.r_[np.ones(len(Y["train_z"])), np.zeros(len(neg))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)).fit(X, y)
        pv = clf.predict_proba(Y["validation_z"])[:, 1]
        thr = float(np.quantile(pv, 0.05))
        pt = clf.predict_proba(Y["test_z"])[:, 1]
        yrec.append(float((pt >= thr).mean()))
        res[f"{held}_빼기"] = dict(음성수=int(len(neg)), 문턱=round(thr, 4), 용민평가양성_재현율=round(yrec[-1], 3),
                                 용민평가양성_원래대표가_rb인비율=round(float(np.isin(Y["test_lab"], RB).mean()), 3))
        for c in normal:
            if machine(c) != held:
                continue
            lab = list(C[c]["labels"])
            mask = np.isin(C[c]["labels"], RB)
            new = list(lab)
            if mask.any():
                pr = clf.predict_proba(C[c]["z"][mask])[:, 1]
                for j, k in enumerate(np.flatnonzero(mask)):
                    if pr[j] < thr:
                        new[k] = "normal"
            for gv in ("none", "H2"):
                G2.H_ALLOWED = H2
                g2 = "H" if gv == "H2" else "none"
                per[("base", gv, c)] = R.fa_metrics(R.votes_rep(lab, g2, ctx[c]))
                per[("veto", gv, c)] = R.fa_metrics(R.votes_rep(new, g2, ctx[c]))
        for q in pos:
            if machine(q["cid"]) != held:
                continue
            G2.H_ALLOWED = H2
            b = q["label"] == q["type"]
            v = b and clf.predict_proba(np.array([q["z"]]))[0, 1] >= thr
            for gv in ("none", "H2"):
                g2 = "H" if gv == "H2" else "none"
                kp = G2.keep(q["type"], q["start"], q["start"] + 10, g2, *ctx[q["cid"]])
                r1.setdefault((gv, q["cid"]), []).append((b and kp, v and kp, q["type"]))
    res["용민평가양성_재현율_평균"] = round(float(np.mean(yrec)), 3)
    groups = {"새기종": lambda c: machine(c) in ("KUBO-1", "KUNFT"), "becken": lambda c: machine(c) == "becken"}
    for gn, f in groups.items():
        cs = [c for c in normal if f(c)]
        for gv in ("none", "H2"):
            for vn in ("base", "veto"):
                a = np.array([per[(vn, gv, c)] for c in cs], float)
                res[f"{gn}|{vn}|{gv}"] = dict(창오경보_원시=round(a[:, 0].mean(), 4), 최종오경보=round(a[:, 1].mean(), 4),
                                             경보난_정상회차=round(a[:, 2].mean(), 4))
            for j, nm in enumerate(["창오경보_원시", "최종오경보", "경보난_정상회차"]):
                res[f"{gn}|veto-base {nm}|{gv}"] = boot([per[("veto", gv, c)][j] for c in cs], [per[("base", gv, c)][j] for c in cs])
            rc = [c for c in cs if (gv, c) in r1]
            for t in RB:
                bb = [x[0] for c in rc for x in r1[(gv, c)] if x[2] == t]
                vv = [x[1] for c in rc for x in r1[(gv, c)] if x[2] == t]
                res[f"{gn}|R1 {t}|{gv}"] = dict(base=round(float(np.mean(bb)), 3), veto=round(float(np.mean(vv)), 3), n=len(bb))
            d = np.array([[sum(x[1] for x in r1[(gv, c)]) - sum(x[0] for x in r1[(gv, c)]), len(r1[(gv, c)])] for c in rc], float)
            bs = []
            for i in range(2000):
                ix = np.random.RandomState(i).randint(0, len(d), len(d))
                bs.append(d[ix, 0].sum() / d[ix, 1].sum())
            res[f"{gn}|R1 rb 재현율차|{gv}"] = [round(float(d[:, 0].sum() / d[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    res["판단_보정층_채택제안"] = bool(res["새기종|veto-base 경보난_정상회차|H2"][1][1] < 0
                                 and res["새기종|R1 rb 재현율차|H2"][1][0] > -0.05
                                 and res["용민평가양성_재현율_평균"] >= 0.90)
    json.dump(res, open(os.path.join(HERE, "rep18_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
