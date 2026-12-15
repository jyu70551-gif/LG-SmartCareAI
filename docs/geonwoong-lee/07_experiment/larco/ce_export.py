"""
CE(실시간 단계 모델) 서버용 가중치 내보내기.
- 학습 코드·설정은 프로토콜 13(seg_larco_causal.train)과 완전히 같다: CT1(비틀기 없음) + CU1(비틀기), 30에포크, 시드 0.
- fold = final(LARCO 265회 전부, 서버 배포용) / A_<기종>(그 기종 빼고 학습, 서버 모듈 검증용).
- 저장: 두 모델 state_dict, 인과 정규화 사전값(mu, sd), 문법 v3 HMM 배열(typ, pha, pi, pl, start), 학습 회차 목록.
사용: python ce_export.py final | A_KUBO-1 | A_KUNFT | A_becken
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seg_larco as L  # noqa: E402
import seg_larco_causal as C  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

OUT = os.path.join(HERE, "ce_models")

if __name__ == "__main__":
    fold = sys.argv[1]
    torch.set_num_threads(int(os.environ.get("CE_THREADS", "2")))
    os.makedirs(OUT, exist_ok=True)
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph))
    ids = sorted(data)
    tr = ids if fold == "final" else [c for c in ids if L.machine(c) != fold[2:]]
    assert len(tr) < len(ids) or fold == "final"
    mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
    typ, pha, pi, pl, start = L.grammar_v3(mn, mean, trans, st)
    allX = np.concatenate([data[c]["X"] for c in tr]).astype(np.float64)
    mu, sd = allX.mean(0), allX.std(0)
    out = dict(fold=fold, train_ids=tr, mu=torch.tensor(mu), sd=torch.tensor(sd),
               typ=torch.tensor(typ), pha=torch.tensor(pha), pi=torch.tensor(pi), pl=torch.tensor(pl),
               start=torch.tensor(start))
    for name, aug in (("CT1", False), ("CU1", True)):
        net, vf, ep = C.train(tr, data, aug, mu, sd)
        out[name] = {k: v.clone() for k, v in net.state_dict().items()}
        out[name + "_val"] = dict(macro_f1=vf, epoch=ep)
        print(fold, name, "검증F1", round(vf, 3), "ep", ep, flush=True)
    torch.save(out, os.path.join(OUT, fold + ".pt"))
    print("DONE", fold, flush=True)
