"""프로토콜 6과 같은 회차 5겹으로 TCN+v3 큰 단계 예측을 회차별로 저장(자기 회차는 학습에서 빠짐)."""
import glob, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L
import seg_larco_tcn as T
HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f); data[os.path.basename(f)[:-4]] = (z["X"], T.macro_labels(z["ph"].astype(int)))
    ids = sorted(data); perm = list(np.random.RandomState(0).permutation(ids))
    os.makedirs(os.path.join(HERE, "pred"), exist_ok=True)
    for k in range(5):
        te = perm[k::5]; tr = [c for c in ids if c not in te]
        mn, mean, trans, st, mna, meana = L.stats([data[c][1] for c in tr])
        g3 = L.grammar_v3(mn, mean, trans, st)
        net, vf1, ep = T.train_tcn(tr, data)
        for c in te:
            with torch.no_grad():
                lp = torch.log_softmax(net(torch.tensor(T.norm(data[c][0]))[None])[0], 1).numpy()
            a, p = L.viterbi(lp, g3)
            np.savez_compressed(os.path.join(HERE, "pred", c + ".npz"), pred=L.to7(a, p), gt=data[c][1])
        print("fold", k, "val F1", round(vf1, 3), flush=True)
    print("ALLDONE")
