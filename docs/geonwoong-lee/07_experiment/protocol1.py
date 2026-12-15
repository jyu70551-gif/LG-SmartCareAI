"""
[프로토콜 — 결과를 보기 전에 고정]
클래스: S=정상 급수단계(그대로), T=정상 탈수단계(그대로), M=탈수+급수동작(정답=삽입 구간, 합성)
소스: 10초_클립/신뢰도_높음/{급수,탈수}. 분할: 녹음파일 단위 hash 70/30(train/test).
M 생성: T 클립에 같은 분할의 S 클립에서 자른 조각을 더함. 길이 U[2,6]s, 시작 U[0.5,9.5-len]s,
        세기(급수RMS/탈수RMS) log-uniform [0.25,2], 0.2s 페이드. seed=0 고정.
개수: train 각 300, test 각 150. 측정:
 (1) 현재 모델 출력: max inlet_hiss 확률 / 이상음 최대확률로 M vs T AUC (+부트스트랩 95% CI)
 (2) 동결 인코더 특징(mean+max pooling) 3-way 로지스틱 회귀(train→test): 혼동행렬, 클래스별 재현율, macro 재현율 (+CI)
모델 코드는 수정하지 않는다.
"""
import sys,os,glob,hashlib,collections,json,random,numpy as np,soundfile as sf,torch,torchaudio
sys.path.insert(0,os.environ.get("SMARTCARE_SERVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "smartcare_server")))
from detector import CLASSES,Detector
det=Detector()
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data","10초_라벨링_결과","10초_클립","신뢰도_높음")
rng=np.random.RandomState(0);R=random.Random(0)
def load(p):
    y,sr=sf.read(p,dtype="float32",always_2d=True);y=y.mean(1)
    if sr!=16000:y=torchaudio.functional.resample(torch.from_numpy(y),sr,16000).numpy()
    y=y[:160000];return np.pad(y,(0,160000-len(y)))
def split(f):
    rec=os.path.basename(f).rsplit("_",1)[0]
    return "test" if int(hashlib.md5(rec.encode()).hexdigest(),16)%10<3 else "train"
def files(stage,sp):
    fs=sorted(glob.glob(os.path.join(B,stage,"*.mp3")));fs=[f for f in fs if split(f)==sp]
    by=collections.defaultdict(list)
    for f in fs:by[os.path.basename(f).rsplit("_",1)[0]].append(f)
    return by
def sample(by,n):
    keys=sorted(by);out=[]
    for i in range(n):
        k=keys[i%len(keys)];out.append(R.choice(by[k]))
    return out
def feats(y):
    pcm=(np.clip(y,-1,1)*32767).astype("<i2").tobytes()
    with torch.inference_mode():
        x=det.input_features(pcm);h=det.net.encode_frames(x);p=torch.sigmoid(det.net.out(h))[0].numpy()
    h=h[0].numpy();return np.concatenate([h.mean(0),h.max(0)]),p
D={}
for sp,n in [("train",300),("test",150)]:
    sb,tb=files("급수",sp),files("탈수",sp)
    print(sp,"녹음 수 급수/탈수",len(sb),len(tb),flush=True)
    S=[load(f) for f in sample(sb,n)];T=[load(f) for f in sample(tb,n)]
    W=[load(f) for f in sample(sb,n)]
    M=[];meta=[]
    for t,w in zip(T,W):
        L=rng.uniform(2,6);st=rng.uniform(0.5,9.5-L);ratio=float(np.exp(rng.uniform(np.log(.25),np.log(2))))
        seg=w[:int(L*16000)].copy();r=int(.2*16000);f=np.ones_like(seg);f[:r]=np.linspace(0,1,r);f[-r:]=np.linspace(1,0,r)
        g=ratio*np.sqrt((t**2).mean())/np.sqrt((seg**2).mean()+1e-12);m=t.copy();a=int(st*16000);m[a:a+len(seg)]+=g*seg*f
        M.append(np.clip(m,-1,1));meta.append((st,L,ratio))
    for name,arr in [("S",S),("T",T),("M",M)]:
        F=[feats(y) for y in arr];D[(sp,name)]=(np.stack([a for a,_ in F]),np.stack([b for _,b in F]))
    json.dump(meta,open(f"M_meta_{sp}.json","w"))
    print("done",sp,flush=True)
np.savez("protocol1_cache.npz",**{f"{k[0]}_{k[1]}_emb":v[0] for k,v in D.items()},**{f"{k[0]}_{k[1]}_prob":v[1] for k,v in D.items()})
# ---- 측정 (1)
def auc(pos,neg):
    s=np.concatenate([pos,neg]);r=s.argsort().argsort()+1;n1,n0=len(pos),len(neg)
    return (r[:n1].sum()-n1*(n1+1)/2)/(n1*n0)
def boot(fn,n=1000):
    return np.percentile([fn(np.random.RandomState(i)) for i in range(n)],[2.5,97.5])
out={}
Mp,Tp=D[("test","M")][1],D[("test","T")][1]
for nm,fx in [("inlet_hiss 최대확률",lambda p:p[:,:,0].max(1)),("이상음 최대확률(정상 이벤트 제외)",lambda p:p[:,:,:6].max((1,2)))]:
    pm,pt=fx(Mp),fx(Tp)
    ci=boot(lambda r:auc(pm[r.randint(0,len(pm),len(pm))],pt[r.randint(0,len(pt),len(pt))]))
    out[f"AUC M vs T / {nm}"]=(round(auc(pm,pt),3),[round(float(c),3) for c in ci])
# ---- 측정 (2)
def mk(sp):
    X=np.concatenate([D[(sp,c)][0] for c in "STM"]);y=np.repeat([0,1,2],len(D[(sp,"S")][0]));return X,y
Xtr,ytr=mk("train");Xte,yte=mk("test")
mu,sd=Xtr.mean(0),Xtr.std(0)+1e-6
Xtr_,Xte_=torch.tensor((Xtr-mu)/sd,dtype=torch.float32),torch.tensor((Xte-mu)/sd,dtype=torch.float32)
lin=torch.nn.Linear(Xtr.shape[1],3);opt=torch.optim.LBFGS(lin.parameters(),max_iter=300)
yt=torch.tensor(ytr)
def cl():
    opt.zero_grad();l=torch.nn.functional.cross_entropy(lin(Xtr_),yt)+1e-3*(lin.weight**2).sum();l.backward();return l
opt.step(cl)
pred=lin(Xte_).argmax(1).numpy()
cm=np.zeros((3,3),int)
for a,b in zip(yte,pred):cm[a,b]+=1
rec=cm.diagonal()/cm.sum(1)
def mrec(r):
    i=r.randint(0,len(yte),len(yte));return np.mean([((pred[i]==c)&(yte[i]==c)).sum()/max(1,(yte[i]==c).sum()) for c in range(3)])
out["선형분류 혼동행렬(행=정답 S,T,M)"]=cm.tolist()
out["클래스별 재현율 S,T,M"]=[round(float(x),3) for x in rec]
out["macro 재현율"]=(round(float(rec.mean()),3),[round(float(c),3) for c in boot(mrec)])
print(json.dumps(out,ensure_ascii=False,indent=1))
json.dump(out,open("protocol1_result.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
