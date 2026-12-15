"""
[프로토콜 2 — 결과 보기 전 고정] 동결 인코더 + 시간 흐름 판별기(BiGRU) 3-way(S,T,M) + 프레임 단위 M 보조 손실.
데이터·분할·시드는 protocol1과 동일. train의 녹음 20%를 val로 떼어 epoch 선택. test는 마지막에 1회만 사용.
5 시드 앙상블. 합격선: (M 재현율 차이) 짝지은 부트스트랩 95% CI 하한>0, 그리고 T→M 오판률이 기준선 이하.
"""
import re
src=open('protocol1.py',encoding='utf-8').read()
head=src.split('D={}')[0]
exec(head)
import torch.nn as nn
def feats_seq(y):
    pcm=(np.clip(y,-1,1)*32767).astype("<i2").tobytes()
    with torch.inference_mode():
        x=det.input_features(pcm);h=det.net.encode_frames(x)
    return h[0].numpy().astype(np.float16)
Dd={}
for sp,n in [("train",300),("test",150)]:
    sb,tb=files("급수",sp),files("탈수",sp)
    S=[load(f) for f in sample(sb,n)];T=[load(f) for f in sample(tb,n)];W=[load(f) for f in sample(sb,n)]
    srcT=[f for f in []]
    M=[];meta=[]
    for t,w in zip(T,W):
        L=rng.uniform(2,6);st=rng.uniform(0.5,9.5-L);ratio=float(np.exp(rng.uniform(np.log(.25),np.log(2))))
        seg=w[:int(L*16000)].copy();r=int(.2*16000);f=np.ones_like(seg);f[:r]=np.linspace(0,1,r);f[-r:]=np.linspace(1,0,r)
        g=ratio*np.sqrt((t**2).mean())/np.sqrt((seg**2).mean()+1e-12);m=t.copy();a=int(st*16000);m[a:a+len(seg)]+=g*seg*f
        M.append(np.clip(m,-1,1));meta.append((st,L))
    Dd[sp]={"S":np.stack([feats_seq(y) for y in S]),"T":np.stack([feats_seq(y) for y in T]),"M":np.stack([feats_seq(y) for y in M]),"meta":meta}
    print("feat done",sp,flush=True)
def pack(sp):
    d=Dd[sp];n=len(d["S"]);X=np.concatenate([d["S"],d["T"],d["M"]]).astype(np.float32);y=np.repeat([0,1,2],n)
    fm=np.zeros((3*n,250),np.float32)
    for i,(st,L) in enumerate(d["meta"]):fm[2*n+i,int(st/.04):int((st+L)/.04)]=1
    return torch.tensor(X),torch.tensor(y),torch.tensor(fm)
Xtr,ytr,ftr=pack("train");Xte,yte,fte=pack("test")
mu=Xtr.mean((0,1),keepdim=True);sd=Xtr.std((0,1),keepdim=True)+1e-6
Xtr=(Xtr-mu)/sd;Xte=(Xte-mu)/sd
# train/val split by clip index within each class (같은 클래스의 클립 중 20%) -- 녹음 단위 근사: 클립은 녹음 순환 샘플이므로 인덱스%5==0을 val로
n=len(Xtr)//3;idx=np.arange(len(Xtr));val=(idx%n)%5==0
class Head(nn.Module):
    def __init__(s):
        super().__init__();s.g=nn.GRU(192,64,batch_first=True,bidirectional=True);s.d=nn.Dropout(.3)
        s.fr=nn.Linear(128,1);s.cl=nn.Linear(256,3)
    def forward(s,x):
        h,_=s.g(s.d(x));return s.cl(s.d(torch.cat([h.mean(1),h.max(1)[0]],1))),s.fr(h).squeeze(-1)
def mrec(lg,y):
    p=lg.argmax(1);return np.mean([((p==c)&(y==c)).sum().item()/max(1,(y==c).sum().item()) for c in range(3)])
logits_te=[]
for seed in range(5):
    torch.manual_seed(seed);net=Head();opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2)
    tri=np.flatnonzero(~val);vai=np.flatnonzero(val);best=(-1,None)
    for ep in range(40):
        net.train();perm=np.random.RandomState(seed*100+ep).permutation(tri)
        for b in range(0,len(perm),32):
            i=perm[b:b+32];c,f=net(Xtr[i]);loss=nn.functional.cross_entropy(c,ytr[i])+.5*nn.functional.binary_cross_entropy_with_logits(f,ftr[i])
            opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():v=mrec(net(Xtr[vai])[0],ytr[vai])
        if v>best[0]:best=(v,{k:t.clone() for k,t in net.state_dict().items()})
    net.load_state_dict(best[1]);net.eval()
    with torch.no_grad():logits_te.append(torch.softmax(net(Xte)[0],1))
    print("seed",seed,"val macro",round(best[0],3),flush=True)
P=torch.stack(logits_te).mean(0).numpy();pred_new=P.argmax(1);y=yte.numpy()
# 기준선: protocol1과 동일(풀링 평균+최대 선형)
def pool(X):return torch.cat([X.mean(1),X.max(1)[0]],1)
A,Bt=pool(Xtr),pool(Xte);lin=nn.Linear(A.shape[1],3);opt=torch.optim.LBFGS(lin.parameters(),max_iter=300)
def cl():
    opt.zero_grad();l=nn.functional.cross_entropy(lin(A),ytr)+1e-3*(lin.weight**2).sum();l.backward();return l
opt.step(cl);pred_base=lin(Bt).argmax(1).numpy()
def rec(pred,yy,c):return ((pred==c)&(yy==c)).sum()/max(1,(yy==c).sum())
def cm(pred):
    m=np.zeros((3,3),int)
    for a,b in zip(y,pred):m[a,b]+=1
    return m
out={"기준선 혼동행렬":cm(pred_base).tolist(),"새 방법 혼동행렬":cm(pred_new).tolist()}
out["기준선 재현율 S,T,M"]=[round(float(rec(pred_base,y,c)),3) for c in range(3)]
out["새 방법 재현율 S,T,M"]=[round(float(rec(pred_new,y,c)),3) for c in range(3)]
def stat(pred,yy):
    return np.array([rec(pred,yy,2),np.mean([rec(pred,yy,c) for c in range(3)]),((pred==2)&(yy==1)).sum()/max(1,(yy==1).sum())])
d=[]
for i in range(2000):
    r=np.random.RandomState(i).randint(0,len(y),len(y));d.append(stat(pred_new[r],y[r])-stat(pred_base[r],y[r]))
d=np.array(d)
for k,nm in enumerate(["M 재현율","macro 재현율","T→M 오판률"]):
    out[f"차이(새-기준) {nm}"]=[round(float((stat(pred_new,y)-stat(pred_base,y))[k]),3),[round(float(v),3) for v in np.percentile(d[:,k],[2.5,97.5])]]
print(json.dumps(out,ensure_ascii=False,indent=1));json.dump(out,open("protocol2_result.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
