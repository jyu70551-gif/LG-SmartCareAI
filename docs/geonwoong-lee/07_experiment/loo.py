import numpy as np,torch,json
d=np.load("winfeat.npz");X,Y,G=d["X"].astype(np.float32),d["Y"],d["G"]
def fit(Xtr,ytr,Xte):
    mu,sd=Xtr.mean(0),Xtr.std(0)+1e-6;A=torch.tensor((Xtr-mu)/sd);B=torch.tensor((Xte-mu)/sd)
    w=torch.tensor([1/(ytr==0).sum(),1/(ytr==1).sum()],dtype=torch.float32);w=w/w.sum()*2
    lin=torch.nn.Linear(A.shape[1],2);opt=torch.optim.LBFGS(lin.parameters(),max_iter=200);yt=torch.tensor(ytr.astype(int))
    def cl():
        opt.zero_grad();l=torch.nn.functional.cross_entropy(lin(A),yt,weight=w)+1e-2*(lin.weight**2).sum();l.backward();return l
    opt.step(cl);return torch.softmax(lin(B),1)[:,1].detach().numpy()
def auc(pos,neg):
    s=np.concatenate([pos,neg]);r=s.argsort().argsort()+1;n1,n0=len(pos),len(neg);return (r[:n1].sum()-n1*(n1+1)/2)/(n1*n0)
def loo(X,Y,G):
    res=[]
    for g in sorted(set(G)):
        te=G==g;p=fit(X[~te],Y[~te],X[te]);y=Y[te]
        if y.sum() and (~y).sum():res.append(auc(p[y],p[~y]))
    return np.array(res)
r1=loo(X,Y,G)
# 대조: 세탁 안에서 앞쪽 절반 vs 뒤쪽 절반 (둘 다 세탁)
Xw=[];Yw=[];Gw=[]
for g in sorted(set(G)):
    m=(G==g)&(~Y);idx=np.flatnonzero(m);h=len(idx)//2
    Xw+= list(X[idx]);Yw+=[False]*h+[True]*(len(idx)-h);Gw+=[g]*len(idx)
r2=loo(np.array(Xw),np.array(Yw),np.array(Gw))
def ci(a):
    b=[np.random.RandomState(i).choice(a,len(a)).mean() for i in range(2000)];return round(float(a.mean()),3),[round(float(v),3) for v in np.percentile(b,[2.5,97.5])]
print("세탁 vs 헹굼 (녹음 하나씩 빼고 학습, 그 녹음에서 평가) AUC:",ci(r1),"녹음별 최저",round(float(r1.min()),3))
print("대조: 세탁 앞절반 vs 뒤절반 AUC:",ci(r2),"녹음별 최저",round(float(r2.min()),3))
print("n 세탁/헹굼 구간:",int((~Y).sum()),int(Y.sum()))
