import os,sys,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import stage_seg as S_
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.family"]="Malgun Gothic"
NAMES=["급수","세탁","헹굼","불림","탈수"];COL=["#257de0","#00b894","#f2a600","#6a4ce2","#f47230"]
ys=[S_.sec_labels(f,len(S_.base[f])) for f in S_.A];mn,mean=S_.durations(ys)
clf=S_.Clf().fit(np.concatenate([S_.featurize(S_.base[f]) for f in S_.A]),np.concatenate(ys))
def band(ax,z,name):
    for t,s,e in S_.runs(z):
        if t>=0:
            ax.add_patch(Rectangle((s/60,0),(e-s)/60,1,color=COL[t],lw=0))
            if e-s>=150:ax.text((s+e)/120,.5,NAMES[t],ha="center",va="center",fontsize=8.5,color="#111")
    ax.set_ylim(0,1);ax.set_yticks([]);ax.set_ylabel(name,rotation=0,ha="right",va="center",fontsize=9)
    for sp in ["top","right","left"]:ax.spines[sp].set_visible(False)
def fig(fn,out,gt=None):
    X=np.load(os.path.join(S_.FE,fn+".npy"));Xf=S_.featurize(X);T=len(Xf)
    tr=[f for f in S_.A if f!=fn]
    if fn in S_.A:
        yy=[S_.sec_labels(f,len(S_.base[f])) for f in tr];m2,me2=S_.durations(yy)
        c=S_.Clf().fit(np.concatenate([S_.featurize(S_.base[f]) for f in tr]),np.concatenate(yy))
    else:c,m2,me2=clf,mn,mean
    d=S_.decode_all(c,Xf,m2,me2)
    lab=S_.sec_labels(fn,T)
    rowsz=[]
    if gt is not None:rowsz.append(("사람 정답",S_.five(gt,S_.cycles_by_rule(S_.ffill(gt)))))
    rowsz.append(("기존 자동 라벨",S_.five(lab,S_.cycles_by_rule(S_.ffill(lab)))))
    rowsz+= [("구간별 분류만",S_.five(*d["raw"])),("순서 제약 없음",S_.five(*d["free"])),("코스 문법 v1",S_.five(*d["ours"])),("코스 문법 v2(수정)",S_.five(*d["ours2"]))]
    f,ax=plt.subplots(len(rowsz),1,figsize=(14,.75*len(rowsz)+1.2),sharex=True)
    for a,(nm,z) in zip(ax,rowsz):band(a,z,nm)
    ax[-1].set_xlim(0,T/60);ax[-1].set_xlabel("시간(분)")
    h=[Rectangle((0,0),1,1,color=c) for c in COL];f.legend(h,NAMES,loc="upper right",ncol=5,frameon=False,fontsize=9)
    f.suptitle(fn,x=.01,ha="left",fontsize=11);f.savefig(out,dpi=130,bbox_inches="tight");plt.close(f)
    return {k:len(S_.runs(v[0])) for k,v in d.items()}
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures") + os.sep
print(fig(S_.GT_FILE,OUT+"seg_gt_file.png",S_.gt_labels(len(S_.base[S_.GT_FILE]))))
print(fig("190921_1003.mp3",OUT+"seg_C_190921_1003.png"))
print(fig("5.28bed quilt cover2.5KG.mp3",OUT+"seg_B_bedquilt.png"))
