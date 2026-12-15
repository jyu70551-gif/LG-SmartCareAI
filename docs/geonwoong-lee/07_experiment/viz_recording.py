import os,sys,csv,collections,numpy as np,soundfile as sf,torch,torchaudio
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.family"]="Malgun Gothic";plt.rcParams["axes.unicode_minus"]=False
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
FN=sys.argv[1];OUT=sys.argv[2]
p=[os.path.join(r,FN) for r,_,fs in os.walk(B) if FN in fs and r.endswith("data")][0]
lab={}
for r in csv.DictReader(open(os.path.join(B,"10초_라벨링_결과","labels_10s.csv"),encoding="utf-8-sig")):
    if r["file"]==FN:lab[int(float(r["start_s"]))]=r["state"] or "전환/미정"
ev=[r for r in csv.DictReader(open("full_events.csv",encoding="utf-8-sig")) if r["file"]==FN]
# 오디오 → 16k mono
ys=[]
with sf.SoundFile(p) as f:
    sr=f.samplerate
    while True:
        y=f.read(60*sr,dtype="float32",always_2d=True)
        if len(y)==0:break
        y=y.mean(1);ys.append(torchaudio.functional.resample(torch.from_numpy(y),sr,16000).numpy() if sr!=16000 else y)
y=np.concatenate(ys);dur=len(y)/16000
mel=torchaudio.transforms.MelSpectrogram(16000,n_fft=1024,hop_length=320,n_mels=64,f_min=20,f_max=8000)(torch.from_numpy(y))
logmel=torch.log(mel+1e-8).numpy()
spec=torchaudio.transforms.Spectrogram(1024,hop_length=320,power=2)(torch.from_numpy(y)).numpy()
motor=10*np.log10(spec[7:64].sum(0)+1e-12)   # 100~1000Hz
hf=10*np.log10(spec[256:512].sum(0)+1e-12)   # 4~8kHz
def per_sec(x,k=50):
    n=len(x)//k;return x[:n*k].reshape(n,k).mean(1)
mt,hfs=per_sec(motor),per_sec(hf)
COL={"급수":"#257de0","세탁":"#00b894","불림":"#6a4ce2","탈수":"#f47230","종료(무음)":"#9c9c9c","전환/미정":"#d9d9d9","(라벨없음)":"#ededed"}
CL=["inlet_hiss","snag_squeal","coin_hits","unbalance_knock","rattle_buzz","bearing_wear","gear_click"]
KO={"inlet_hiss":"급수음","snag_squeal":"마찰음(끽끽)","coin_hits":"동전","unbalance_knock":"쏠림(쿵)","rattle_buzz":"덜덜","bearing_wear":"베어링","gear_click":"기어(정상)"}
def draw(t0,t1,fig_path,title,hires):
    fig,ax=plt.subplots(4,1,figsize=(15,9.2),sharex=True,gridspec_kw=dict(height_ratios=[2.2,.7,2.6,1.4],hspace=.12))
    a=int(t0*50);b=int(t1*50)
    if hires:
        im=logmel[:,a:b]; ext=[t0/60,t1/60]
    else:
        k=50;m=logmel[:,:logmel.shape[1]//k*k].reshape(64,-1,k).mean(2);im=m[:,int(t0):int(t1)];ext=[t0/60,t1/60]
    ax[0].imshow(im,origin="lower",aspect="auto",extent=ext+[0,64],cmap="Greys",vmin=np.percentile(im,5),vmax=np.percentile(im,99.5))
    ax[0].set_ylabel("주파수\n(멜, 위=고음)",fontsize=9);ax[0].set_yticks([])
    # 단계 라벨
    for s,st in lab.items():
        if s+10<t0 or s>t1:continue
        ax[1].add_patch(Rectangle((s/60,0),10/60,1,color=COL.get(st,"#ededed"),lw=0))
    prev=None;run=None;runs=[]
    for s in sorted(lab):
        if prev is None or lab[s]!=prev[0]:
            if prev:runs.append((prev[0],prev[1],s))
            prev=(lab[s],s)
    if prev:runs.append((prev[0],prev[1],max(lab)+10))
    for st,s0,s1 in runs:
        s0,s1=max(s0,t0),min(s1,t1)
        if s1-s0>(t1-t0)*.04 and st not in("전환/미정",):ax[1].text((s0+s1)/120,.5,st,ha="center",va="center",fontsize=9,color="#111")
    ax[1].set_ylim(0,1);ax[1].set_yticks([]);ax[1].set_ylabel("정답 단계\n(사람 라벨)",fontsize=9)
    # 모델 이벤트
    for r in ev:
        s=int(r["start_s"]);on=s+float(r["onset"]);off=s+float(r["offset"])
        if off<t0 or on>t1:continue
        i=CL.index(r["label"]);st=r["state"]
        bad=(r["label"]=="inlet_hiss" and st!="급수")
        ax[2].add_patch(Rectangle((on/60,i-.35),max(off-on,1.0)/60,.7,color="#ec4647" if bad else "#333",lw=0))
    ax[2].set_ylim(-.6,len(CL)-.4);ax[2].set_yticks(range(len(CL)));ax[2].set_yticklabels([KO[c] for c in CL],fontsize=9)
    ax[2].invert_yaxis();ax[2].grid(axis="y",lw=.4,color="#ddd");ax[2].set_ylabel("모델이 검출한 이벤트",fontsize=9)
    ax[2].text(.995,.02,"■ 빨강 = 급수음인데 정답 단계가 급수가 아님    ■ 검정 = 그 외 검출",transform=ax[2].transAxes,ha="right",va="bottom",fontsize=8.5,color="#444")
    # 통돌이/고음
    tt=(np.arange(len(mt))+.5)/60
    ax[3].plot(tt,mt,color="#6a4ce2",lw=1.1,label="모터 대역 100~1000Hz (통 회전)")
    ax[3].plot(tt,hfs,color="#257de0",lw=1.1,label="고음 대역 4~8kHz (물·쉬익)")
    ax[3].set_ylim(top=ax[3].get_ylim()[1]+14);ax[3].set_ylabel("소리 세기(dB)",fontsize=9);ax[3].legend(loc="upper right",fontsize=8.5,ncol=2,frameon=False)
    ax[3].set_xlabel("시간(분)");ax[3].set_xlim(t0/60,t1/60)
    for x in ax:x.spines[["top","right"]].set_visible(False)
    fig.suptitle(title,fontsize=12,x=.01,ha="left");fig.savefig(fig_path,dpi=130,bbox_inches="tight");plt.close(fig)
draw(0,dur,OUT+"_overview.png",f"{FN} — 녹음 전체({dur/60:.0f}분): 정답 단계 vs 모델 검출",False)
# 확대: 탈수 단계에서 검출된 급수음 주변
c=[r for r in ev if r["label"]=="inlet_hiss" and r["state"]=="탈수"]
print("탈수 중 급수음 검출 수",len(c))
if c:
    s=int(c[0]["start_s"]);t0=max(0,s-90);t1=min(dur,s+90)
    draw(t0,t1,OUT+"_zoom.png",f"{FN} — 확대 {t0/60:.1f}~{t1/60:.1f}분: 탈수 중 급수음 검출 지점",True)
    print("zoom",t0,t1)
