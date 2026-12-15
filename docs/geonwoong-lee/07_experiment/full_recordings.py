import sys,os,csv,json,glob,collections,numpy as np,soundfile as sf,torch,torchaudio
sys.path.insert(0,os.environ.get("SMARTCARE_SERVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "smartcare_server")))
from detector import CLASSES,Detector
det=Detector()
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
data=glob.glob(os.path.join(B,"세탁기*","*","data","*.mp3"))
lab={}
for r in csv.DictReader(open(os.path.join(B,"10초_라벨링_결과","labels_10s.csv"),encoding="utf-8-sig")):
    lab[(r["file"],int(float(r["start_s"])))]=r["state"] or "?"
out=open("full_events.csv","w",encoding="utf-8-sig",newline="");w=csv.writer(out)
w.writerow(["file","start_s","state","label","normal","score","onset","offset"])
summ={}
for p in sorted(data):
    fn=os.path.basename(p)
    with sf.SoundFile(p) as f:
        sr=f.samplerate;n=0;ab=0;cnt=collections.Counter();st=collections.Counter();stab=collections.Counter()
        while True:
            y=f.read(10*sr,dtype="float32",always_2d=True)
            if len(y)<10*sr: break
            y=y.mean(1)
            if sr!=16000: y=torchaudio.functional.resample(torch.from_numpy(y),sr,16000).numpy()
            y=y[:160000]
            ev=det.detect((np.clip(y,-1,1)*32767).astype("<i2").tobytes())
            s=n*10;state=lab.get((fn,s),"(라벨없음)")
            st[state]+=1
            bad=[e for e in ev if not e["normal"]]
            for e in ev:
                w.writerow([fn,s,state,e["label"],int(e["normal"]),e["score"],float(e["onset"]),float(e["offset"])])
                cnt[e["label"]]+=1
            if bad: ab+=1; stab[state]+=1
            n+=1
    summ[fn]={"windows":n,"abnormal_windows":ab,"events":dict(cnt),"abn_by_state":dict(stab),"win_by_state":dict(st)}
    print(fn,n,ab,dict(cnt),flush=True)
json.dump(summ,open("full_summary.json","w",encoding="utf-8"),ensure_ascii=False)
print("ALLDONE",flush=True)
