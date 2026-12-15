import os,csv,numpy as np,soundfile as sf,torch,torchaudio
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
lab={(r["file"],int(r["start_s"])):r["state_new"] for r in csv.DictReader(open(os.path.join(B,"derived","labels_rinse_A.csv"),encoding="utf-8-sig"))}
files=sorted({f for f,_ in lab});mel=torchaudio.transforms.MelSpectrogram(16000,n_fft=1024,hop_length=320,n_mels=64,f_min=20,f_max=8000)
X=[];Y=[];G=[]
import glob
for fn in files:
    p=glob.glob(os.path.join(B,"세탁기*","*","data",fn))[0];n=0
    with sf.SoundFile(p) as f:
        sr=f.samplerate
        while True:
            y=f.read(10*sr,dtype="float32",always_2d=True)
            if len(y)<10*sr:break
            y=torch.from_numpy(y.mean(1))
            if sr!=16000:y=torchaudio.functional.resample(y,sr,16000)
            m=torch.log(mel(y)+1e-8).numpy()
            st=lab.get((fn,n*10))
            if st in("세탁","헹굼"):X.append(np.concatenate([m.mean(1),m.std(1)]));Y.append(st=="헹굼");G.append(fn)
            n+=1
    print(fn,len(X),flush=True)
np.savez("winfeat.npz",X=np.array(X),Y=np.array(Y),G=np.array(G))
