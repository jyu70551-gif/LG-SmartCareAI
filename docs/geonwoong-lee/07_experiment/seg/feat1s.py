import os,sys,csv,glob,numpy as np,soundfile as sf,torch,torchaudio
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
rows=list(csv.DictReader(open(os.path.join(B,"10초_라벨링_결과","labels_10s.csv"),encoding="utf-8-sig")))
A=sorted({r["file"] for r in rows if r["group"].startswith("A_")})
Bg=sorted({r["file"] for r in rows if r["group"].startswith("B_")})[:1]
files=A+Bg+["190921_1003.mp3"]
mel=torchaudio.transforms.MelSpectrogram(16000,n_fft=1024,hop_length=320,n_mels=64,f_min=20,f_max=8000)
os.makedirs("seg/feats",exist_ok=True)
for fn in files:
    p=glob.glob(os.path.join(B,"세탁기*","*","data",fn))[0];out=[]
    with sf.SoundFile(p) as f:
        sr=f.samplerate
        while True:
            y=f.read(10*sr,dtype="float32",always_2d=True)
            if len(y)<sr:break
            y=torch.from_numpy(y.mean(1))
            if sr!=16000:y=torchaudio.functional.resample(y,sr,16000)
            n=len(y)//16000
            m=torch.log(mel(y)+1e-8).numpy()[:,:n*50]
            r=y[:n*16000].reshape(n,16000).pow(2).mean(1).add(1e-10).log().numpy()
            mm=m.reshape(64,n,50)
            out.append(np.concatenate([mm.mean(2).T,mm.std(2).T,r[:,None]],1))
    X=np.concatenate(out).astype(np.float32)
    np.save(os.path.join("seg","feats",fn+".npy"),X);print(fn,X.shape,flush=True)
print("ALLDONE")
