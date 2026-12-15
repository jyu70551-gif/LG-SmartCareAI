import os,glob,numpy as np,soundfile as sf,torch,torchaudio
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
mel=torchaudio.transforms.MelSpectrogram(16000,n_fft=1024,hop_length=320,n_mels=64,f_min=20,f_max=8000)
for p in sorted(glob.glob(os.path.join(B,"세탁기*","*","data","*.mp3"))):
    fn=os.path.basename(p);o=os.path.join("seg","feats",fn+".npy")
    if os.path.exists(o):continue
    out=[]
    with sf.SoundFile(p) as f:
        sr=f.samplerate
        while True:
            y=f.read(10*sr,dtype="float32",always_2d=True)
            if len(y)<sr:break
            y=torch.from_numpy(y.mean(1))
            if sr!=16000:y=torchaudio.functional.resample(y,sr,16000)
            n=len(y)//16000;m=torch.log(mel(y)+1e-8).numpy()[:,:n*50]
            r=y[:n*16000].reshape(n,16000).pow(2).mean(1).add(1e-10).log().numpy();mm=m.reshape(64,n,50)
            out.append(np.concatenate([mm.mean(2).T,mm.std(2).T,r[:,None]],1))
    np.save(o,np.concatenate(out).astype(np.float32));print(fn,flush=True)
print("ALLDONE")
