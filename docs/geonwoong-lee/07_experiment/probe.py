import sys,glob,os,numpy as np,torch
sys.argv=['x','12','/dev/null']
src=open('measure_baseline.py',encoding='utf-8').read().split('rows = []')[0]
exec(src)
def probs(y):
    with torch.inference_mode():
        return torch.sigmoid(det.net(det.input_features(pcm(y))))[0].numpy()
sp=[load10(f) for f in pick('탈수')];wa=[load10(f) for f in pick('급수')]
for gain in [0.5,1,2,4]:
    mB=[];mC=[];mW=[]
    for k,s in enumerate(sp):
        w=wa[k%len(wa)][:64000];mix=s.copy()
        g=gain*np.sqrt((s**2).mean())/np.sqrt((w**2).mean()+1e-12)
        mix[48000:112000]+=g*w
        pb=probs(s);pc=probs(np.clip(mix,-1,1))
        mB.append(pb[:,0].max());mC.append(pc[:,0].max())
    print('gain',gain,'inlet_hiss max prob  탈수:',round(float(np.mean(mB)),3),' 탈수+급수:',round(float(np.mean(mC)),3), ' 급수 단독:',round(float(np.mean([probs(w)[:,0].max() for w in wa])),3))
