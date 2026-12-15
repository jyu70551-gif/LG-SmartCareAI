import os,sys,csv,json,numpy as np,soundfile as sf
sys.path.insert(0,os.environ.get("SMARTCARE_SERVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "smartcare_server")))
from detector import Detector
det=Detector()
D=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data","10초_라벨링_결과","SED_합성데이터셋_v3")
out={}
for k,r in enumerate(csv.DictReader(open(os.path.join(D,"meta","clips_test.csv"),encoding="utf-8-sig"))):
    y,sr=sf.read(os.path.join(D,"audio","test",r["filename"]),dtype="float32")
    y=np.pad(y[:160000],(0,max(0,160000-len(y))))
    ev=det.detect((np.clip(y,-1,1)*32767).astype("<i2").tobytes())
    out[r["filename"]]=[dict(label=e["label"],onset=float(e["onset"]),offset=float(e["offset"])) for e in ev]
    if k%200==0:print(k,flush=True)
json.dump(out,open("seg/test_clip_events.json","w"));print("ALLDONE")
