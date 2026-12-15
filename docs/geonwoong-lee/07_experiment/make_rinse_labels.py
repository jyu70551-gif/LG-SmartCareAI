"""[규칙 고정] A그룹(신뢰도 높음)만. 60초 이상 이어진 첫 탈수 이전의 '세탁'=세탁, 이후의 '세탁'=헹굼. 나머지 라벨 그대로."""
import csv,os,collections,json
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
src=os.path.join(B,"10초_라벨링_결과","labels_10s.csv")
rows=[r for r in csv.DictReader(open(src,encoding="utf-8-sig")) if r["group"].startswith("A_")]
byf=collections.defaultdict(list)
for r in rows:byf[r["file"]].append(r)
out=[];rep={}
for fn,rs in byf.items():
    rs.sort(key=lambda r:int(float(r["start_s"])))
    # 60초 이상 이어진 탈수 구간의 시작 시각 찾기
    first=None;run=0;start=None
    for r in rs:
        if r["state"]=="탈수":
            if run==0:start=int(float(r["start_s"]))
            run+=1
            if run>=6 and first is None:first=start
        else:run=0
    seen=lambda s:first is not None and s>=first
    for r in rs:
        s=int(float(r["start_s"]));st=r["state"] or "전환"
        new=("헹굼" if seen(s) else "세탁") if st=="세탁" else st
        out.append(dict(file=fn,start_s=s,state_orig=st,state_new=new))
    # 블록 요약
    blocks=[];
    for o in [x for x in out if x["file"]==fn]:
        if blocks and blocks[-1][0]==o["state_new"]:blocks[-1][1]+=10
        else:blocks.append([o["state_new"],10])
    sig=[(b[0],b[1]) for b in blocks if b[1]>=30 and b[0]!="전환"]
    wash=sum(b[1] for b in blocks if b[0]=="세탁");rinse=sum(b[1] for b in blocks if b[0]=="헹굼")
    rinse_blocks=[b[1] for b in blocks if b[0]=="헹굼" and b[1]>=30]
    spins=sum(1 for b in blocks if b[0]=="탈수" and b[1]>=60)
    rep[fn]=dict(first_spin_s=first,spin_blocks=spins,wash_s=wash,rinse_s=rinse,n_rinse_blocks=len(rinse_blocks))
    print(fn,rep[fn],flush=True)
os.makedirs(os.path.join(B,"derived"),exist_ok=True)
with open(os.path.join(B,"derived","labels_rinse_A.csv"),"w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(collections.Counter(o["state_new"] for o in out))
