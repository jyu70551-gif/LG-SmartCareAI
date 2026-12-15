import csv,os,collections
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LG_audio_data")
lab={(r["file"],int(r["start_s"])):r["state_new"] for r in csv.DictReader(open(os.path.join(B,"derived","labels_rinse_A.csv"),encoding="utf-8-sig"))}
files={f for f,_ in lab}
nwin=collections.Counter(lab.values())
winab=collections.defaultdict(set);cls=collections.defaultdict(collections.Counter);ev=collections.Counter()
for r in csv.DictReader(open("full_events.csv",encoding="utf-8-sig")):
    if r["file"] not in files:continue
    st=lab.get((r["file"],int(r["start_s"])))
    if st is None:continue
    cls[r["label"]][st]+=1;ev[(r["label"],r["normal"])]+=1
    if r["normal"]=="0":winab[st].add((r["file"],int(r["start_s"])))
print("12개 녹음, 10초 구간 수:",dict(nwin))
print("단계별 이상음 구간 비율")
for st in ["급수","세탁","헹굼","불림","탈수","전환","종료(무음)"]:
    n=nwin[st];a=len(winab[st]);print(f"  {st:8s} {n:5d}  {a:4d}  {a/max(1,n)*100:.1f}%")
print("이벤트별 단계 분포")
for c,v in cls.items():print(" ",c,dict(v))
