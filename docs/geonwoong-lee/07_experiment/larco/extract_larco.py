import os,struct,zlib,zipfile,sys
B=os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LARCO")
# 1) 센서: 실험실 세탁기만
g=zipfile.ZipFile(os.path.join(B,"general.zip"));n=0
for i in g.infolist():
    p=i.filename
    if p.startswith("laboratory/washing_machine/") and p.endswith(".csv") and ".." not in p:
        t=os.path.join(B,"general",*p.split("/"));os.makedirs(os.path.dirname(t),exist_ok=True)
        open(t,"wb").write(g.read(i));n+=1
g.extract("aggregated_data.csv",os.path.join(B,"general"))
print("sensor csv",n,flush=True)
# 2) 오디오: 잘린 audio.zip에서 완전한 flac만 (로컬 헤더 순서대로)
p=os.path.join(os.environ["USERPROFILE"],"Downloads","audio.zip");size=os.path.getsize(p);k=0
with open(p,"rb") as f:
    while True:
        h=f.read(30)
        if len(h)<30 or h[:4]!=b"PK\x03\x04":break
        sig,ver,flag,comp,mt,md,crc,cs,us,nl,xl=struct.unpack("<IHHHHHIIIHH",h);name=f.read(nl).decode("cp437");ex=f.read(xl)
        if cs==0xFFFFFFFF:
            i=0
            while i+4<=len(ex):
                hid,hl=struct.unpack("<HH",ex[i:i+4])
                if hid==1:us,cs=struct.unpack("<QQ",ex[i+4:i+20])
                i+=4+hl
        start=f.tell()
        if start+cs>size:break
        if not name.endswith(".flac") or ".." in name:f.seek(cs,1);continue
        t=os.path.join(B,*name.split("/"));os.makedirs(os.path.dirname(t),exist_ok=True)
        d=zlib.decompressobj(-15) if comp==8 else None;left=cs;c=0
        with open(t,"wb") as w:
            while left:
                b=f.read(min(left,1<<22));left-=len(b)
                out=d.decompress(b) if d else b;c=zlib.crc32(out,c);w.write(out)
            if d:o=d.flush();c=zlib.crc32(o,c);w.write(o)
        if c!=crc:print("CRC 불일치",name,flush=True)
        k+=1
        if k%25==0:print("audio",k,flush=True)
print("ALLDONE audio",k)
