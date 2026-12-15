import collections,os,zipfile
g=zipfile.ZipFile(os.path.join(os.environ["USERPROFILE"],"Desktop","3rd Project","LARCO","general.zip"))
sens={}
for i in g.infolist():
    p=i.filename.split("/")
    if len(p)>=5 and p[0]=="laboratory" and p[1]=="washing_machine" and p[-1].endswith(".csv"):
        sens[p[-1][:-4]]=(p[2],p[3])
c=collections.Counter(sens.values())
print("실험실 세탁기 센서",len(sens))
for k,v in sorted(c.items()):print("  ",v,k)
# audio.zip 완전 파일 목록 (로컬 헤더)
import struct
p=os.path.join(os.environ["USERPROFILE"],"Downloads","audio.zip");size=os.path.getsize(p);aud=set()
with open(p,"rb") as f:
    while True:
        h=f.read(30)
        if len(h)<30 or h[:4]!=b"PK\x03\x04":break
        sig,ver,flag,comp,mt,md,crc,cs,us,nl,xl=struct.unpack("<IHHHHHIIIHH",h);name=f.read(nl).decode("cp437","replace");ex=f.read(xl)
        if cs==0xFFFFFFFF:
            i=0
            while i+4<=len(ex):
                hid,hl=struct.unpack("<HH",ex[i:i+4])
                if hid==1:us,cs=struct.unpack("<QQ",ex[i+4:i+20])
                i+=4+hl
        f.seek(cs,1)
        if f.tell()<=size and name.endswith(".flac"):aud.add(os.path.basename(name)[:-5])
both=[k for k in sens if k in aud]
print("녹음+센서 짝",len(both))
for k,v in sorted(collections.Counter(sens[k] for k in both).items()):print("  ",v,k)
print("센서 있는데 녹음 없음",len([k for k in sens if k not in aud]))
