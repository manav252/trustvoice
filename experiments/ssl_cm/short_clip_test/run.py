"""Same clips, different handling: does repeating a short clip to fill 4 s cause the false alarms?"""
import sys, random, numpy as np, torch
from pathlib import Path
sys.path.insert(0,"/home/user/tv-main/scripts")
import eval_ssl_cm as m
run=sys.argv[1]; D=Path("/home/user/data"); SR=16000
sc=m.Scorer(D/f"models/ssl_cm_{run}/best.pt",2)
def fwd(x):
    with torch.no_grad(): return sc.model(torch.from_numpy(x[None].astype(np.float32))).item()
tile=lambda x:m.S.crop(x,None)
pad=lambda x:np.pad(x,(0,max(0,64000-len(x))))
def noise(x,db=-55): return x+np.random.default_rng(1).normal(0,10**(db/20),len(x)).astype(np.float32)
R=Path("/home/user/tv-main/experiments/ssl_cm/v1")
rows=lambda s:[l.split("\t") for l in (R/s/"scores.tsv").read_text().splitlines()[1:]]
rng=random.Random(7); out=open(Path(__file__).parent/f"interv_{run}.tsv","x")
def emit(g,i,c,z): out.write(f"{g}\t{i}\t{c}\t{z:.4f}\n"); out.flush()
cl=[(r[0],np.load(D/"HiFiTTS_clean_en"/r[2]/r[0]).astype(np.float32)/32768) for r in rows("clean_en")]
sets={"clean_short":rng.sample([c for c in cl if len(c[1])<=2*SR],40),"clean_long":rng.sample([c for c in cl if len(c[1])>=4.5*SR],30)}
it=rows("itw"); rng.shuffle(it)
for lab,k in (("1","itw_fake_short"),("0","itw_real_short")):
    s=[]
    for r in it:
        if r[1]!=lab: continue
        x=m.decode(D/"InTheWild/wavs"/r[0])
        if len(x)<=2.5*SR: s.append((r[0],x))
        if len(s)==40: break
    sets[k]=s
for g,cs in sets.items():
    for i,x in cs:
        if g=="clean_long":
            o=len(x)//2-SR; y=x[o:o+int(1.2*SR)]
            emit(g,i,"4s_centre",fwd(tile(x))); emit(g,i,"cut1.2s_tile",fwd(tile(y))); emit(g,i,"cut1.2s_native",fwd(y))
        else:
            emit(g,i,"tile",fwd(tile(x))); emit(g,i,"native",fwd(x)); emit(g,i,"pad",fwd(pad(x)))
            if g=="clean_short": emit(g,i,"tile+noise-55dB",fwd(noise(tile(x))))
print("done")
