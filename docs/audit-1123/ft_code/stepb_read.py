"""Plan v3 step B: on the frames s250 never matches (stage1/loss_all.jsonl class never_matched) and on the 300 random frames of the subset: share of frames where a
matcher has a VALID window within 2 sigma of the truth (any stage, any inliers), and with >= 100 / >= 138 inliers.  stepb_read.py TAG ..."""
import sys,os,json,math,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import replay as RP
L={(x["set"],x["filename"]):x["cls"] for x in map(json.loads,open("/scratch/yashm.iitp/hif_fine_v1/stage1/loss_all.jsonl"))}
for t in sys.argv[1:]:
    C=collections.defaultdict(lambda:[0,0,0,0,0])
    for f in sorted(os.listdir(RP.RES+"hif_p_"+t)):
        if not f.endswith("_exact.jsonl"): continue
        s=f[:-12]; meta=RP.load_meta(s)
        for x in RP.frames(t,s):
            e=(x.get("debug") or {}).get("exh"); k="never_matched" if L.get((s,x["filename"]))=="never_matched" else "random other"
            c=C[k]; c[0]+=1
            if not e or e.get("error"): c[4]+=1; continue
            m=meta[x["filename"]]; sg=math.hypot(8,3*max(float(m["alt"]),100)/float(m["cam_fx"])); tl,tn=float(m["lat_gtruth"]),float(m["lon_gtruth"])
            best=max([w[1] for r in e["runs"] for w in r["wins"] if w[2] and w[3] is not None and RP.haversine(w[3],w[4],tl,tn)<=2*sg] or [0])
            c[1]+=best>0; c[2]+=best>=100; c[3]+=best>=138
    for k,c in C.items(): print("%-12s %-14s frames %4d | valid window within 2 sigma: %4d (%.0f%%) | >=100 inl: %d | >=138: %d | no log %d"%(t,k,c[0],c[1],100*c[1]/max(c[0],1),c[2],c[3],c[4]))
