import pandas as pd, numpy as np, json, sys
R=pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sys.argv[1:]])
sp=pd.read_csv("stage0/pipeline_sets_split.csv").set_index("set")
if "skip" in R: print("skips:", R.skip.value_counts().to_dict()); R=R[R.skip.isna()]
R["clear"]=R.top/R.second>=1.2
for s,d in R.groupby("set"):
    q=d[d.clear]
    if len(q)==0: print("%-50s %-5s n %3d clear 0"%(s,sp.split[s],len(d))); continue
    me,mn=q.de_m.median(),q.dn_m.median(); g=q.g.median(); dist=np.hypot(q.de_m-me,q.dn_m-mn)/q.g
    a,b=q.iloc[0::2],q.iloc[1::2]
    sh=np.hypot(a.de_m.median()-b.de_m.median(),a.dn_m.median()-b.dn_m.median())/g if len(q)>=10 else np.nan
    sig=np.hypot(8,3*d.h.median()/200.27)
    print("%-50s %-5s n %4d clear %4d g %.2f shift %5.1f m (%4.1f px, %.2f sig) within5px %.2f splithalf %.2f px"%(s[:50],sp.split[s],len(d),len(q),g,np.hypot(me,mn),np.hypot(me,mn)/g,np.hypot(me,mn)/sig,(dist<=5).mean(),sh))
