import json,glob,collections,numpy as np
def band(a): return "<150" if a<150 else "150-350" if a<350 else "350-1000" if a<1000 else "1000-2000" if a<2000 else "2000+"
rows=[]
for f in sorted(glob.glob('*_exact.jsonl')):
    s=f.replace('_exact.jsonl','')
    for l in open(f):
        x=json.loads(l); x['set']=s; rows.append(x)
print('frames',len(rows))
# B: rank-1 separability
R=collections.defaultdict(lambda:{'T':[],'F':[]})
for x in rows:
    d=x.get('debug') or {}; e=d.get('coarse_r1_err_m'); f=d.get('fine') or {}
    if e is None: continue
    c=[k for k in f.get('candidates') or [] if k['rank']==1 and k['stage']=='top5' and not k.get('look')]
    if not c: continue
    k=c[0]; lab='T' if e<=128 else 'F' if e>500 else None
    if lab: R[band(float(x['alt']))][lab].append((k['inliers'],k['ok'],k.get('h_scale'),k.get('h_rot')))
print('\n# rank-1 candidate inliers: true place (r1 err<=128) vs false (>500)')
for b in ["<150","150-350","350-1000","1000-2000","2000+"]:
    T=np.array([v[0] for v in R[b]['T']]);F=np.array([v[0] for v in R[b]['F']])
    if len(T)==0: continue
    q=lambda a,p: np.percentile(a,p) if len(a) else float('nan')
    print(f"{b}: T n={len(T)} med {q(T,50):.0f} p10 {q(T,10):.0f} <27 {np.mean(T<27):.2f} <15 {np.mean(T<15):.2f} | F n={len(F)} med {q(F,50):.0f} p99 {q(F,99):.0f} max {F.max() if len(F) else 0} >=15 {np.mean(F>=15) if len(F) else 0:.3f} >=27 {(F>=27).sum() if len(F) else 0}")
    okT=np.mean([v[1] for v in R[b]['T'] if v[0]>=27]) if (T>=27).any() else float('nan')
    sc=[v[2] for v in R[b]['T'] if v[2] and v[0]>=27]; rot=[v[3] for v in R[b]['T'] if v[3] is not None and v[0]>=27]
    if sc: print(f"   true r1 >=27: gate ok {okT:.3f}; h_scale med {np.median(sc):.3f} p10 {np.percentile(sc,10):.3f} p90 {np.percentile(sc,90):.3f}; |rot| med {np.median(np.abs(rot)):.1f} p90 {np.percentile(np.abs(rot),90):.1f}")
# C: answered: stage, points by band, inliers vs points
print('\n# answered: points mix by stage and inliers')
S=collections.Counter(); P=collections.defaultdict(collections.Counter)
for x in rows:
    if x['status']!='match': continue
    f=(x.get('debug') or {}).get('fine') or {}; a=f.get('answer') or {}
    st=a.get('stage') if x.get('why')=='fine' else x.get('why'); S[st]+=1
    inl=a.get('inliers',0) or 0; ib='<27' if inl<27 else '27-49' if inl<50 else '50-99' if inl<100 else '100+'
    P[(x.get('why'),ib)][x['points']]+=1
print(S)
for k in sorted(P,key=str): print(k,dict(sorted(P[k].items())))
print('\n# points mix of fine answers by altitude')
for b in ["<150","150-350","350-1000","1000-2000","2000+"]:
    c=collections.Counter(x['points'] for x in rows if x['status']=='match' and x.get('why')=='fine' and band(float(x['alt']))==b)
    n=sum(c.values()); 
    if n: print(b,n,{k:round(v/n,3) for k,v in sorted(c.items())})
# height match: ray_scale_raw by band
print('\n# h_scale of answer (matched/assumed height) by band and set')
H=collections.defaultdict(list)
for x in rows:
    a=(((x.get('debug') or {}).get('fine') or {}).get('answer') or {})
    hm=a.get('height_match') or {}
    if hm.get('ray_scale_raw') and x.get('why')=='fine': H[(x['set'][:22],band(float(x['alt'])))].append(hm['ray_scale_raw'])
for k in sorted(H): v=np.array(H[k]); print(k,len(v),f"med {np.median(v):.3f} iqr {np.percentile(v,25):.3f}-{np.percentile(v,75):.3f}")
# E: time
print('\n# fine time and candidates')
for b in ["<150","150-350","350-1000","1000-2000","2000+"]:
    t=[x['debug'].get('t_fine') or 0 for x in rows if band(float(x['alt']))==b and x.get('debug')]
    n=[(x['debug'].get('fine') or {}).get('candidates_matched') or 0 for x in rows if band(float(x['alt']))==b and x.get('debug')]
    ua=[x['debug'].get('t_fine') or 0 for x in rows if band(float(x['alt']))==b and x.get('debug') and x['status']!='match']
    if t: print(b,f"t_fine med {np.median(t):.2f} p90 {np.percentile(t,90):.2f} max {max(t):.1f}; cands med {np.median(n):.0f} p90 {np.percentile(n,90):.0f}; unanswered t_fine med {np.median(ua) if ua else 0:.2f}")
