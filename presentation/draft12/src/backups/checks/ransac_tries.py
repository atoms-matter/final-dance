# Does cv2.findHomography(RANSAC, 8 px, defaults) as used in match_edm.fit recover a true placement at low inlier share?
import cv2, numpy as np, sys
print("OpenCV", cv2.__version__)
rng=np.random.default_rng(0)
def trial(n,w,iters=None,noise=2.3):
    k=int(round(n*w)); a=rng.uniform(-.3,.3); s=rng.uniform(.9,1.1)
    H=np.array([[s*np.cos(a),-s*np.sin(a),rng.uniform(0,60)],[s*np.sin(a),s*np.cos(a),rng.uniform(0,60)],[rng.uniform(-1,1)*5e-5,rng.uniform(-1,1)*5e-5,1]])
    p=rng.uniform([0,0],[640,480],(n,2)); q=np.c_[p,np.ones(n)]@H.T; q=q[:,:2]/q[:,2:]
    q=(np.round(q/8)*8) ; q[k:]=np.round(rng.uniform([0,0],[640,480],(n-k,2))/8)*8
    cv2.setRNGSeed(int(rng.integers(1,2**31-1)))
    kw={} if iters is None else dict(maxIters=iters)
    G,m=cv2.findHomography(p.reshape(-1,1,2),q.reshape(-1,1,2),method=cv2.RANSAC,ransacReprojThreshold=8.0,**kw)
    if G is None: return False,0
    c=np.array([[320,240,1.],[100,100,1],[540,380,1]]); A=c@H.T; B=c@G.T
    e=np.abs(A[:,:2]/A[:,2:]-B[:,:2]/B[:,2:]).max()
    r=np.c_[p,np.ones(n)]@G.T; inl=(((r[:,:2]/r[:,2:]-q)**2).sum(1)<=64).sum()
    return e<16,inl
for n in (1000,):
    for w in (.08,.10,.12,.145,.18,.22,.30,.40):
        r=[trial(n,w) for _ in range(80)]; r2=[trial(n,w,20000) for _ in range(12)]
        print(f"pairs {n} share {w:.3f} true {int(n*w):4d}: default 2000 tries found {np.mean([x[0] for x in r]):.2f} median count {int(np.median([x[1] for x in r]))} | 20000 tries {np.mean([x[0] for x in r2]):.2f}")
