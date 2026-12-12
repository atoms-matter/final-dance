# 250 pairs on LoFTR's 8 px grid + 60 % wrong pairs; right pairs spread over the whole photo, one half, or one corner. Centre error of the fitted placement.
import cv2,numpy as np
rng=np.random.default_rng(1)
def t(box,n=250,bad=350):
    a=rng.uniform(-.2,.2); s=rng.uniform(.95,1.05)
    H=np.array([[s*np.cos(a),-s*np.sin(a),60],[s*np.sin(a),s*np.cos(a),60],[rng.uniform(-3e-5,3e-5),rng.uniform(-3e-5,3e-5),1]])
    p=rng.uniform([0,0],[640*box[0],480*box[1]],(n,2)); q=np.c_[p,np.ones(n)]@H.T; q=q[:,:2]/q[:,2:]; q=np.round(q/8)*8
    P=np.r_[p,rng.uniform([0,0],[640,480],(bad,2))]; Q=np.r_[q,np.round(rng.uniform([0,0],[760,600],(bad,2))/8)*8]
    cv2.setRNGSeed(int(rng.integers(1,2**31-1))); G,_=cv2.findHomography(P.reshape(-1,1,2),Q.reshape(-1,1,2),cv2.RANSAC,8.0)
    c=np.array([320,240,1.]); A=H@c; B=G@c; e=np.hypot(*(A[:2]/A[2]-B[:2]/B[2]))
    k=np.array([[0,0],[640,0],[640,480],[0,480.]]); o=cv2.perspectiveTransform(k[None],G)[0]
    ar=cv2.contourArea(o.astype(np.float32))/(640*480*s*s); cv=cv2.isContourConvex(o.astype(np.float32).reshape(-1,1,2))
    return e,(not cv) or not .2<ar<5
for nm,b in (("whole photo",(1,1)),("one half",(.5,1)),("one corner, a quarter",(.5,.5)),("one corner, a ninth",(1/3,1/3))):
    r=[t(b) for _ in range(200)]; e=np.array([x[0] for x in r]); print(nm,"centre error px median",e.mean().round(2),np.median(e).round(2),"p95",np.percentile(e,95).round(1),"rejected by shape",np.mean([x[1] for x in r]))
