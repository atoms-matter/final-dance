import json
from PIL import Image
D=json.load(open("px/data.json")); crops={}
for d in D:
    n=f"{d['i']+1:02d}"; fg=Image.open(f"px/fg-{n}.png").convert("RGB"); k=fg.size[0]/1920; out=[]
    for j,r in enumerate(d["imgs"]):
        x,y,w,h=r["x"],r["y"],r["w"],r["h"]; x0,y0=max(0,x),max(0,y); x1,y1=min(1920,x+w),min(1080,y+h)
        if x1-x0<20 or y1-y0<20 or (x1-x0)*(y1-y0)>1920*1080*.6: continue
        f=f"img-{n}-{j}.png"; fg.crop((round(x0*k),round(y0*k),round(x1*k),round(y1*k))).save("px/"+f); out.append(dict(file=f,x=x0,y=y0,w=x1-x0,h=y1-y0))
    crops[n]=out
json.dump(crops,open("px/crops.json","w")); print(sum(len(v) for v in crops.values()),"pictures;", sum(len(d['html'])+len(d['canvas']) for d in D),"text boxes")
