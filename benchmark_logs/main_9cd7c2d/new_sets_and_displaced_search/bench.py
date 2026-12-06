import csv, hashlib, io, json, math, os, select, subprocess, sys, time
from pathlib import Path
from pyproj import Geod
from pygeomag import GeoMag
root=Path.cwd()
name, index, count = sys.argv[1:]
index, count = int(index), int(count)
case=root/'cases'/name
spec=json.loads((case/'case.json').read_text())
with open(spec['metadata']) as f: rows={r['filename']:r for r in csv.DictReader(f)}
keys=(case/'keys').read_text().split()[index::count]
assert keys
g=Geod(ellps='WGS84')
wmm=GeoMag(coefficients_file=str(root/'engine/pygeomag/wmm/WMM_2025.COF'))
directory=root/'results'/name
directory.mkdir(parents=True, exist_ok=True)
done=directory/f'{index}.done'
if done.exists(): sys.exit(0)
try:
    os.close(os.open(str(directory/f"{index}.claim"), os.O_CREAT|os.O_EXCL))
except FileExistsError:
    sys.exit(0)
def read(p, seconds):
    if not select.select([p.stdout],[],[],seconds)[0]: raise TimeoutError(seconds)
    val=p.stdout.readline()
    if not val: raise RuntimeError(f'server exited {p.poll()}')
    return val.strip()
def send(p, values):
    buf=io.StringIO()
    csv.writer(buf,lineterminator='\n').writerow(values)
    p.stdin.write(buf.getvalue())
    p.stdin.flush()
with (directory/f'{index}.log').open('w') as log, (directory/f'{index}.jsonl').open('w',buffering=1) as dest:
    t=time.monotonic()
    p=subprocess.Popen(['sh',str(root/'engine/run'),'serve',str(case/'config.json')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
    try:
        assert read(p,600)=='READY'
        print(name,index,'READY',round(time.monotonic()-t,2),flush=True)
        names=[k for k in rows[keys[0]] if 'gtruth' not in k and k!='alt_true']
        send(p,names)
        for k in keys:
            row=rows[k].copy()
            is_real_dev=name in {'d1','dev2'}
            salts=('e2e-radius','e2e-angle') if is_real_dev else ('r','t')
            def u(salt):
                data=(salt+k).encode() if is_real_dev else (salt+k).encode()
                return int.from_bytes(hashlib.sha256(data).digest()[:8],'big')/2**64
            lon,lat,_=g.fwd(float(row['lon_gtruth']),float(row['lat_gtruth']),360*u(salts[1]),(5500+2000*u(salts[0])) if spec.get('negative') else 5000*math.sqrt(u(salts[0])))
            row['lon_sc'],row['lat_sc']=lon,lat
            if spec['synthetic']:
                row['yaw']=(float(row['yaw'])-wmm.calculate(glat=lat,glon=lon,alt=.2,time=2025.).d)%360
            t=time.monotonic()
            send(p,[row[k] for k in names])
            result=next(csv.reader([read(p,35)]))
            elapsed=time.monotonic()-t
            assert len(result)==6 and result[:2]==['RESULT',k] and result[2] in {'match','no_match'},result
            error=None
            points=0
            if result[2]=='match':
                error=g.inv(float(row['lon_gtruth']),float(row['lat_gtruth']),float(result[4]),float(result[3]))[2]
                sigma=math.hypot(8,3*max(float(row.get('alt_true') or row['alt']),100)/float(row['cam_fx']))
                points=next((v for n,v in [(1,10),(2,6),(4,3),(8,0)] if error<=n*sigma),-20)
            dest.write(json.dumps(dict(key=k,result=result,seconds=elapsed,error=error,points=points if elapsed<=30 else 0))+'\n')
        p.stdin.close()
        assert p.wait(timeout=40)==0
        done.touch()
    finally:
        if p.poll() is None: p.terminate()
