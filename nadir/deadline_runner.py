"""Ported from Ideaforge overnight-2026-10-27/work/runtime/deadline_runner.py (tests: tests/test_deadline.py), with the output schema isolated in ONE adapter (to_row, FIELDS).

Sequential offline deadline supervisor with a replaceable inference engine.

An engine factory(reference_folder, config) returns an object implementing
infer(query, seconds_remaining, emit_verified). Worker startup is separately
reported; it is never hidden inside the reported per-query inference latency.
The engine must emit only predictions that have passed its acceptance policy.
"""
import csv,importlib,json,math,multiprocessing as mp,os,time,uuid
from pathlib import Path

# ---- the output schema: the ONLY place that knows the row format (the official one is not released yet; this is provisional) ----------------------------------------
FIELDS=['name','status','latitude','longitude','confidence']

def to_row(value,name):
    """Engine result -> one output row. Anything but a finite, in-range matched position is a no_match row."""
    reject={'name':name,'status':'no_match','latitude':'','longitude':'','confidence':''}
    if not isinstance(value,dict) or value.get('status')!='matched':return reject
    try:
        lat=float(value['latitude']);lon=float(value['longitude']);conf=value.get('confidence','')
        if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat)>90 or abs(lon)>180:return reject
        if conf!='' and not math.isfinite(float(conf)):return reject
    except (KeyError,TypeError,ValueError):return reject
    return {'name':name,'status':'matched','latitude':lat,'longitude':lon,'confidence':conf}

prediction=to_row  # name used by the ported tests / callers
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def _worker(conn,factory,reference,config):
    try:
        module,func=factory.rsplit(':',1);engine=getattr(importlib.import_module(module),func)(reference,config)
        conn.send({'kind':'ready'})
    except Exception as exc:
        conn.send({'kind':'startup_error','type':type(exc).__name__});return
    while True:
        try:msg=conn.recv()
        except EOFError:return
        if msg is None:return
        ident=msg['id'];deadline=msg['deadline']
        def emit(value):conn.send({'kind':'proposal','id':ident,'value':value})
        try:
            value=engine.infer(msg['query'],lambda:max(0.,deadline-time.monotonic()),emit)
            conn.send({'kind':'result','id':ident,'value':value})
        except Exception as exc:
            conn.send({'kind':'error','id':ident,'type':type(exc).__name__})

class Supervisor:
    def __init__(self,factory,reference,config=None,budget=28.,startup_timeout=120.):
        self.factory=factory;self.reference=str(reference);self.config=config or {};self.budget=budget;self.startup_timeout=startup_timeout;self.process=None;self.conn=None;self.events=[]
        if budget<=0 or startup_timeout<=0:raise ValueError('Positive timeouts required')
    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                try:self.conn.send(None)
                except (BrokenPipeError,OSError):pass
                self.process.join(.05)
            if self.process.is_alive():self.process.terminate();self.process.join(.4)
            if self.process.is_alive():self.process.kill();self.process.join(.4)
            self.conn.close();self.process=None;self.conn=None
    def start(self):
        self.close();ctx=mp.get_context('spawn');parent,child=ctx.Pipe();t0=time.monotonic()
        self.process=ctx.Process(target=_worker,args=(child,self.factory,self.reference,self.config));self.process.start();child.close();self.conn=parent
        try:
            if not parent.poll(self.startup_timeout):raise TimeoutError('Engine startup deadline')
            msg=parent.recv()
            if msg.get('kind')!='ready':raise RuntimeError('Engine startup failed: '+msg.get('type','unknown'))
            self.events.append({'startup_s':time.monotonic()-t0,'pid':self.process.pid})
        except Exception:self.close();raise
    def infer(self,query):
        name=str(query.get('name',''));best=prediction(None,name);reason='completed';debug=None
        if self.process is None:
            try:self.start()
            except Exception as exc:return best,{'reason':'startup_failure','error_type':type(exc).__name__,'inference_s':0.}
        ident=uuid.uuid4().hex;t0=time.monotonic();deadline=t0+self.budget
        try:
            self.conn.send({'id':ident,'query':query,'deadline':deadline})
            while True:
                remaining=deadline-time.monotonic()
                if remaining<=0 or not self.conn.poll(max(0.,remaining)):
                    reason='timeout';self.close();break
                msg=self.conn.recv()
                if msg.get('id')!=ident:continue
                if msg['kind'] in ('proposal','result'):
                    p=prediction(msg.get('value'),name)
                    if isinstance(msg.get('value'),dict) and msg['value'].get('debug') is not None:debug=msg['value']['debug']
                    if p['status']=='matched':best=p
                    if msg['kind']=='result':break
                elif msg['kind']=='error':reason='engine_error';break
        except (EOFError,BrokenPipeError,OSError):reason='worker_crash';self.close()
        return best,{'reason':reason,'inference_s':time.monotonic()-t0,**({'debug':debug} if debug is not None else {})}

def _resume(queries,tmp,log):
    """Rows already done in an earlier interrupted run: the longest prefix of queries whose CSV row AND timing line both exist (names must match, in order). Anything after is redone."""
    if not tmp.exists() or not log.exists():return [],[]
    rows=list(csv.DictReader(tmp.open()));logs=[json.loads(l) for l in log.read_text().splitlines() if l.strip().endswith('}')]
    n=0
    while n<min(len(rows),len(logs),len(queries)) and rows[n]['name']==queries[n].get('name','') and logs[n]['name']==rows[n]['name']:n+=1
    return rows[:n],logs[:n]

def run_manifest(queries,factory,reference,output,config=None,budget=28.,startup_timeout=120.,resume=True):
    """One CSV row per query in order. The partial CSV (<output>.partial) and its per-image log (<output>.partial.log, jsonl) grow after every image and fsync, so an interrupted run
    resumes after its last complete image (resume=True); the finished CSV is moved into place only when every query is done."""
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix(output.suffix+'.partial');log=output.with_suffix(output.suffix+'.partial.log');meta=output.with_suffix(output.suffix+'.partial.startup')
    done,logs=_resume(queries,tmp,log) if resume else ([],[])
    old_events=json.loads(meta.read_text()) if done and meta.exists() else []
    supervisor=Supervisor(factory,reference,config,budget,startup_timeout)
    try:
        with tmp.open('w',newline='') as f,log.open('w') as lg:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
            for r,l in zip(done,logs):writer.writerow(r);lg.write(json.dumps(l)+'\n')
            f.flush();lg.flush()
            for query in queries[len(done):]:
                result,timing=supervisor.infer(query);writer.writerow(result);f.flush();os.fsync(f.fileno());entry={'name':query.get('name',''),**timing};logs.append(entry)
                lg.write(json.dumps(entry)+'\n');lg.flush();os.fsync(lg.fileno());meta.write_text(json.dumps(old_events+supervisor.events))
        os.replace(tmp,output)
        for x in (log,meta):x.unlink(missing_ok=True)
    finally:supervisor.close()
    return {'rows':logs,'startup_events':old_events+supervisor.events,'resumed_images':len(done),'schema':'provisional; map to official schema when released'}

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--reference',required=True);a.add_argument('--input',required=True,help='Folder containing truth-free queries.json list');a.add_argument('--output',required=True);a.add_argument('--engine',required=True,help='module:factory');a.add_argument('--config');a.add_argument('--budget',type=float,default=28.);v=a.parse_args()
    queries=json.loads((Path(v.input)/'queries.json').read_text());config=json.loads(Path(v.config).read_text()) if v.config else {}
    report=run_manifest(queries,v.engine,v.reference,v.output,config,v.budget);Path(v.output+'.timing.json').write_text(json.dumps(report,indent=2))
