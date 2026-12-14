"""Test two actual independent HTTP processes, no official requests."""
import json, subprocess, sys, time, urllib.request, socket
from pathlib import Path
from rules import validate

ROOT=Path(__file__).resolve().parents[1]
HAND='RJ SA SA SK HK CK SQ SQ SJ HJ CJ S10 H10 D10 C10 S7 S7 H7 H7 D7 S6 D6 C6 C5 D3 D3 C3'.split()
def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
def call(p,path,data=None):
    body=json.dumps(data).encode() if data is not None else None
    req=urllib.request.Request(f'http://127.0.0.1:{p}{path}',data=body,headers={'Content-Type':'application/json; charset=utf-8'})
    with urllib.request.urlopen(req,timeout=2) as r:
        assert r.status==200
        return json.load(r)
def main():
    ports=[port(),port()];procs=[];results=[]
    try:
        for i,p in enumerate(ports):
            procs.append(subprocess.Popen([sys.executable,str(ROOT/'server.py'),'--host','127.0.0.1','--port',str(p),'--instance',f'agent-{i+1}','--log-level','WARNING']))
        assert procs[0].pid!=procs[1].pid
        for i,p in enumerate(ports):
            # CPU-only PyTorch and checkpoint loading happen before the socket opens.
            for _ in range(400):
                if procs[i].poll() is not None:raise RuntimeError('server exited during startup')
                try: health=call(p,'/health');break
                except OSError:time.sleep(.05)
            else:raise RuntimeError('startup failed')
            assert health['instance']==f'agent-{i+1}'
            assert health['profile']=='danlm'
            seat=('S','N')[i];order=('E','N','W') if seat=='S' else ('W','S','E')
            req={'round':0,'stage':'CHECK','game_no':0,'seq':0,'seat':seat,'hand':HAND,'current_trick':[{'seat':s,'action':'pass','cards':None,'card_type':None} for s in order],'finished':[],'level':'2'}
            t=time.monotonic();res=call(p,'/act',req);ms=(time.monotonic()-t)*1000;assert validate(HAND,res,None) is None;assert ms<2000
            req.update(stage='DEBUG',game_no=1,seq=1)
            res=call(p,'/act',req);assert validate(HAND,res,None) is None
            cb={k:req[k] for k in ('round','stage','game_no','seq','seat')};cb.update(success=True,reason=None,message='出牌成功');assert call(p,'/callback',cb)['ok']
            results.append({'instance':health['instance'],'pid':procs[i].pid,'port':p,'check_ms':round(ms,2),'valid':True,'callback':200})
        print(json.dumps(results,ensure_ascii=False,indent=2))
    finally:
        for proc in procs:
            proc.terminate();proc.wait(timeout=5)
if __name__=='__main__':main()
