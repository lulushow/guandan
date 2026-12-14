"""One approved DEBUG submission for this release. No credentials are saved."""
from argparse import ArgumentParser
from getpass import getpass
from hashlib import sha256
from http.client import HTTPSConnection
from io import BytesIO
import json
from pathlib import Path
import ssl
import sys
from urllib.parse import urlsplit
from time import sleep
from urllib.request import HTTPSHandler, ProxyHandler, build_opener
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from review import arena
from review.sparring.pairs import verify_sessions, summary


HOST = "111.170.16.180"
PIN = "77399db05cb53e3b2075a29d9a3d21a9337351208e105709136f2e611ffd293f"
RECEIPT = ROOT/"review/.arena-pending.json"
RECORD = HERE/"p0-debug.json"


def pin_platform():
    if arena.API != "https://"+HOST+"/api/v1":
        raise ValueError("Unexpected platform")
    cert = ssl.get_server_certificate((HOST,443),timeout=12)
    if sha256(ssl.PEM_cert_to_DER_cert(cert)).hexdigest() != PIN:
        raise ValueError("Platform certificate changed")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cadata=cert)
    ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN

    class PinnedConnection(HTTPSConnection):
        def connect(self):
            super().connect()
            if self.host != HOST or self.port != 443 or sha256(self.sock.getpeercert(True)).hexdigest() != PIN:
                print("Host check",self.host==HOST,self.port==443,
                      "pin check",sha256(self.sock.getpeercert(True)).hexdigest()==PIN)
                self.close()
                raise ValueError("Refusing unpinned platform certificate")

    class PinnedHandler(HTTPSHandler):
        def https_open(self, req):
            return self.do_open(PinnedConnection,req,context=ctx)

    arena.build_opener = lambda *handlers: build_opener(*handlers,ProxyHandler({}),PinnedHandler())
    page = arena.fetch("https://"+HOST+"/login",timeout=12)
    if not page:
        raise ValueError("No platform login page")
    print("Verified platform certificate, IP and HTTPS endpoint",flush=True)


def main():
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["test","play","sync","inspect"])
    args=parser.parse_args()
    pin_platform()
    if args.mode=="test":
        return
    if args.mode=="play" and (RECORD.exists() or RECEIPT.exists()):
        raise RuntimeError("Previous submission found, sync only")
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive login required")
    token = arena.api_json("/auth/login",{"username":"chenlu","password":getpass("Platform password: ")})["token"]
    root = "/teams/" + arena.TEAM
    def status():
        t = arena.api_json(root,token=token)
        if t["teamId"] != arena.TEAM:
            raise ValueError("Wrong team")
        print("TEAM", t["teamId"],"used",t["debugUsed"],"limit",t["debugLimit"],
              "canDebug", t["canDebug"],"check",t["checkStatus"],flush=True)
        for ep in t["endpoints"]:
            url=urlsplit(ep["url"])
            print("endpoint",url.scheme,url.hostname,url.port,repr(url.path[:90]),
                  "query?",bool(url.query),"fields",sorted(ep), flush=True)
        return t

    def export():
        return arena.fetch(arena.API+root+"/exports",
            {"matchIds":[],"all":True,"includeSteps":True,"includeDebug":True},token,timeout=90)

    def latest(payload):
        with ZipFile(BytesIO(payload)) as z:
            name, = [n for n in z.namelist() if n.endswith("/matches.json")]
            matches = json.loads(z.read(name))["matches"]
        return {m["debugId"] for m in matches if m.get("debugId")}

    t=status()
    if args.mode=="inspect":
        print("team keys", sorted(t))
        for ep in t["endpoints"]:
            print({k:v for k,v in ep.items() if k in ("slot","status","seat","agentNo","port","name","label","checkStatus","protocol","enabled","active")})
        snap=export()
        with ZipFile(BytesIO(snap)) as z:
            name, = [n for n in z.namelist() if n.endswith("/matches.json")]
            matches = json.loads(z.read(name))["matches"]
        for match in matches[:2]:
            print("export",match.get("debugId"),match.get("seriesGames"),match.get("status"),
                  [(g["gameNo"],g["gameId"],g["status"],g["mySeats"]) for g in match.get("games",[])])
        return
    if args.mode=="play":
        if not t["canDebug"] or t["debugUsed"]>=t["debugLimit"] or t["checkStatus"]!="PASSED":
            raise RuntimeError("No available debugging or check not passed")
        print("Verifying public health and starting export snapshot",flush=True)
        for u,i in arena.ENDPOINTS.items():
            h=json.loads(arena.fetch(u+"/health",timeout=2))
            if (h["status"],h["instance"],h["profile"])!=("ok",i,"danlm"):
                raise ValueError("Unhealthy registered instance")
            print("health",i,h["profile"],h["status"],flush=True)
        prev=sorted(latest(export()))
        info=dict(used_before=t["debugUsed"], previous=prev,debug_id=None)
        with RECORD.open("x",encoding="utf8") as f:
            json.dump(info,f)
        try:
            info["debug_id"]=arena.play_one(t,token,receipt=RECEIPT)
            RECORD.write_text(json.dumps(info),encoding="utf8")
            print("Submitted",info["debug_id"],flush=True)
        except Exception as exc:
            print("No retry. Submission status:",type(exc).__name__,str(exc)[:130],flush=True)
        t=status()
    else:
        info=json.loads(RECORD.read_bytes())
    for delay in (0,4,8,14,22,30):
        sleep(delay)
        payload=export()
        ids=latest(payload)-set(info["previous"])
        ref=info["debug_id"]
        if not ref and RECEIPT.exists():
            ref=json.loads(RECEIPT.read_bytes()).get("debug_id")
        if not ref and len(ids)==1 and t["debugUsed"]>info["used_before"]:
            ref=next(iter(ids))
        if ref is None or ref not in ids:
            print("Waiting for a new export, ids",sorted(ids),flush=True)
            if not RECEIPT.exists() and not info["debug_id"]:
                return
            t=status()
            continue
        try:
            folder=arena.sync(payload,ref,RECEIPT)
        except (ValueError,KeyError,FileExistsError) as exc:
            print("Unverified",str(exc)[:195],flush=True)
            continue
        matches=json.loads((folder/"matches.json").read_bytes())["matches"]
        pair, = [p for p in verify_sessions(matches,ref) if p[0]["debugId"]==ref]
        games=[g for g in arena.debug_summary(matches)["games"] if g["debug_id"]==ref]
        t=status()
        info.update(debug_id=ref,used_after=t["debugUsed"],limit=t["debugLimit"],
                    export=folder.relative_to(ROOT).as_posix(),summary=summary([pair]),games=games)
        RECORD.write_text(json.dumps(info,indent=2),encoding="utf8")
        print("Verified",ref,info["export"],info["summary"],games)
        return
    raise SystemExit("No confirmed pair yet. Sync only.")

if __name__=="__main__":
    main()
