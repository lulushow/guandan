"""Read-only platform snapshot for the current team. Never requests a game."""
from p0_session import ROOT, arena, getpass, pin_platform, sys, json, urlsplit
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile


def main():
    pin_platform()
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive login required")
    token=arena.api_json("/auth/login",dict(username="chenlu",password=getpass("Platform password: ")))["token"]
    base="/teams/"+arena.TEAM
    team=arena.api_json(base,token=token)
    if team["teamId"] != arena.TEAM:
        raise ValueError("Wrong team")
    print("Quota",team["debugUsed"],team["debugLimit"],"checks",team["checkStatus"])
    for ep in team["endpoints"]:
        u=urlsplit(ep["url"])
        print("Endpoint",u.scheme,u.hostname,u.port,repr(u.path[:90]),bool(u.query),
              sorted(ep),{k:v for k,v in ep.items() if k in ("slot","status","seat","agentNo","checkStatus","protocol","enabled","active")})
    data=arena.fetch(arena.API+base+"/exports",
        {"matchIds":[],"all":True,"includeSteps":True,"includeDebug":True},token,timeout=90)
    with ZipFile(BytesIO(data)) as z:
        name,=[n for n in z.namelist() if n.endswith("/matches.json")]
        rows=json.loads(z.read(name))["matches"]
    for m in rows[:3]:
        print("Export",m.get("debugId"),m.get("seriesGames"),m.get("status"),
              [(g["gameNo"],g["gameId"],g["status"],g["mySeats"],g.get("result",{}).get("myPoints")) for g in m["games"]])
    path=ROOT/"export"/(".snapshot-"+sha256(data).hexdigest()[:16]+".zip")
    if not path.exists():
        with path.open("xb") as out:
            out.write(data)
    print("Original",path.name)
    folder=arena.save_export(data,ROOT/"export")
    print("Saved",folder)


if __name__=="__main__":
    main()
