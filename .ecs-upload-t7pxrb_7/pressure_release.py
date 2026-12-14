"""Prepare an immutable, pinned SSH release of only the Guandan runtime."""
from ast import literal_eval
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PIN = HERE / "pinned-ecs.hosts"
ADDR = "39.106.163.193"
KEY = Path.home()/".ssh"/"guandan_ecs_39_106_163_193"
SSH = ["ssh", "-F", "none", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
       "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "StrictHostKeyChecking=yes",
       "-o", "GlobalKnownHostsFile=none", "-o", "UserKnownHostsFile="+PIN.as_posix(),
       "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=12", "-o", "ServerAliveCountMax=5",
       "-i", KEY.as_posix(), "root@"+ADDR]
ART = HERE/"pressure-package.zip"
REPORT = HERE/"pressure-release.json"


def digest(data):
    return sha256(data).hexdigest()


def build():
    checked = json.loads((ROOT/"review/pressure_final.json").read_bytes())
    hashes = checked["source_sha256"]
    if not checked["complete"] or any(digest((ROOT/p).read_bytes())!=v for p,v in hashes.items()):
        raise RuntimeError("Local version differs from tested version")
    files = {k:v for k,v in hashes.items() if "/" not in k or k.startswith("models/") and k.endswith(".json")}
    for name in ("server.py","analyze_game.py"):
        files[name] = digest((ROOT/name).read_bytes())
    tests = ["tests/test_"+n+".py" for n in ("pressure","pressure_rollout","chain_risk")]
    extras = {k:digest((ROOT/k).read_bytes()) for k in tests}
    pinned = {p:h for p,h in hashes.items() if p.startswith("vendor/") or p.endswith(".pt")}
    template = (HERE/"deploy-rival.py").read_text()
    prior = literal_eval(template.split("FILES = ",1)[1].split("\nBEFORE = ",1)[0])
    before = {k:v for k,v in prior.items() if k in files}
    payload = dict(files,**extras)
    with ZipFile(ART,"w",compression=ZIP_DEFLATED) as z:
        for name,h in payload.items():
            data = (ROOT/name).read_bytes()
            if h != digest(data):
                raise RuntimeError(name)
            z.writestr(name,data)
    checksum = digest(ART.read_bytes())
    release = ".release-pressure-"+checksum[:12]
    prefix = template.split("FILES = ",1)[0].replace(".release-rival-dccb8169",release)
    install = template[template.index("def install():"):]
    install = install.replace("        for unit in UNITS:\n            health(unit, pids[unit])",
                              "        for unit in UNITS:\n            health(unit, pids[unit])\n            smoke(unit)")
    if "smoke(unit)" not in install:
        raise ValueError("Unexpected previous installer")
    program = prefix + f"FILES={files!r}\nBEFORE={before!r}\nEXTRAS={extras!r}\nPINNED={pinned!r}\nARCHIVE={checksum!r}\n" + PREPARE + install
    compile(program, "release.py", "exec")
    installer = HERE/"deploy-pressure.py"
    installer.write_bytes(program.encode())
    manifest = dict(release=release,files=files,archive=checksum,installer=digest(installer.read_bytes()),
                    changed=[p for p,h in files.items() if before.get(p)!=h])
    REPORT.write_text(json.dumps(manifest,indent=2))
    print(release,len(files),manifest["changed"],flush=True)


PREPARE = '''
def prepare():
    archive = RELEASE / "payload.zip"
    if digest(archive) != ARCHIVE:
        raise ValueError("Checksum mismatch")
    for name, expected in PINNED.items():
        if digest(destination(ROOT,name)) != expected:
            raise ValueError("Unexpected DanLM asset: " + name)
    SOURCE.mkdir(mode=0o700)
    payload = {**FILES,**EXTRAS}
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(payload):
            raise ValueError("Unexpected package files")
        for name,h in payload.items():
            data = z.read(name)
            if sha256(data).hexdigest() != h:
                raise ValueError(name)
            if name.endswith(".py"):
                compile(data,name,"exec")
            path = destination(SOURCE,name)
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(data)
    os.environ["TMPDIR"] = str(SOURCE)
    run(PYTHON, "-B", "-m", "unittest", "discover", "-s", "tests", "-q", cwd=SOURCE, timeout=45)
    run(PYTHON, "-B", "-c",
        "from opponent_model import OpponentModel; from reserve_model import ReserveModel; "
        "from counter_model import CounterChoices; "
        "assert all(len(x.games)==9 for x in (OpponentModel(),ReserveModel(),CounterChoices()))",
        cwd=SOURCE,timeout=10)
    (RELEASE / "manifest.json").write_text(json.dumps(dict(files=FILES,pinned=PINNED),indent=2))
    print("Verified release payload and priors",flush=True)


def smoke(unit):
    from urllib.request import Request
    sys.path.insert(0,str(SOURCE))
    from rules import validate
    port, instance = UNITS[unit]
    hand = "RJ SA SA SK HK CK SQ SQ SJ HJ CJ S10 H10 D10 C10 S7 S7 H7 H7 D7 S6 D6 C6 C5 D3 D3 C3".split()
    seat, order = ("S","ENW") if instance=="A" else ("N","WSE")
    check = dict(round=0,stage="CHECK",game_no=0,seq=0,seat=seat,hand=hand,level="2",
                 current_trick=[dict(seat=s,action="pass",cards=None,card_type=None) for s in order],finished=[])
    start = monotonic()
    req = Request(f"http://127.0.0.1:{port}/act",data=json.dumps(check).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=2) as response:
        move=json.load(response)
    elapsed = monotonic()-start
    if elapsed>=2 or validate(hand,move,None) is not None:
        raise RuntimeError("Invalid live response")
    print(unit,"CHECK valid",round(elapsed*1000,2),"ms",flush=True)


'''


def publish():
    manifest = json.loads(REPORT.read_bytes())
    installer = (HERE/"deploy-pressure.py").read_bytes()
    archive = ART.read_bytes()
    if manifest["installer"]!=digest(installer) or manifest["archive"]!=digest(archive):
        raise ValueError("Payload changed")
    release = ".release-pressure-"+digest(archive)[:12]
    if release!=manifest["release"]:
        raise ValueError("Unexpected path")
    fp = subprocess.check_output(["ssh-keygen","-lf",str(PIN)],text=True)
    if "SHA256:CtvuXVfHiZoUhtag58WzNGAFAQR+z8MC18OmL+7EbM0" not in fp:
        raise RuntimeError("Unexpected host pin")
    remote = f"""set -eu
umask 077
cd /guandan_agents
test "$(pwd -P)" = /guandan_agents
mkdir {release}
cd {release}
test "$(pwd -P)" = /guandan_agents/{release}
head -c {len(installer)} > release.py
cat > payload.zip
echo '{digest(installer)}  release.py' | sha256sum -c -
echo '{digest(archive)}  payload.zip' | sha256sum -c -
/guandan_agents/.venv/bin/python -B -u release.py
"""
    raise SystemExit(subprocess.run([*SSH,remote],input=installer+archive).returncode)


if __name__ == "__main__":
    {"build":build, "publish":publish}[sys.argv[1]]()
