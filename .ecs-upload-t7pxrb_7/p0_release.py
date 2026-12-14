"""Deployment of the tested joint-inference release to the two Guandan units."""
import argparse
from hashlib import sha256
import json
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from pressure_release import ROOT, HERE, PIN, SSH, digest


def inputs():
    ref = json.loads((ROOT/"review/p0_ablation.json").read_bytes())["hashes"]
    if ref != json.loads((ROOT/"review/p0_ablation_supplement.json").read_bytes())["hashes"]:
        raise ValueError("Different source trees tested")
    http = json.loads((ROOT/"review/p0_http_check.json").read_bytes())
    if not http["sources_match_original"] or http["summary"]["same_result"] != 4:
        raise ValueError("Missing HTTP validation")
    if any(digest((ROOT/k).read_bytes()) != h for k,h in ref.items()):
        raise ValueError("Inputs changed since local verification")
    files = {k:v for k,v in ref.items() if ("/" not in k and k != "simulate.py")
             or (k.startswith("models/") and k.endswith(".json"))}
    pinned = {k:v for k,v in ref.items() if k.startswith("vendor/") or k.endswith(".pt")}
    names = ("tail_belief","act_worker","counter_model","chain_risk","bomb_belief",
             "hold_belief","straight_order","http_deadline")
    tests = {f"tests/test_{name}.py":digest((ROOT/f"tests/test_{name}.py").read_bytes()) for name in names}
    old = json.loads((HERE/"bomb-release.json").read_bytes())
    base = (HERE/"deploy-bomb.py").read_bytes()
    if digest(base)!=old["installer"] or not set(old["files"])<=set(files):
        raise ValueError("Unexpected baseline")
    if not {"tail_belief.py","recovery.py","delivery.py","support_play.py","handoff.py",
            "continuation.py","server.py","danlm_policy.py"} <= set(files):
        raise ValueError("Incomplete release")
    return files,pinned,tests,old,base.decode()


def build():
    files,pinned,tests,old,base = inputs()
    archive = HERE/"p0-package.zip"
    with ZipFile(archive,"w",compression=ZIP_DEFLATED) as package:
        for name in {**files,**tests}:
            package.writestr(name,(ROOT/name).read_bytes())
    checksum=digest(archive.read_bytes())
    release=".release-p0-"+checksum[:12]
    prefix=base.split("FILES=",1)[0].replace(old["release"],release)
    body=base[base.index("def prepare():"):]
    body=body.replace('    os.environ["TMPDIR"] = str(SOURCE)', '''    (SOURCE / "vendor").symlink_to(ROOT / "vendor")
    (SOURCE / "models" / "DanLM_v1").symlink_to(ROOT / "models" / "DanLM_v1")
    os.environ["TMPDIR"] = str(SOURCE)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"''')
    body=body.replace('    print(unit,"CHECK valid",', '''    callback = {k:check[k] for k in ("round","stage","game_no","seq","seat")}
    callback.update(success=True, reason=None)
    request = Request(f"http://127.0.0.1:{port}/callback",data=json.dumps(callback).encode(),headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=2) as response:
        if json.load(response).get("ok") is not True:
            raise RuntimeError("Invalid callback")
    print(unit,"CHECK valid, callback OK",''')
    body=body.replace("            health(unit, pids[unit])\n        for unit in UNITS:\n            health(unit, pids[unit])\n            smoke(unit)",
                      "            health(unit, pids[unit])\n            smoke(unit)\n        for unit in UNITS:\n            health(unit, pids[unit])")
    code = (prefix + f"FILES={files!r}\nBEFORE={old['files']!r}\nEXTRAS={tests!r}\n"
            + f"PINNED={pinned!r}\nARCHIVE={checksum!r}\n" + body)
    if 'callback OK' not in code or '            smoke(unit)\n        for unit' not in code:
        raise ValueError("Incomplete live checks")
    compile(code,"release.py","exec")
    program=HERE/"deploy-p0.py"
    program.write_bytes(code.encode())
    changed={k:"replace" if k in old["files"] else "new" for k,h in files.items() if old["files"].get(k)!=h}
    manifest=dict(release=release,files=files,pinned=pinned,tests=tests,archive=checksum,
                  installer=digest(program.read_bytes()),changed=changed)
    (HERE/"p0-release.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(release,"runtime",len(files),"assets",len(pinned),changed,flush=True)


def publish():
    manifest=json.loads((HERE/"p0-release.json").read_bytes())
    if inputs()[:3]!=(manifest["files"],manifest["pinned"],manifest["tests"]):
        raise ValueError("Inputs changed")
    code=(HERE/"deploy-p0.py").read_bytes()
    payload=(HERE/"p0-package.zip").read_bytes()
    release=".release-p0-"+digest(payload)[:12]
    if (manifest["release"]!=release or manifest["installer"]!=digest(code)
            or manifest["archive"]!=digest(payload)):
        raise ValueError("Corrupt payload or installer")
    pin=subprocess.check_output(["ssh-keygen","-lf",str(PIN)],text=True).splitlines()
    if len(pin)!=1 or pin[0].split()[1]!="SHA256:CtvuXVfHiZoUhtag58WzNGAFAQR+z8MC18OmL+7EbM0":
        raise ValueError("Host fingerprint mismatch")
    remote=f"""set -eu
umask 077
cd /guandan_agents
test "$(pwd -P)" = /guandan_agents
mkdir {release}
cd {release}
test "$(pwd -P)" = /guandan_agents/{release}
head -c {len(code)} > release.py
cat > payload.zip
echo '{digest(code)}  release.py' | sha256sum -c -
echo '{digest(payload)}  payload.zip' | sha256sum -c -
/guandan_agents/.venv/bin/python -B -u release.py
"""
    raise SystemExit(subprocess.run([*SSH,remote],input=code+payload).returncode)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["build","publish"])
    {"build":build,"publish":publish}[parser.parse_args().mode]()
