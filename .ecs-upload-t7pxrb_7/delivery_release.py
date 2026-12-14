"""Pinned, reversible deployment of the tested Guandan runtime only."""
import json
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from pressure_release import HERE, ROOT, SSH, PIN, digest

ART = HERE / "delivery-package.zip"
REPORT = HERE / "delivery-release.json"
INSTALL = HERE / "deploy-delivery.py"


def sources():
    checked = json.loads((ROOT/"review/delivery_preflight_http.json").read_bytes())
    if not checked["passed"] or checked["all_calls"]["fallbacks"]:
        raise RuntimeError("Local HTTP verification incomplete")
    hashes = checked["source_sha256"]
    files = {k:v for k,v in hashes.items() if "/" not in k or k.startswith("models/") and k.endswith(".json")}
    files["analyze_game.py"] = digest((ROOT/"analyze_game.py").read_bytes())
    pinned = {k:v for k,v in hashes.items() if k.endswith(".pt") or k in ("vendor/danlm/model.py","vendor/danlm/encoder.py")}
    tests = {f"tests/{name}.py":digest((ROOT/f"tests/{name}.py").read_bytes())
             for name in ("test_bomb_belief","test_hold_belief","test_chain_risk","test_continuation","test_delivery","test_support_play")}
    tests["review/pass_ablation.py"] = digest((ROOT/"review/pass_ablation.py").read_bytes())
    if not {"support_play.py","continuation.py","delivery.py","danlm_policy.py","mc_rollout.py","mc_team.py","mc_search.py"}.issubset(files):
        raise RuntimeError("Missing decision code")
    for k, v in {**hashes,**files,**tests}.items():
        if digest((ROOT/k).read_bytes()) != v:
            raise ValueError("Local source changed: "+k)
    return files,pinned,tests


def build():
    files,pinned,extras = sources()
    prior = json.loads((HERE/"bomb-release.json").read_bytes())
    data = (HERE/"deploy-bomb.py").read_bytes()
    if digest(data) != prior["installer"] or not set(prior["files"]).issubset(files):
        raise ValueError("Unexpected previous release")
    with ZipFile(ART,"w",compression=ZIP_DEFLATED) as z:
        for name in {**files,**extras}:
            z.writestr(name,(ROOT/name).read_bytes())
    archive = digest(ART.read_bytes())
    release = ".release-delivery-"+archive[:12]
    template = data.decode()
    prefix = template.split("FILES=",1)[0].replace(prior["release"],release)
    body = template[template.index("def prepare():"):]
    body=body.replace('    print(unit,"CHECK valid"', """    callback = {k:check[k] for k in ("round","stage","game_no","seq","seat")}
    callback.update(success=True,reason=None)
    request = Request(f"http://127.0.0.1:{port}/callback",data=json.dumps(callback).encode(),headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=2) as response:
        if json.load(response).get("ok") is not True:
            raise RuntimeError("Live callback failed")
    print(unit,"CHECK valid, callback ok" """)
    body=body.replace("            health(unit, pids[unit])","            health(unit, pids[unit])\n            smoke(unit)",1)
    body=body.replace("        for unit in UNITS:\n            health(unit, pids[unit])\n            smoke(unit)", "        for unit in UNITS:\n            health(unit, pids[unit])")
    if "callback ok" not in body:
        raise RuntimeError("Missing live check")
    program = (prefix + f"FILES={files!r}\nBEFORE={prior['files']!r}\nEXTRAS={extras!r}\n"
               + f"PINNED={pinned!r}\nARCHIVE={archive!r}\n" + body)
    if "calibrate_bombs" not in program or "delivery.py" not in program:
        raise ValueError("Missing calibrated prior check")
    compile(program,"release.py","exec")
    INSTALL.write_bytes(program.encode())
    changed = [k for k,v in files.items() if prior["files"].get(k)!=v]
    REPORT.write_text(json.dumps(dict(release=release,files=files,tests=extras,pinned=pinned,
                    archive=archive,installer=digest(INSTALL.read_bytes()),changed=changed),indent=2))
    print(release,len(files),changed)


def publish():
    meta = json.loads(REPORT.read_bytes())
    local = sources()
    if local != (meta["files"],meta["pinned"],meta["tests"]):
        raise RuntimeError("Inputs changed")
    trial = json.loads((ROOT/"review/delivery_final.json").read_bytes())
    if not trial["complete"] or trial["summary"]["illegal"] or any(
            digest((ROOT/k).read_bytes())!=v for k,v in trial["source_sha256"].items()):
        raise RuntimeError("Paired confirmation incomplete")
    installer, archive = INSTALL.read_bytes(), ART.read_bytes()
    release = ".release-delivery-"+digest(archive)[:12]
    if (meta["release"] != release or digest(installer)!=meta["installer"]
            or digest(archive)!=meta["archive"]):
        raise ValueError("Changed payload")
    fp = subprocess.check_output(["ssh-keygen","-lf",str(PIN)],text=True)
    if "SHA256:CtvuXVfHiZoUhtag58WzNGAFAQR+z8MC18OmL+7EbM0" not in fp:
        raise RuntimeError("Unexpected SSH host pin")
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
    {"build":build,"publish":publish}[sys.argv[1]]()
