"""Install the locally verified reserve release only under /guandan_agents."""
import argparse
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from pressure_release import HERE, ROOT, PIN, SSH, digest

MANIFEST = HERE / "reserve-release.json"
ARCHIVE = HERE / "reserve-package.zip"
INSTALLER = HERE / "deploy-reserve.py"


def inputs():
    old = json.loads((HERE / "p0-release.json").read_bytes())
    template = (HERE / "deploy-p0.py").read_bytes()
    if digest(template) != old["installer"]:
        raise ValueError("Unexpected P0 template")
    report = json.loads((ROOT/"review/reserve_acceptance.json").read_bytes())
    ref = report["hashes"]
    http = json.loads((ROOT/"review/reserve_acceptance_http.json").read_bytes())
    if not http["passed"] or report["summary"]["games"] != 512:
        raise ValueError("Missing acceptance results")
    for key, value in ref.items():
        if digest((ROOT/key).read_bytes()) != value:
            raise ValueError("Source changed: " + key)
    names = set(old["files"]) | {"reserve_plan.py","reserve_guard.py"}
    files = {k:ref[k] for k in sorted(names)}
    pinned = old["pinned"]
    for key,value in {**files,**pinned}.items():
        if ref[key] != value or http["source_sha256"].get(key, value) != value:
            raise ValueError("Inconsistent asset: " + key)
    if set(k for k in ref if "/" not in k and k != "simulate.py") - names:
        raise ValueError("Missing runtime module")
    additional = ("reserve_guard","reserve_plan","hand_plan","endgame_exact")
    tests = {k:digest((ROOT/k).read_bytes()) for k in sorted(
        set(old["tests"]) | {f"tests/test_{k}.py" for k in additional})}
    return old,template.decode(),files,pinned,tests


def build():
    old,template,files,pinned,tests = inputs()
    with ZipFile(ARCHIVE,"x",compression=ZIP_DEFLATED) as z:
        for k in {**files,**tests}:
            z.writestr(k,(ROOT/k).read_bytes())
    checksum = digest(ARCHIVE.read_bytes())
    release = ".release-reserve-" + checksum[:12]
    prefix = template.split("FILES=",1)[0].replace(old["release"],release)
    body = template[template.index("def prepare():"):]
    body = body.replace("cwd=SOURCE, timeout=45","cwd=SOURCE, timeout=90")
    code = prefix + f"FILES={files!r}\nBEFORE={old['files']!r}\nEXTRAS={tests!r}\nPINNED={pinned!r}\nARCHIVE={checksum!r}\n"+body
    compile(code,"release.py","exec")
    INSTALLER.write_bytes(code.encode())
    changes = {k:("replace" if k in old["files"] else "new") for k,v in files.items() if old["files"].get(k)!=v}
    data = dict(release=release, files=files, pinned=pinned, tests=tests,
                installer=digest(INSTALLER.read_bytes()), archive=checksum, changes=changes)
    MANIFEST.write_text(json.dumps(data,indent=2),encoding="utf8")
    print(release,changes,len(files),len(pinned),len(tests))


def publish():
    manifest=json.loads(MANIFEST.read_bytes())
    if inputs()[2:]!=(manifest["files"],manifest["pinned"],manifest["tests"]):
        raise ValueError("Inputs changed")
    code, payload=INSTALLER.read_bytes(),ARCHIVE.read_bytes()
    release=".release-reserve-"+digest(payload)[:12]
    if (manifest["release"]!=release or manifest["installer"]!=digest(code)
            or manifest["archive"]!=digest(payload)):
        raise ValueError("Release changed")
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


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["build","publish"])
    {"build":build,"publish":publish}[parser.parse_args().mode]()
