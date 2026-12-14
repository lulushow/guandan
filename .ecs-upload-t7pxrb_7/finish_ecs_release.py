import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path("/guandan_agents")
RELEASE = Path(__file__).resolve().parent
SOURCE = RELEASE / "stage"
BACKUP = RELEASE / "backup"
PYTHON = str(ROOT / ".venv/bin/python")
UNITS = {"guandan-A.service": (8001, "A"), "guandan-B.service": (8002, "B")}
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-head-20261213-t7pxrb":
    raise SystemExit("Unexpected release location")


def run(*argv, **kwargs):
    return subprocess.run(argv, check=True, **kwargs)


def prop(unit, name):
    return subprocess.check_output(["systemctl", "show", unit, "-p", name, "--value"], text=True).strip()


def digest(path):
    value = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(262144), b""):
            value.update(chunk)
    return value.hexdigest()


def destination(base, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Invalid release path")
    target = base / relative
    if target.resolve() != target:
        raise ValueError("Refusing target with a symlink: " + name)
    return target


def atomic_copy(source, target, metadata):
    target.parent.mkdir(exist_ok=True, parents=True)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=".guandan-sync-")
    os.close(fd)
    temp = Path(name)
    try:
        shutil.copyfile(source, temp)
        if metadata:
            os.chown(temp, metadata.st_uid, metadata.st_gid)
            os.chmod(temp, metadata.st_mode & 0o7777)
        else:
            os.chmod(temp, 0o644)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def health(unit, old_pid=None):
    port, instance = UNITS[unit]
    timeout = monotonic() + 65
    while monotonic() < timeout:
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                data = json.load(response)
            pid = prop(unit, "MainPID")
            if (data.get("status") == "ok" and data.get("instance") == instance
                    and data.get("profile") == "danlm" and pid != "0"
                    and (old_pid is None or old_pid != pid) and prop(unit, "ActiveState") == "active"):
                print(f"{unit} pid={pid} port={port} health=ok instance={instance} profile=danlm", flush=True)
                return pid
        except (OSError, ValueError):
            pass
        sleep(0.5)
    raise RuntimeError("Health check failed: " + unit)


def prepare():
    archive = RELEASE / "payload.zip"
    if digest(archive) != "45e9540863e072ec529e3eec3056c67d1400eeb71414b5cbae46ccfdc1f5f99b":
        raise ValueError("Release archive SHA-256 mismatch")
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, checksum in manifest["required"].items():
            path = ROOT / name
            value = (sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     if name.endswith(".py") else digest(path))
            if value != checksum:
                raise ValueError("Installed dependency differs from tested version: " + name)
        SOURCE.mkdir(exist_ok=True)
        for name, checksum in manifest["files"].items():
            target = destination(SOURCE, name)
            raw = z.read(name)
            if sha256(raw).hexdigest() != checksum:
                raise ValueError("Corrupt release member: " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    for name in ("agent.py", "server.py", "vendor", "models"):
        link = SOURCE / name
        if not link.exists():
            link.symlink_to(ROOT / name)
    for pattern in ("test_head*.py", "test_endgame.py", "test_danlm_history.py", "test_analyze_game.py"):
        run(PYTHON, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-q", cwd=SOURCE)
    (RELEASE / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Staged release verified", flush=True)


def install():
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    files = manifest["files"]
    # Check both live instances and leave their in-memory history intact while a game is active.
    pids = {}
    for unit in UNITS:
        if prop(unit, "WorkingDirectory") != str(ROOT):
            raise ValueError("Unexpected service working directory")
        pids[unit] = health(unit)
    recent = subprocess.check_output(["journalctl", "-u", "guandan-A.service", "-u", "guandan-B.service",
                                      "--since", "90 seconds ago", "--no-pager", "-o", "cat"], text=True)
    if re.search(r"game=\d+ stage=|GUANDAN_TRACE .*?\"event\"\s*:\s*\"act\"", recent):
        print("Recent activity: retry after the competition is idle", flush=True)
        sys.exit(75)
    changed = []
    existed = {}
    for name, checksum in files.items():
        dst = destination(ROOT, name)
        if digest(destination(SOURCE, name)) != checksum:
            raise ValueError("Staged file changed: " + name)
        if not dst.exists() or digest(dst) != checksum:
            changed.append(name)
            existed[name] = dst.stat() if dst.exists() else None
    if BACKUP.exists():
        raise ValueError("Release backup already exists; inspect deployment status before retry")
    BACKUP.mkdir(mode=0o700)
    for name in changed:
        if existed[name]:
            path = BACKUP / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, path)
    (RELEASE / "changes.json").write_text(json.dumps(
        {name: ("replaced" if existed[name] else "new") for name in changed}, indent=2))
    applied, restarted = [], []
    try:
        for name in changed:
            atomic_copy(SOURCE / name, ROOT / name, existed[name])
            applied.append(name)
        if not all(digest(destination(ROOT, name)) == checksum for name, checksum in files.items()):
            raise ValueError("Deployed file verification failed")
        for unit in UNITS:
            restarted.append(unit)
            run("systemctl", "restart", unit, timeout=90)
            health(unit, pids[unit])
        sample = "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728"
        probe = """import json, ast
from pathlib import Path
from collections import Counter
from danlm_history import Event
from head_threat import next_opponent, reduce_head_threat
from rules import classify
constructor = next(m for c in ast.parse(Path('danlm_policy.py').read_text()).body if isinstance(c, ast.ClassDef) and c.name == 'DanLMPolicy' for m in c.body if isinstance(m, ast.FunctionDef) and m.name == '__init__')
assert any(a.arg == 'optimize_head' and ast.literal_eval(d) is True for a,d in zip(constructor.args.kwonlyargs,constructor.args.kw_defaults))
g = next(g for m in json.loads(Path('%s/matches.json').read_text())['matches'] for g in m['games'] if g['gameNo']==3)
seat = 'N'
hand = Counter(g['initialHands'][seat])
events = []
for row in g['steps'][:58]:
    if row['seat'] == seat and row['action']=='play':
        hand.subtract(row['cards'])
    events.append(Event(row['seat'], row, False))
t = next_opponent(dict(seat=seat, seq=59, finished=[], hand=list(hand.elements()), current_trick=g['steps'][55:58]),events)
pick = reduce_head_threat(t, [(None,.2995),(classify(['C9','D9','H9','S9']),.2841)], {'action':'pass'}, True)
assert pick and set(pick[0]['cards']) == {'C9','D9','H9','S9'}
print('Deployed default optimize_head=True; game 3 step 59 verified from recorded candidate scores')""" % sample
        run(PYTHON, "-B", "-c", probe, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0"))
        for unit in UNITS:
            health(unit, pids[unit])
    except BaseException:
        for name in reversed(applied):
            if existed[name]:
                atomic_copy(BACKUP / name, ROOT / name, existed[name])
            else:
                (ROOT / name).unlink()
        for unit in restarted:
            run("systemctl", "restart", unit, timeout=90)
            health(unit)
        print("Restored previous project files", flush=True)
        raise
    print(json.dumps({"verified": len(files), "changed": len(changed), "new": sum(s is None for s in existed.values()),
                      "updated": sum(s is not None for s in existed.values()),
                      "dependency_copied": manifest["extra_dependency"] in changed, "backup": str(BACKUP)}))


if __name__ == "__main__":
    # Stop only the integration test previously launched in this release's staging tree.
    tests = subprocess.run(["pgrep", "-f", "^/guandan_agents/.venv/bin/python -B -m unittest discover -s tests -q$"],
                           capture_output=True, text=True)
    for pid in tests.stdout.split():
        if pid.isdigit() and os.path.realpath(f"/proc/{pid}/cwd") == str(SOURCE):
            try:
                os.kill(int(pid), 15)
            except ProcessLookupError:
                pass
    lock = os.open(ROOT, os.O_RDONLY)
    until = monotonic() + 20
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if monotonic() >= until:
                sys.exit("Another release or staging test is still running; retry after it exits.")
            sleep(.5)
    if BACKUP.exists():
        sys.exit("Backup already exists; inspect changes.json and service state before retrying.")
    prepare()
    install()
