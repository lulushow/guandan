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
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-round1-5c5c52b3":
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


FILES = {
    "agent.py": "108f36d4d06277c1758407920424b962563702f00372d9177d5742083bc1604f",
    "analyze_game.py": "b5391078a01f92a32812da2e5c677348498801d6eaeca523521078a5013c6c1c",
    "danlm_history.py": "3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca",
    "danlm_policy.py": "45813dd16b90891907dac3ba7391eeeee4ae653d0c1241e8be70292e72b58b54",
    "endgame.py": "45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d",
    "head_threat.py": "55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a",
    "headrace.py": "b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c",
    "review/arena.py": "735aca87b440826bc510919a88c81a6eea943ce23e37e991006a991d30315dd0",
    "rules.py": "550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b",
    "server.py": "b8cd5ef30dc6fe41e3393d70300e186ad89bd40b7172be137a5494ea1fa9235b",
    "tests/test_analyze_game.py": "480d41e5568850ec02c3d1fb9fe46b8de47e03fc0f926e71c5fe735cd5972288",
    "tests/test_arena.py": "2177b510845bfd021b5ef274aff439fdd4d1c4617988ffdef3418b3e07fa2ad4",
    "tests/test_danlm_history.py": "0f0496cfa5eb2f28dadf357297a81a6fa2eec889922a0f7af87a8644d613f6a9",
    "tests/test_endgame.py": "804966b6b9d90b5d5418a2fbd0572c57ac9b23976c764cccf10720e41e76d855",
    "tests/test_head_threat.py": "1b863d4ec43aabb8486f50dc8ff7b41e155b659934c0d34107c6205de9896f7b",
    "tests/test_headrace.py": "1be65e376748c7d37319d7d51a1240868cd12e436f7e6233e2e2d79611576eab",
    "tests/test_placement.py": "7d2dcbb5f1863ad918a14948200ce86192444d4246c0f5d056e25207e1fc6712"
}
BEFORE = {
    "agent.py": "108f36d4d06277c1758407920424b962563702f00372d9177d5742083bc1604f",
    "rules.py": "550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b",
    "server.py": "b8cd5ef30dc6fe41e3393d70300e186ad89bd40b7172be137a5494ea1fa9235b",
    "danlm_history.py": "3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca",
    "head_threat.py": "55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a",
    "danlm_policy.py": "ed218eea96abd5ef1616016d22e8da0fbf373b9d043ce138c4cf95aa807232ae",
    "headrace.py": "da9c7bdf965139b9b579689ce083b6fae719cc4cc88cec14d64ac2f89554c5e8",
    "endgame.py": "c688bc33105c440fc36003d302af239c02161a820b4e3365799209555ecf1e58",
    "analyze_game.py": "981a079e77f4f59096a833da2eee343566ca3459129befd27d835892d651a67e",
    "review/arena.py": "735aca87b440826bc510919a88c81a6eea943ce23e37e991006a991d30315dd0",
    "tests/test_headrace.py": "1be65e376748c7d37319d7d51a1240868cd12e436f7e6233e2e2d79611576eab",
    "tests/test_head_threat.py": "1b863d4ec43aabb8486f50dc8ff7b41e155b659934c0d34107c6205de9896f7b",
    "tests/test_endgame.py": "804966b6b9d90b5d5418a2fbd0572c57ac9b23976c764cccf10720e41e76d855",
    "tests/test_danlm_history.py": "0f0496cfa5eb2f28dadf357297a81a6fa2eec889922a0f7af87a8644d613f6a9",
    "tests/test_analyze_game.py": "480d41e5568850ec02c3d1fb9fe46b8de47e03fc0f926e71c5fe735cd5972288",
    "tests/test_arena.py": "2177b510845bfd021b5ef274aff439fdd4d1c4617988ffdef3418b3e07fa2ad4"
}


def prepare():
    archive = RELEASE / "guandan-round1-20261213.zip"
    if digest(archive) != "5c5c52b382652b6116adfd52c507c9d711ebd5369b2f784e3713dd3eb02ab301":
        raise ValueError("Archive checksum mismatch")
    with ZipFile(archive) as z:
        if len(z.namelist()) != 17 or set(z.namelist()) != set(FILES):
            raise ValueError("Unexpected file list")
        SOURCE.mkdir(mode=0o700, exist_ok=True)
        for name, checksum in FILES.items():
            target = destination(SOURCE, name)
            raw = z.read(name)
            if sha256(raw).hexdigest() != checksum:
                raise ValueError(name)
            if name.endswith(".py"):
                compile(raw, name, "exec")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    for pattern in ("test_head*.py", "test_endgame.py", "test_danlm_history.py", "test_analyze_game.py", "test_arena.py", "test_placement.py"):
        run(PYTHON, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-q", cwd=SOURCE,timeout=30)
    (RELEASE / "manifest.json").write_text(json.dumps(dict(files=FILES), indent=2))
    print("Staged release verified", flush=True)


def install():
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    files = manifest["files"]
    if files != FILES:
        raise ValueError("Invalid manifest")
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
            if (name in BEFORE and (not dst.is_file() or digest(dst) != BEFORE[name])) or (name not in BEFORE and dst.exists()):
                raise ValueError("Live file differs from previous release: " + name)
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
    result = dict(verified=len(files), changed=len(changed), new=sum(s is None for s in existed.values()),
                  replaced=sum(s is not None for s in existed.values()), backup=str(BACKUP))
    (RELEASE / 'verified.json').write_text(json.dumps(result))
    print(json.dumps(result))


if __name__ == "__main__":
    lock = os.open(ROOT, os.O_RDONLY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if BACKUP.exists():
        raise SystemExit("Release has already been attempted; inspect status before any retry")
    prepare()
    install()
