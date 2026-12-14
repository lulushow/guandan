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
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-rival-dccb8169":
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
    "analyze_game.py": "43cc88286370227354196e12d741828dbe642d5d15dfb5f69a347d52668cfbf9",
    "bomb_timing.py": "f9749672d5a5438da0dddf3ce5a0d5b00cd1091b15c70295e875729b5b63c6c6",
    "danlm_history.py": "3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca",
    "danlm_policy.py": "1ec29696619903ba4ff962bbbb0ebb892933e3d6321e78a3453b13871bb7d50e",
    "endgame.py": "45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d",
    "head_threat.py": "55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a",
    "headrace.py": "b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c",
    "models/debug_opponents.json": "00f4859608a6d934b9c2f23e66085c47599fb7f1984cf6756ec62f86743f4443",
    "opponent_model.py": "36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a",
    "review/arena.py": "7ba823250e018b3c29c65b4fc458e2635052d76b2a1dc015e753dc747de9fa6c",
    "review/build_opponents.py": "cc164cab2077a5d13c34fc09c4cd57c7a376c5da4f32a5b81bad839c22bbdefe",
    "review/debug1_branches.py": "425cba8a0e41039f07713d139a90b88744e2276e9b6abdf2c100210c3af3babb",
    "review/replay_export.py": "27710db0935873ecc69d51dbdfc43ebbb88af748894caaf5fee49c15d0f761ac",
    "rules.py": "550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b",
    "server.py": "335d1859bec1e025990bea2fb10d7b3460fdf35649a720a7885ce571cc2d61de",
    "tests/test_analyze_game.py": "71154057beba131032d5402e8e255042cb09dc30374c57e3fd64cd2f3433365f",
    "tests/test_arena.py": "2177b510845bfd021b5ef274aff439fdd4d1c4617988ffdef3418b3e07fa2ad4",
    "tests/test_bomb_timing.py": "7dfe7a616301424b50d388f0d4f62899070749fb9ca3e1f6a9e7c24e69e53c1b",
    "tests/test_build_opponents.py": "06667bf8a778be072570c7869d5f338688a3225a5cdc6b6a305abe4cbdab6e32",
    "tests/test_danlm_history.py": "0f0496cfa5eb2f28dadf357297a81a6fa2eec889922a0f7af87a8644d613f6a9",
    "tests/test_endgame.py": "804966b6b9d90b5d5418a2fbd0572c57ac9b23976c764cccf10720e41e76d855",
    "tests/test_head_threat.py": "1b863d4ec43aabb8486f50dc8ff7b41e155b659934c0d34107c6205de9896f7b",
    "tests/test_headrace.py": "1be65e376748c7d37319d7d51a1240868cd12e436f7e6233e2e2d79611576eab",
    "tests/test_opponent_model.py": "3cc0c96d783f070f993a7c4b5f17309ccc791f491207db1135a6dfe679325eb2",
    "tests/test_placement.py": "7d2dcbb5f1863ad918a14948200ce86192444d4246c0f5d056e25207e1fc6712"
}
BEFORE = {
    "review/debug1_branches.py": "425cba8a0e41039f07713d139a90b88744e2276e9b6abdf2c100210c3af3babb",
    "review/replay_export.py": "85e48825a3d87960376b36e404584e6274bee31036df32fa70c46faf47720984",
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


def prepare():
    archive = RELEASE / "guandan-opponents-20261213.zip"
    if digest(archive) != "dccb8169c8caac9b2f260e58d9e6bf434ab7beb690e5e775189141f12a5d57ed":
        raise ValueError("Archive checksum mismatch")
    with ZipFile(archive) as z:
        if len(z.namelist()) != 26 or set(z.namelist()) != set(FILES):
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
    os.environ["TMPDIR"] = str(SOURCE)
    run(PYTHON, "-B", "-c", "from opponent_model import load_profile; p=load_profile(); assert len(p)==7 and sum(r[-1] for n,rows in p for r in rows)==289", cwd=SOURCE, timeout=10)
    for pattern in ("test_head*.py", "test_endgame.py", "test_danlm_history.py", "test_analyze_game.py", "test_arena.py", "test_placement.py", "test_opponent_model.py", "test_bomb_timing.py", "test_build_opponents.py"):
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
