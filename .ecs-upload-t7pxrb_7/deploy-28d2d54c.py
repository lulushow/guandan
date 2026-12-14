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
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-20261213-28d2d54c":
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
    "README.md": "5650461a4d8977d83de302a682df49591f5d8c132cf5821b4739e8eb0a38f981",
    "agent.py": "108f36d4d06277c1758407920424b962563702f00372d9177d5742083bc1604f",
    "analyze_game.py": "981a079e77f4f59096a833da2eee343566ca3459129befd27d835892d651a67e",
    "danlm_history.py": "3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca",
    "danlm_policy.py": "ed218eea96abd5ef1616016d22e8da0fbf373b9d043ce138c4cf95aa807232ae",
    "endgame.py": "c688bc33105c440fc36003d302af239c02161a820b4e3365799209555ecf1e58",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728/README.md": "ed023c69dfba0262dff69a7dd501b63f29681307d7782b641c2be84cfef0c5bb",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728/games.csv": "7de326f763f5fe00454002d05b303154dcb0a80545f0f1cc2ebfa5bbd68d9d98",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728/manifest.json": "d63898ddc79c10d7d79dddf49064b39f51738ee9d12da5c3f291a8086303145a",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728/matches.csv": "3b0d7df5c7d0b3afe6c1b658e3a087472e7dbf1f9e857a18cd9cead57ee1e163",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728/matches.json": "4f8470f9e133f29a0f4ec18d9aa17c1fe7965b262026f2e97b6854b71d3c0ddc",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261212-154728/steps.csv": "35684fac75fd63608bb37b917a483c510dc6af3808471200fe1e30c5a16f3f53",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533/README.md": "03685a582534a6b50fa49a0b805c6374acb78982e727c2636f04c9ccd7e08c60",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533/games.csv": "bde8076146e8865e955185ac271bba44cb15c1091265fefbbb3b76e3608ba65b",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533/manifest.json": "a722a4ca549a111b7aed43e390e1004213a3435bff06aa72ba830ae6f6ff8951",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533/matches.csv": "3b485c44173ab7b36455c850c96c0895b1113c7605b9b8cff882403438f14325",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533/matches.json": "d822b747138c6a268b3425f002ad9173ee97a694eb4a1e692f47ab322e685a30",
    "export/guandan-export-TEAM-2ec89dd62cfb4d22-20261213-042533/steps.csv": "42c53f327bad6c3d2953f5528cae3c96b899b5def78298d295de562a2fbfcd4f",
    "head_threat.py": "55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a",
    "headrace.py": "da9c7bdf965139b9b579689ce083b6fae719cc4cc88cec14d64ac2f89554c5e8",
    "review/arena.py": "735aca87b440826bc510919a88c81a6eea943ce23e37e991006a991d30315dd0",
    "review/debug1_branches.py": "425cba8a0e41039f07713d139a90b88744e2276e9b6abdf2c100210c3af3babb",
    "review/debug3_decisions.json": "a43cd10fd92edd504f1203f74e0487eaebd8c374e3d0f69c5eb170c569de8ee1",
    "review/debug3_endgame_overrides.json": "9ff56b23960031c4973e2ffedf9415cb8037c9f4f92407c04f2d4dd42815c6e4",
    "review/debug3_review.md": "32c3aaf8964e496fd3a30e6ac860208f271b60b308ef88c80430ceb016398bb0",
    "review/debug3_step59_scores.json": "9d27504828c80b1218deb7663de5e116199f9d6269b4960fe2bba235d15cea31",
    "review/debug3_two_player_audit.json": "7d877756a0a16cf35e55606986fbd4bee54d9abd967e635683e0a378e8bc6b76",
    "review/debug4_branches.json": "f81144f2786c8a8280350fbf07e47acd8aad2dce097af25bd45f717b7ec78ebb",
    "review/debug4_branches.py": "537679d27463e0b09861fba07e1e6a4f62c0e922882fc348e50d407833e79ac0",
    "review/debug4_review.md": "548ca10ab97a4f8e0102536aa1abedb5f3248415dffbd8c28a957becab7442bf",
    "review/evaluate_head.py": "ed0eedfc1590dc9441468e39751d7144250a479329e1ab0b37fa8dcc9a2a2114",
    "review/head_candidate_control.py": "60ce50ed4ece5497aea725fcd79c4078d3919365cda95e6ea91dd0f3f60ae6f3",
    "review/head_candidate_control_results.json": "c3e886781b4db813a9587410c154ad306de93ada6c459b9f6660d50cd0198384",
    "review/head_candidate_feed.py": "fa1ede9a70bcc0d9251e5556791c9c62ad25e982d79e309a356ec3831c2f89a6",
    "review/head_candidate_feed_results.json": "ba58d8dfe3c5dc9c4f62acd09056ad9d76569fabb1a300a9088a32aa4b09f3a5",
    "review/head_cert_dev.json": "12c3c58c24628df9115a72415cb369358c0b687ba6084fb3247952289198f147",
    "review/head_eval_128.json": "ddba10ce5ba0b756213a6044f096a8ffa3c30d0235103dc671c3c124c0442ef5",
    "review/head_eval_640.json": "fb1f7ec95590a770f6b8569c5f0995952a5b5684ae9dd6b4a919723c846cc241",
    "review/head_race_review.md": "52b7ae4bb1c1a376434495c674b9ab95a59d8279868f028aae8b56519679159a",
    "review/replay_export.py": "85e48825a3d87960376b36e404584e6274bee31036df32fa70c46faf47720984",
    "review/third_branches.py": "f080a6f0f28e29606c6124d6020d2f428771376ac2a6739e4393508eaa75f650",
    "review/third_branches_results.json": "c0d791da6b15541ab6b3114aeec49cef2b288639bf4dcc58260bd55fd9cfcc88",
    "review/third_hidden.py": "0c8f459ee83552a10d90e565f1698afe29d87cbe4df1f9c5ad1f5ea84ed4c98d",
    "review/third_hidden_results.json": "738a4bcc7cd96d6ceb7e8fbf8d06150f9d0761d9a45483172c737a5f5f7f8c8c",
    "rules.py": "550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b",
    "server.py": "b8cd5ef30dc6fe41e3393d70300e186ad89bd40b7172be137a5494ea1fa9235b",
    "simulate.py": "fa35247d1e59f9fd107a1e45b611c5a340d8640d3bd7b2d9c35da981727fa4fb",
    "tests/http_smoke.py": "232dca1fee15d52e611822f5cc412acc4623e78207c48565df7b17731668b5ef",
    "tests/test_analyze_game.py": "480d41e5568850ec02c3d1fb9fe46b8de47e03fc0f926e71c5fe735cd5972288",
    "tests/test_arena.py": "2177b510845bfd021b5ef274aff439fdd4d1c4617988ffdef3418b3e07fa2ad4",
    "tests/test_danlm.py": "526816e1f5ef24c6cb8526f6c47c331aaba2b5c0a095d220dfdbcb5c85b5fbfa",
    "tests/test_danlm_history.py": "0f0496cfa5eb2f28dadf357297a81a6fa2eec889922a0f7af87a8644d613f6a9",
    "tests/test_endgame.py": "804966b6b9d90b5d5418a2fbd0572c57ac9b23976c764cccf10720e41e76d855",
    "tests/test_head_threat.py": "1b863d4ec43aabb8486f50dc8ff7b41e155b659934c0d34107c6205de9896f7b",
    "tests/test_headrace.py": "1be65e376748c7d37319d7d51a1240868cd12e436f7e6233e2e2d79611576eab",
    "tests/test_rules.py": "2db98c0a9cfecf16f6a44651448c2694c641494f90fa9c94f4df18686d6005a7"
}

def prepare():
    archive = RELEASE / "guandan-update-20261213.zip"
    if digest(archive) != "28d2d54c5e9ab752d214a3bffd7863defcf7cd1ced84b3cc8983bf3c9b0a84af":
        raise ValueError("Archive checksum mismatch")
    with ZipFile(archive) as z:
        if len(z.namelist()) != 56 or set(z.namelist()) != set(FILES):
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
    for pattern in ("test_head*.py", "test_endgame.py", "test_danlm_history.py", "test_analyze_game.py", "test_arena.py"):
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
