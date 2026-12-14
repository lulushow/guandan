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
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-pressure-397d22d012ce":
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


FILES={'agent.py': '3b33fcf6beda6184b31c4208ce8e36379f768dbeaa7d2ae5be29b403721af7b3', 'danlm_policy.py': 'ac57425d8435a8de5298417ba277605dfb2caf463b33a3bec5175aaca4e64535', 'danlm_history.py': '3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca', 'endgame.py': '45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d', 'headrace.py': 'b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c', 'head_threat.py': '55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a', 'rules.py': '550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b', 'opponent_model.py': '36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a', 'bomb_timing.py': '5e43343e1e695c8e89ae26267acb787617b001fdbac4849ae3776a4321878c31', 'models/debug_opponents.json': 'a950ebdf81e693c1dbc7c00356f00256a5e4287b62fbd1e0df369419da8c6643', 'hand_plan.py': 'a48935f8b3115346e2462e48fd60dbbe5739610acd2a6294ee43468ed7c2843f', 'counter_model.py': '2c1076a91b313e65993d33624b8692e52c2f727e443f1fb4d5b045b634c7e6fc', 'models/counter_choices.json': '4022a1f9296c01433abeea2e14dd4631217d9275417a6b6bd8bcef929a7584a4', 'hold_belief.py': 'c6bbf0a320529d89077ff21a58e6969f5145add23a771854000360923c1fdb42', 'initiative.py': '32da71eaaea242de00d803e09b11a1147ad487f1ccb41ae13e68d7f44b35d5b0', 'cooperation.py': 'cc4aab1e94d85de16df5ac4346296148aecb87b16a8100e4cfcfee043f56a302', 'bomb_log.py': 'a3a7b66758046f1e11e0beafe061e8e240235a2ad33e70c81ae2e60168c11394', 'reserve_model.py': 'e509d1c4f8b908fbbf295ace1210c6ae5869382c6cb91b8d3f1dd9caa36460a8', 'models/reserve.json': 'e1ad4199f6468f4da78a42c8e5b4c9f3e1c5243bd9c12ef12a800f8eb5f34725', 'chain_risk.py': '46094db4f9adc079b59d3859c636fcb55b2d67e85247a96be486bba12db6fb3a', 'head_rollout.py': '83ade6ecf309f345f2666da32d24316cf229eeae47575e4e21fa5b3dc2eb9c23', 'pressure.py': '244d81157252f373aff9adfd3c7c61993458aa32ff9e294da8d9c935bd4d9183', 'server.py': 'e87bf9ec9751538c1e0b293a3033bf9d6d2b56395b60261cf4149646ca314151', 'analyze_game.py': '0e6c9d31b10d719f6e3287715d7f50e9db7331f1cec8d1f14ddee16529c8202b'}
BEFORE={'agent.py': '108f36d4d06277c1758407920424b962563702f00372d9177d5742083bc1604f', 'analyze_game.py': '43cc88286370227354196e12d741828dbe642d5d15dfb5f69a347d52668cfbf9', 'bomb_timing.py': 'f9749672d5a5438da0dddf3ce5a0d5b00cd1091b15c70295e875729b5b63c6c6', 'danlm_history.py': '3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca', 'danlm_policy.py': '1ec29696619903ba4ff962bbbb0ebb892933e3d6321e78a3453b13871bb7d50e', 'endgame.py': '45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d', 'head_threat.py': '55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a', 'headrace.py': 'b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c', 'models/debug_opponents.json': '00f4859608a6d934b9c2f23e66085c47599fb7f1984cf6756ec62f86743f4443', 'opponent_model.py': '36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a', 'rules.py': '550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b', 'server.py': '335d1859bec1e025990bea2fb10d7b3460fdf35649a720a7885ce571cc2d61de'}
EXTRAS={'tests/test_pressure.py': 'f90471583a475d0431b913eb7a40bc87a137ee982f6106e4d57f58a465838194', 'tests/test_pressure_rollout.py': '99425c8f1496b69654266dd6d286e25c14bd8cae5cfc611af45830b763157a31', 'tests/test_chain_risk.py': 'e28ace91cbc470f5df641ab30d2d55ce33488d7936050041c737946b579bb093'}
PINNED={'models/DanLM_v1/dansformer_v1_best_eval.pt': '5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244', 'vendor/danlm/encoder.py': 'cb95473dd1476b54785a20f401d8b4ffb152f1fc2b27812f31b7781c74d16844', 'vendor/danlm/model.py': 'ff02b6eca3a77afe11e09bd00778ccc7aa6bd504b17af5fb8c7cc7eccd78ac6c'}
ARCHIVE='397d22d012ce4f1a588c194a7e5ecd7019ae9193d852b344926a130bb5c78d20'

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
            smoke(unit)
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
