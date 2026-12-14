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
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-bomb-f66af967f9f0":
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


FILES={'agent.py': '3b33fcf6beda6184b31c4208ce8e36379f768dbeaa7d2ae5be29b403721af7b3', 'bomb_belief.py': '2e5cf072b123b00138f37fd153c1b3bbd9ec317b7fdaed9d73d5bff0e5671b05', 'bomb_log.py': 'a3a7b66758046f1e11e0beafe061e8e240235a2ad33e70c81ae2e60168c11394', 'bomb_timing.py': '5e43343e1e695c8e89ae26267acb787617b001fdbac4849ae3776a4321878c31', 'chain_risk.py': '46094db4f9adc079b59d3859c636fcb55b2d67e85247a96be486bba12db6fb3a', 'cooperation.py': 'cc4aab1e94d85de16df5ac4346296148aecb87b16a8100e4cfcfee043f56a302', 'counter_model.py': '2c1076a91b313e65993d33624b8692e52c2f727e443f1fb4d5b045b634c7e6fc', 'danlm_history.py': '3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca', 'danlm_policy.py': 'bb598dd47c0f5858a6025e98815e8b9f1053065ca54e32ce02f088285363733e', 'endgame.py': '45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d', 'hand_plan.py': 'a48935f8b3115346e2462e48fd60dbbe5739610acd2a6294ee43468ed7c2843f', 'head_rollout.py': '83ade6ecf309f345f2666da32d24316cf229eeae47575e4e21fa5b3dc2eb9c23', 'head_threat.py': '55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a', 'headrace.py': 'b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c', 'hold_belief.py': '5916340d618b9ff0af01fe970abcdc006dd69b364c2bf79a62d632b2cc7c3dc0', 'initiative.py': '32da71eaaea242de00d803e09b11a1147ad487f1ccb41ae13e68d7f44b35d5b0', 'mc_rollout.py': '58fdcea714c9de87eeb2d987f9ffaa47f57768ae6768ab334e8b645d43f42d1c', 'mc_search.py': '3e318feada7dcc9b765e8ab6ecc01f89922697c15b5507c1d1cfb964ce1043a6', 'mc_team.py': '5dfd7bd4816e9d25a70667fa3da1605dc32e5dccd7bceffef612af433f084b00', 'models/counter_choices.json': '4022a1f9296c01433abeea2e14dd4631217d9275417a6b6bd8bcef929a7584a4', 'models/debug_opponents.json': 'a950ebdf81e693c1dbc7c00356f00256a5e4287b62fbd1e0df369419da8c6643', 'models/reserve.json': 'e1ad4199f6468f4da78a42c8e5b4c9f3e1c5243bd9c12ef12a800f8eb5f34725', 'models/rollout_opponent.json': '78e6cabeced1670890aa9ddbfbeec2f18a0f4aa1db904dc887d3ce846104c2bb', 'opponent_model.py': '36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a', 'pressure.py': '244d81157252f373aff9adfd3c7c61993458aa32ff9e294da8d9c935bd4d9183', 'reserve_model.py': 'e509d1c4f8b908fbbf295ace1210c6ae5869382c6cb91b8d3f1dd9caa36460a8', 'rollout_opponent.py': '36f43616630491cadfe22d1257252a4186f606e7c4cad17c22278765d9adff87', 'rules.py': '550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b', 'server.py': '460242b71e677104a4ba4f651961cf6e95d7050c1274e9ba54870545c9b3c84e', 'analyze_game.py': '0ddfdebea83ae3c4c12818069cd036eed3e401e377e44e4930fe21d063c6e5b3'}
BEFORE={'agent.py': '3b33fcf6beda6184b31c4208ce8e36379f768dbeaa7d2ae5be29b403721af7b3', 'danlm_policy.py': 'ac57425d8435a8de5298417ba277605dfb2caf463b33a3bec5175aaca4e64535', 'danlm_history.py': '3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca', 'endgame.py': '45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d', 'headrace.py': 'b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c', 'head_threat.py': '55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a', 'rules.py': '550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b', 'opponent_model.py': '36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a', 'bomb_timing.py': '5e43343e1e695c8e89ae26267acb787617b001fdbac4849ae3776a4321878c31', 'models/debug_opponents.json': 'a950ebdf81e693c1dbc7c00356f00256a5e4287b62fbd1e0df369419da8c6643', 'hand_plan.py': 'a48935f8b3115346e2462e48fd60dbbe5739610acd2a6294ee43468ed7c2843f', 'counter_model.py': '2c1076a91b313e65993d33624b8692e52c2f727e443f1fb4d5b045b634c7e6fc', 'models/counter_choices.json': '4022a1f9296c01433abeea2e14dd4631217d9275417a6b6bd8bcef929a7584a4', 'hold_belief.py': 'c6bbf0a320529d89077ff21a58e6969f5145add23a771854000360923c1fdb42', 'initiative.py': '32da71eaaea242de00d803e09b11a1147ad487f1ccb41ae13e68d7f44b35d5b0', 'cooperation.py': 'cc4aab1e94d85de16df5ac4346296148aecb87b16a8100e4cfcfee043f56a302', 'bomb_log.py': 'a3a7b66758046f1e11e0beafe061e8e240235a2ad33e70c81ae2e60168c11394', 'reserve_model.py': 'e509d1c4f8b908fbbf295ace1210c6ae5869382c6cb91b8d3f1dd9caa36460a8', 'models/reserve.json': 'e1ad4199f6468f4da78a42c8e5b4c9f3e1c5243bd9c12ef12a800f8eb5f34725', 'chain_risk.py': '46094db4f9adc079b59d3859c636fcb55b2d67e85247a96be486bba12db6fb3a', 'head_rollout.py': '83ade6ecf309f345f2666da32d24316cf229eeae47575e4e21fa5b3dc2eb9c23', 'pressure.py': '244d81157252f373aff9adfd3c7c61993458aa32ff9e294da8d9c935bd4d9183', 'server.py': 'e87bf9ec9751538c1e0b293a3033bf9d6d2b56395b60261cf4149646ca314151', 'analyze_game.py': '0e6c9d31b10d719f6e3287715d7f50e9db7331f1cec8d1f14ddee16529c8202b'}
EXTRAS={'tests/test_bomb_belief.py': '3bca7afb9698fa92cbeeaf927d5343aebc27ddc2babc78caf36a11fc3e4fe542', 'tests/test_hold_belief.py': 'ce2e6a45dbe4b4a4adadd583a111f5dd7d53ba892f85029925f10ea0a3db64d8', 'tests/test_chain_risk.py': 'e28ace91cbc470f5df641ab30d2d55ce33488d7936050041c737946b579bb093'}
PINNED={'models/DanLM_v1/dansformer_v1_best_eval.pt': '5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244', 'vendor/danlm/encoder.py': 'cb95473dd1476b54785a20f401d8b4ffb152f1fc2b27812f31b7781c74d16844', 'vendor/danlm/model.py': 'ff02b6eca3a77afe11e09bd00778ccc7aa6bd504b17af5fb8c7cc7eccd78ac6c'}
ARCHIVE='f66af967f9f0839f1fd60e13de0374b22673a68bd8f15fc70d5a32ed9617ef44'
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
        "from counter_model import CounterChoices; from rollout_opponent import RolloutOpponent; assert len(RolloutOpponent().games)==10 and RolloutOpponent().calibrate_bombs; "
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
