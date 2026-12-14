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
if ROOT.resolve() != ROOT or RELEASE != ROOT / ".release-reserve-9e8792329bf2":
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


FILES={'agent.py': '3b33fcf6beda6184b31c4208ce8e36379f768dbeaa7d2ae5be29b403721af7b3', 'analyze_game.py': '3ad6ea2a61bd6909d85fdb5810254e471ee59b056691073ea971e91c04eadaa1', 'bomb_belief.py': '2e5cf072b123b00138f37fd153c1b3bbd9ec317b7fdaed9d73d5bff0e5671b05', 'bomb_log.py': 'a3a7b66758046f1e11e0beafe061e8e240235a2ad33e70c81ae2e60168c11394', 'bomb_timing.py': 'b27c1e9cbfe379b1b345c6ec348316832a3358e6d7296de7ba6660394976889c', 'chain_risk.py': 'bf8b307f6a06cd9cd21198475bd9d88ce22d866da27d866fba24a8f5c0cee233', 'continuation.py': '163ef953b5ac29b0177ef470069c34622c0a1031ea5011cef148927b9506779f', 'cooperation.py': 'cc4aab1e94d85de16df5ac4346296148aecb87b16a8100e4cfcfee043f56a302', 'counter_model.py': '391f37a403438fed71deec290336ae663cb2f58aee95915c417da3196655d5f4', 'danlm_history.py': '3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca', 'danlm_policy.py': 'a2716b77eb6877cac355ad15c7c3adbf983cecda4a92fd85fee6cc088d0fbdb6', 'delivery.py': 'e36e0e52e02acb9ad39a58c9824795c93c7275c04eba3d665cac8f77d5eca3df', 'endgame.py': 'ce4d78de13fc6205078a3e1b0f01a791c3a2a00bfa6931b8c128eda7188565ce', 'hand_plan.py': 'b5383687041702008ae603738621b4afb885c2ac679b3e78ceab5f76e42218d4', 'handoff.py': 'b7d7445a18d966941651120b710e795f0b81dabb20592d8db5e279e4feb37e72', 'head_rollout.py': '83ade6ecf309f345f2666da32d24316cf229eeae47575e4e21fa5b3dc2eb9c23', 'head_threat.py': '55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a', 'headrace.py': 'b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c', 'hold_belief.py': '5916340d618b9ff0af01fe970abcdc006dd69b364c2bf79a62d632b2cc7c3dc0', 'initiative.py': 'd0dc513f052ca241f1bbcc7e0884a638b45b54e68672037effffe5126bacff34', 'mc_rollout.py': '2c9f9e5872e2119a97868b8356c089c3cfe87353d1287f379a938bb5d1099d0d', 'mc_search.py': '9ae8aaf566be992f895dcff81219385a10974bb1f53a9013516ba0db2509381e', 'mc_team.py': 'feabbb2c9c6180c849116aac059a94a9ed7e01a330a02abcc3cd4327e6295679', 'models/counter_choices.json': '4022a1f9296c01433abeea2e14dd4631217d9275417a6b6bd8bcef929a7584a4', 'models/debug_opponents.json': 'a950ebdf81e693c1dbc7c00356f00256a5e4287b62fbd1e0df369419da8c6643', 'models/reserve.json': 'e1ad4199f6468f4da78a42c8e5b4c9f3e1c5243bd9c12ef12a800f8eb5f34725', 'models/rollout_opponent.json': '78e6cabeced1670890aa9ddbfbeec2f18a0f4aa1db904dc887d3ce846104c2bb', 'opponent_model.py': '36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a', 'pressure.py': '244d81157252f373aff9adfd3c7c61993458aa32ff9e294da8d9c935bd4d9183', 'recovery.py': 'd0e96055342dfde2fc3e6253c02fccfb339588425ffaed500b7961173f05d9bf', 'reserve_guard.py': '81f0ffa617592a38deb717d0fc5577140b201e696daa0f8fde23ef470e6b840a', 'reserve_model.py': 'e509d1c4f8b908fbbf295ace1210c6ae5869382c6cb91b8d3f1dd9caa36460a8', 'reserve_plan.py': 'fbe520fb8a1309f953a241818dcea42bbc2779083c967b73113ea5b91bfb3e81', 'rollout_opponent.py': '36f43616630491cadfe22d1257252a4186f606e7c4cad17c22278765d9adff87', 'rules.py': '550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b', 'server.py': 'cab6552ae620131ce72761d63baa2912ce2cce873da3bcbb4a5bc4f762f6ba36', 'support_play.py': 'b677a34682616fff8b61f25ac9cd686691325e0f8fe161904831be7799dfe377', 'tail_belief.py': '162ef02b098ebbc13c7737f4ca5d710173713c8a179699f973977be3c04527d6'}
BEFORE={'agent.py': '3b33fcf6beda6184b31c4208ce8e36379f768dbeaa7d2ae5be29b403721af7b3', 'analyze_game.py': '8c398e4078b88398cc84c58d1f80cd5dae5fccba40f02615ff399eb5549dce1b', 'bomb_belief.py': '2e5cf072b123b00138f37fd153c1b3bbd9ec317b7fdaed9d73d5bff0e5671b05', 'bomb_log.py': 'a3a7b66758046f1e11e0beafe061e8e240235a2ad33e70c81ae2e60168c11394', 'bomb_timing.py': 'b27c1e9cbfe379b1b345c6ec348316832a3358e6d7296de7ba6660394976889c', 'chain_risk.py': 'bf8b307f6a06cd9cd21198475bd9d88ce22d866da27d866fba24a8f5c0cee233', 'continuation.py': '163ef953b5ac29b0177ef470069c34622c0a1031ea5011cef148927b9506779f', 'cooperation.py': 'cc4aab1e94d85de16df5ac4346296148aecb87b16a8100e4cfcfee043f56a302', 'counter_model.py': '391f37a403438fed71deec290336ae663cb2f58aee95915c417da3196655d5f4', 'danlm_history.py': '3fb7fc8e5fe28dbbd844eec3077001ca9cf33b65db234c516cc54cc4712481ca', 'danlm_policy.py': '450755c0dddf287188c582f8266f0915003f8fc054197d93fe3396482f00eb5a', 'delivery.py': 'e36e0e52e02acb9ad39a58c9824795c93c7275c04eba3d665cac8f77d5eca3df', 'endgame.py': '45c912e384ef6f97378f423e35e813f7501b349665de1e553877f8a78403b35d', 'handoff.py': 'b7d7445a18d966941651120b710e795f0b81dabb20592d8db5e279e4feb37e72', 'hand_plan.py': 'a48935f8b3115346e2462e48fd60dbbe5739610acd2a6294ee43468ed7c2843f', 'headrace.py': 'b7aa274547691d980870548a8a55e028334446987494ffeea0ec11e2d526322c', 'head_rollout.py': '83ade6ecf309f345f2666da32d24316cf229eeae47575e4e21fa5b3dc2eb9c23', 'head_threat.py': '55e0c890a2fb42c3e79e7acf33ca7dd4decfa5b325f1f7a962f2d22c80c76e3a', 'hold_belief.py': '5916340d618b9ff0af01fe970abcdc006dd69b364c2bf79a62d632b2cc7c3dc0', 'initiative.py': 'd0dc513f052ca241f1bbcc7e0884a638b45b54e68672037effffe5126bacff34', 'mc_rollout.py': '4bae1e64618af65b713726f25a910988aae43245eda911ab05298df3e81fa2aa', 'mc_search.py': 'e36681e72bc13fcbe2b415fd076d0ae6faa4a1a383db0c3fae6eff83f69bf6e9', 'mc_team.py': 'feabbb2c9c6180c849116aac059a94a9ed7e01a330a02abcc3cd4327e6295679', 'opponent_model.py': '36bc139066b281bdacba1e1d0a275fbc11ba3e9316b39b921599d20712aec61a', 'pressure.py': '244d81157252f373aff9adfd3c7c61993458aa32ff9e294da8d9c935bd4d9183', 'recovery.py': 'd0e96055342dfde2fc3e6253c02fccfb339588425ffaed500b7961173f05d9bf', 'reserve_model.py': 'e509d1c4f8b908fbbf295ace1210c6ae5869382c6cb91b8d3f1dd9caa36460a8', 'rollout_opponent.py': '36f43616630491cadfe22d1257252a4186f606e7c4cad17c22278765d9adff87', 'rules.py': '550df1be78f2391872f2faaaa156b9b65f5c54ddd473ebf8b65fdc202c78ec5b', 'server.py': '708591d10f70a33e8c7114128c658a8e262025c1d6026f86b93c4c5c2779053f', 'support_play.py': 'b677a34682616fff8b61f25ac9cd686691325e0f8fe161904831be7799dfe377', 'tail_belief.py': '162ef02b098ebbc13c7737f4ca5d710173713c8a179699f973977be3c04527d6', 'models/counter_choices.json': '4022a1f9296c01433abeea2e14dd4631217d9275417a6b6bd8bcef929a7584a4', 'models/debug_opponents.json': 'a950ebdf81e693c1dbc7c00356f00256a5e4287b62fbd1e0df369419da8c6643', 'models/reserve.json': 'e1ad4199f6468f4da78a42c8e5b4c9f3e1c5243bd9c12ef12a800f8eb5f34725', 'models/rollout_opponent.json': '78e6cabeced1670890aa9ddbfbeec2f18a0f4aa1db904dc887d3ce846104c2bb'}
EXTRAS={'tests/test_act_worker.py': 'fc52858a8aa6a7e28aa2ed5c4d7dcaef52b05c1d572c2b13ba7ec42fdd76c14c', 'tests/test_bomb_belief.py': '3bca7afb9698fa92cbeeaf927d5343aebc27ddc2babc78caf36a11fc3e4fe542', 'tests/test_chain_risk.py': 'e28ace91cbc470f5df641ab30d2d55ce33488d7936050041c737946b579bb093', 'tests/test_counter_model.py': 'd9817507612feead136babdcf7b4c7f83690a75f6424e13bf8edb1f8c2a05dc8', 'tests/test_endgame_exact.py': 'a195a475d5927a666bd5fea25c2cb42a93079666dec1f70008025970416d6804', 'tests/test_hand_plan.py': 'c90cfeefb28077fcf11f543ed49e62c02b002a41b33bc5b1e09c5751d77a6340', 'tests/test_hold_belief.py': 'ce2e6a45dbe4b4a4adadd583a111f5dd7d53ba892f85029925f10ea0a3db64d8', 'tests/test_http_deadline.py': 'c9fb5cadcd9a800b4365ee80948a1726a26e269540e04926de33a4dfb19f7363', 'tests/test_reserve_guard.py': '14aa3244080315bfa97ae2abec855fd184e141b204d3bd9f247b0728ced6aebe', 'tests/test_reserve_plan.py': 'a08289a70289736a9ee3a9c51c932e9cf39baad91ef1b148ebc63baefe655ddd', 'tests/test_straight_order.py': '10b4c4949457c046b2471cf6ee31e4468e97e0ba7d5e8f6afa4a69432a858e61', 'tests/test_tail_belief.py': '43101778051adacbea28c90d0774ba3c9df349fb33d39317560f5cfdeddfc776'}
PINNED={'vendor/danlm/encoder.py': 'cb95473dd1476b54785a20f401d8b4ffb152f1fc2b27812f31b7781c74d16844', 'vendor/danlm/model.py': 'ff02b6eca3a77afe11e09bd00778ccc7aa6bd504b17af5fb8c7cc7eccd78ac6c', 'vendor/danlm/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'models/DanLM_v1/dansformer_v1_best_eval.pt': '5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244'}
ARCHIVE='9e8792329bf2b8da57d95de6de94dd2286ce268fa7e572f65a04b9358b70ea08'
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
    (SOURCE / "vendor").symlink_to(ROOT / "vendor")
    (SOURCE / "models" / "DanLM_v1").symlink_to(ROOT / "models" / "DanLM_v1")
    os.environ["TMPDIR"] = str(SOURCE)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    run(PYTHON, "-B", "-m", "unittest", "discover", "-s", "tests", "-q", cwd=SOURCE, timeout=90)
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
    callback = {k:check[k] for k in ("round","stage","game_no","seq","seat")}
    callback.update(success=True, reason=None)
    request = Request(f"http://127.0.0.1:{port}/callback",data=json.dumps(callback).encode(),headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=2) as response:
        if json.load(response).get("ok") is not True:
            raise RuntimeError("Invalid callback")
    print(unit,"CHECK valid, callback OK",round(elapsed*1000,2),"ms",flush=True)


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
            smoke(unit)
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
