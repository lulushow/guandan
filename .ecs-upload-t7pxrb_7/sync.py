from pathlib import Path
import subprocess

root = "/guandan_agents/.release-head-20261213-t7pxrb"
client = ["ssh", "-F", "none", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
          "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "StrictHostKeyChecking=yes",
          "-o", "GlobalKnownHostsFile=none",
          "-o", "UserKnownHostsFile=C:/Users/chenlu/AppData/Local/Temp/tmp5F2B.tmp",
          "-o", "ConnectTimeout=90", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=5",
          "-i", "C:/Users/chenlu/.ssh/guandan_ecs_39_106_163_193", "root@39.106.163.193"]
cmd = """
set -eu
umask 077
cd /guandan_agents/.release-head-20261213-t7pxrb
test "$(pwd -P)" = /guandan_agents/.release-head-20261213-t7pxrb
for pid in $(pgrep -f '^/guandan_agents/.venv/bin/python -B -m unittest discover -s tests -q$' || true); do
    if test "$(readlink -f /proc/$pid/cwd)" = /guandan_agents/.release-head-20261213-t7pxrb/stage; then
        kill -TERM "$pid" && echo "Stopped prior staging test"
    fi
done
cat > install-lite.py
echo '29dd2e50376c66c5779e9f060e3ef7ce256cbb6f2d54a7f6578918963a9bfc69  install-lite.py' | sha256sum -c -
/guandan_agents/.venv/bin/python -B -u install-lite.py prepare
/guandan_agents/.venv/bin/python -B -u install-lite.py install
"""
with Path(__file__).with_name("install.py").open("rb") as source:
    raise SystemExit(subprocess.run([*client, cmd], stdin=source).returncode)
