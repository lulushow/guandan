"""Use a separate submission receipt for the reserve release. No retries."""
from pathlib import Path
import json
import p0_session as session

release = json.loads((session.HERE / "reserve-release.json").read_bytes())
if release["release"] != ".release-reserve-9e8792329bf2":
    raise RuntimeError("Unexpected release")
session.RECORD = session.HERE / "reserve-9e8792329bf2-debug.json"

if __name__ == "__main__":
    session.main()
