"""Fetch byte-pinned upstream C++ sources for the measured frontier search."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

root = Path(__file__).resolve().parent
for entry in json.loads((root / "上游源码锁.json").read_text())["files"]:
    target = root / entry["local"]
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == entry["sha256"]:
        continue
    url = "https://raw.githubusercontent.com/{}/{}/{}".format(entry["repo"], entry["commit"], quote(entry["path"]))
    with urlopen(url, timeout=30) as response:
        contents = response.read()
    if sha256(contents).hexdigest() != entry["sha256"]:
        raise ValueError("Upstream source digest differs for " + entry["local"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)
