"""Episode files of a data folder: python vla/list_eps.py DIR [--success] [--n N]"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
only_ok = "--success" in sys.argv
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 0
out = [p for p in sorted(root.rglob("ep_*.json"))
       if not p.name.endswith("_render.json") and (not only_ok or json.loads(p.read_text())["success"])]
print("\n".join(str(p) for p in (out[:n] if n else out)))
