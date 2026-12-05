"""Summarize the station's pick runs: successes, lift heights, contacts and the spread of the prop's final pose over
the runs (each run loads the saved scene anew, so the spread is the reopen test's).

    python real2sim/sim/summarize.py outputs/real2sim/picks > outputs/real2sim/summary.json

The runs are the ``run_*`` folders (kitless); the rendered run (``render``, with Kit and the cameras) is reported
beside them, with its final pose's distance from theirs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


def yaw_deg(q) -> float:
    x, y, z, w = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main() -> None:
    root = Path(sys.argv[1])
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("run_*/result.json"))}
    if not runs:
        raise SystemExit(f"no result.json under {root}")
    final = np.array([r["prop_final_w"] for r in runs.values()])
    yaw = np.array([yaw_deg(r["prop_final_quat_xyzw"]) for r in runs.values()])
    tilt = np.array([r["prop_final_tilt_deg"] for r in runs.values()])
    lift = np.array([r["lift_m"] for r in runs.values()])
    above = np.array([r["base_above_table_m"] for r in runs.values()])
    centre = final.mean(axis=0)
    out = {
        "runs": len(runs),
        "successes": int(sum(r["success"] for r in runs.values())),
        "lift_m": {"mean": round(float(lift.mean()), 4), "min": round(float(lift.min()), 4),
                   "max": round(float(lift.max()), 4)},
        "base_above_table_m": {"mean": round(float(above.mean()), 4), "min": round(float(above.min()), 4)},
        "final_position_spread_mm": {
            "range_xyz": [round(float(v) * 1e3, 3) for v in final.max(axis=0) - final.min(axis=0)],
            "std_xyz": [round(float(v) * 1e3, 3) for v in final.std(axis=0)],
            "max_from_mean": round(float(np.linalg.norm(final - centre, axis=1).max()) * 1e3, 3)},
        "final_yaw_range_deg": round(float(yaw.max() - yaw.min()), 3),
        "final_tilt_deg": {"mean": round(float(tilt.mean()), 2), "range": round(float(tilt.max() - tilt.min()), 3)},
        "per_run": {name: {k: r[k] for k in ("success", "lift_m", "base_above_table_m", "prop_final_w",
                                            "prop_final_tilt_deg", "thumb_contact", "finger_contact", "palm_contact",
                                            "contacts_end_n", "arm_tracking_max_rad", "wall_s")}
                    for name, r in runs.items()},
        "physics": next(iter(runs.values()))["physics"],
    }
    render = root / "render" / "result.json"
    if render.exists():
        r = json.loads(render.read_text())
        out["render"] = {k: r[k] for k in ("success", "lift_m", "base_above_table_m", "prop_final_w",
                                          "prop_final_tilt_deg", "thumb_contact", "finger_contact", "palm_contact",
                                          "contacts_end_n", "wall_s", "render")}
        out["render"]["final_from_runs_mean_mm"] = round(
            float(np.linalg.norm(np.array(r["prop_final_w"]) - centre)) * 1e3, 3)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
