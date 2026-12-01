"""Validate recorded hardware gains; replay matches numerical PD at reset."""
import numpy as np


def gain_support(capture, plant, *, gains=None, solver_gains="capture"):
    gains = capture.gains() if gains is None else gains
    names = list(plant.map.drive_names)
    missing = set(names) - set(gains)
    if missing:
        raise ValueError(f"missing recorded gains for plant drives {sorted(missing)}")
    recorded = np.array([(gains[n].stiffness, gains[n].damping) for n in names])
    if not np.isfinite(recorded).all() or (recorded[:, 0] <= 0).any() or (recorded[:, 1] < 0).any():
        raise ValueError("replay requires finite positive P and nonnegative D")
    if solver_gains == "baseline":
        return {"mode": "baseline", "drives": names, "recorded_p_d": recorded.tolist(),
                "criterion": "solver PD at the description's baseline gains, the recorded gains target-shaped on top "
                             "(the training plant's default scheme); outside the shaping's stable region is reported",
                "reference_source": "recorded capture gains; not fitted or promoted"}
    return {"mode": "capture", "drives": names, "recorded_p_d": recorded.tolist(),
            "criterion": "native solver PD matches recorded drive gains at each replay reset",
            "reference_source": "recorded capture gains; not fitted or promoted"}


def check_run_gain_support(plant, *, refuse=True):
    """The run's gain warnings: refused (``refuse``, the capture-gain replay, whose solver gains should leave none),
    else reported with the drives that had them."""
    warned = bool(plant.gain_warnings.any().item())
    if warned and refuse:
        raise RuntimeError("recorded-gain replay exceeded numerical solver gain support")
    out = {"drive_warning": warned}
    if not refuse:
        out["warned_drives"] = [d for d, w in zip(plant.map.drive_names, plant.gain_warnings.any(0).tolist(),
                                                  strict=True) if w]
    return out
