"""Verify published claims against the CSVs. Use --rebuild to repeat experiments."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)
    print("PASS", message)


def verify():
    def read(name):
        return pd.read_csv(ROOT / name)

    logs = read("zigbee/sessions.csv")
    coverage = (logs[["r1", "r2", "r3", "r4"]] > -120).sum(axis=1)
    walk = read("zigbee/walk.csv")
    sessions = walk.drop_duplicates("session")
    check(
        len(logs) == 5757 and (coverage == 4).sum() == 4445 and (coverage >= 3).sum() == 5267,
        "Four-anchor inputs and pooled coverage",
    )
    check(
        len(walk) == 63
        and walk.groupby("session")["mode"].nunique().eq(9).all()
        and sessions.assembled.sum() == 5510
        and walk.outputs.le(walk.assembled).all(),
        "Seven sessions through nine solver configurations",
    )
    for k, part in logs.groupby("session"):
        counts = coverage.loc[part.index]
        subset = walk[walk.session == k]
        if not (
            subset.all4.eq((counts == 4).sum()).all()
            and subset.at_least3.eq((counts >= 3).sum()).all()
            and subset.rows.eq(len(part)).all()
        ):
            raise ValueError(f"Coverage mismatch in session {k}")
    check(
        (coverage[logs.session == 7] == 4).sum() == 1015 and (logs.session == 7).sum() == 1122,
        "Session 7 complete rows",
    )
    static = read("zigbee/static.csv")
    ekf = static[static["mode"] == "tight_ekf"].sort_values("shift_db", ascending=False)
    check(
        len(static) == 18
        and ekf.outputs.eq(189).all()
        and np.allclose(ekf.median_m, [0.505286, 0.514018], atol=1e-5),
        "5D EKF static replay",
    )
    grid = read("zigbee/grid.csv")
    med = grid.groupby(["scenario", "model"]).error.median().unstack()
    check(
        len(grid) == 3192
        and grid.frame.nunique() == 152
        and np.allclose(grid.error, np.hypot(grid.x - grid.xhat, grid.y - grid.yhat))
        and np.allclose(
            med.loc[["common20", "one2"], ["abs", "free"]],
            [[1.8331, 0.4888], [1.1577, 1.2665]],
            atol=0.00006,
        )
        and np.allclose(
            med.round(4),
            read("zigbee/summary.csv").set_index("scenario").loc[med.index, med.columns],
        ),
        "Common attenuation and single-link counterexample",
    )
    h = read("pmsm/holdout.csv")

    def paired(metric):
        return h.pivot(index=["electrical_rad_s", "phase_rad"], columns="mode", values=metric)[
            ["delay", "compensated"]
        ]

    err = paired("rms_A") * 1000
    check(
        len(read("pmsm/results.csv")) == 648
        and len(h) == 24
        and len(err) == 12
        and (err.delay > err.compensated).all()
        and np.allclose(err.median(), [35.82, 19.53], atol=0.005)
        and np.allclose(paired("leg_changes_per_s").median(), [77950, 79825]),
        "PMSM paired RMSE and leg transitions",
    )
    sweep = read("pmsm/penalty.csv").groupby("penalty_A2").leg_changes_per_s.median()
    check(
        len(sweep) == 11 and np.isclose((sweep.drop(0) - sweep.loc[0]).abs().idxmin(), 0.0001),
        "Penalty selection on development cases",
    )
    tests = read("robot/checks.csv")
    check(
        len(tests) == 232
        and tests.expected.eq(tests.observed).all()
        and tests.expected.eq("REJECT").sum() == 96
        and tests.expected.eq("OK").sum() == 12,
        "Offline task model including expected rejections",
    )
    pid = read("servo/pid.csv")
    check(
        len(pid) == 16 and pid.converged.sum() == 15 and pid.settling.min() == 3.8,
        "PID report transcription only",
    )
    old = read("thermal/legacy.csv").set_index("model")
    check(
        np.allclose(old.loc[["LinearRegression", "RandomForest"], "RMSE"], [8.2737, 2.5942]),
        "Historical temperature table only",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild:
        if not __debug__:
            raise RuntimeError("Run without Python optimization for the assertion-based tests.")
        for cmd in [
            "zigbee/grid.py",
            "zigbee/replay.py",
            "pmsm/run.py",
            "robot/run.py",
            "thermal/smoke.py",
            "thermal/validate.py --self-test",
            "figures.py",
        ]:
            print("Running", cmd, flush=True)
            subprocess.run([sys.executable, "-B", *cmd.split()], cwd=ROOT, check=True)
    verify()
