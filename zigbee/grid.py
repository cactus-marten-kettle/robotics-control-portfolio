"""Compare absolute, mean-free and regularized common-offset RSSI fits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent

anchors = np.array([[2.45, 0], [0, 0], [1.225, 2.121]])
truths = np.array([[1.23, 0.71], [0.71, 0.41], [1.75, 0.41], [1.23, 1.31], [0.19, 0.11]])
xy = np.mgrid[0:2.451:0.05, 0:2.121:0.05].reshape(2, -1).T
model = -43 - 31 * np.log10(np.maximum(0.1, np.linalg.norm(xy[:, None] - anchors, axis=2)))
scenarios = [
    ("base", [0, 0, 0]),
    ("common6", [-6] * 3),
    ("common12", [-12] * 3),
    ("common20", [-20] * 3),
    ("one1", [-12, 0, 0]),
    ("one2", [0, -12, 0]),
    ("one3", [0, 0, -12]),
]


def evaluate(data, tag, offset):
    """Estimate positions for complete three-anchor rows from layout A."""
    data = data.reset_index(drop=True)
    if not data.point.isin(range(1, 6)).all():
        raise ValueError("Point must be one of 1, 2, 3, 4, 5.")
    gt = truths[data.point.to_numpy(int) - 1]
    r = data[["r1", "r2", "r3"]].to_numpy(float)
    valid = (r > -120).all(1)
    if not valid.any():
        raise ValueError("No complete rows for this point.")
    rows = []
    # Keep the same frames for all offsets, even when a shifted value drops below -120.
    residual = r[valid, None, :] + offset - model[None, :, :]
    mean = residual.mean(axis=2)
    # Three observations and a b^2/3 penalty give 3/(3+1/3) = 0.9.
    for name, bias in [
        ("abs", np.zeros_like(mean)),
        ("free", mean),
        ("bounded", np.clip(mean * 0.9, -20, 0)),
    ]:
        cost = ((residual - bias[:, :, None]) ** 2).sum(axis=2)
        if name == "bounded":
            cost += bias**2 / 3
        pred = xy[cost.argmin(1)]
        for frame, pt, pos, truth in zip(np.where(valid)[0], data.point[valid], pred, gt[valid]):
            rows.append((tag, name, frame, pt, *truth, *pos, np.linalg.norm(pos - truth)))
    return pd.DataFrame(rows, columns="scenario model frame point x y xhat yhat error".split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare three RSSI fits on the five recorded points."
    )
    parser.add_argument(
        "--offset",
        nargs=3,
        type=float,
        metavar=("A", "B", "C"),
        help="Add dB per anchor and print medians without saving.",
    )
    parser.add_argument(
        "--point", type=int, choices=range(1, 6), help="Print one point only, without saving."
    )
    args = parser.parse_args()
    data = pd.read_csv(root / "measurements.csv")
    if args.point or args.offset:
        if args.point:
            data = data[data.point == args.point]
        offset = args.offset or [0] * 3
        if not np.isfinite(offset).all():
            parser.error("Use finite offsets in dB.")
        result = evaluate(data, "custom", offset)
        print(f"{result.frame.nunique()}/{len(data)} complete rows, median error (m)")
        print(result.groupby("model").error.median().round(4).to_string())
    else:
        z = pd.concat([evaluate(data, tag, off) for tag, off in scenarios], ignore_index=True)
        z.to_csv(root / "grid.csv", index=False)
        summary = z.groupby(["scenario", "model"]).error.median().unstack().round(4)
        summary.to_csv(root / "summary.csv")
        print(summary)
