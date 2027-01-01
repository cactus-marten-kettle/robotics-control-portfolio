"""Independent current-loop experiment. Python 3.10+, numpy, matplotlib."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
S = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0]])
V = 200 * (S @ np.exp(1j * np.array([0, 2 * np.pi / 3, -2 * np.pi / 3])))
R, psi = 4.1, 0.836
modes = ["ideal", "delay", "compensated"]
plants = {"round56": (0.056, 0.056), "salient": (0.056, 0.119), "round8.5": (0.0085, 0.0085)}


def run(us, penalty=0, test=False, *, save_trace=False):
    """Return one record per case. us is the sampling period in microseconds."""
    if not np.isfinite(penalty) or penalty < 0 or us not in (10, 50, 100):
        raise ValueError("Use a nonnegative penalty and a period of 10, 50 or 100 us.")
    h = us * 1e-6
    cases = list(
        itertools.product(
            plants, [40, 100, 150], [0, 0.23, 0.51, 0.84], ["legacy", "matched"], modes
        )
    )
    if penalty:
        cases = [c for c in cases if c[0] == "round56" and c[3:] == ("legacy", "compensated")]
    if test:
        cases = list(
            itertools.product(
                ["round56"],
                [65, 115, 135],
                [0.13, 0.36, 0.68, 0.92],
                ["legacy"],
                ["compensated" if penalty else "delay"],
            )
        )
    p, w, angle, pred, mode = map(np.array, zip(*cases))
    ld, lq = np.array([plants[x] for x in p]).T
    a, b = np.where(pred == "matched", ld, 0.056), np.where(pred == "matched", lq, 0.119)
    comp = mode == "compensated"

    def f(i, u, d, q, speed):
        return (u.real - R * i.real + speed * q * i.imag) / d + 1j * (
            u.imag - R * i.imag - speed * (d * i.real + psi)
        ) / q

    idx = np.arange(len(p))
    prev = np.zeros(len(p), int)
    # Real and imaginary components hold the d and q currents.
    x = np.zeros(len(p), complex)
    stat = np.zeros((4, len(p)))
    n = 0
    trace = []
    rot = np.exp(-1j * w * h / 2)
    for k in range(round(0.12 / h)):
        t = k * us
        ref = 1 if t < 40000 else 2
        u = V[None, :] * np.exp(-1j * (angle + w * h * k))[:, None]
        old = u[idx, prev]
        # During the delay the old switch word is still applied.
        y = np.where(comp, x + h * f(x, old, a, b, w), x)
        cand = u * np.where(comp, rot**2, 1)[:, None]
        z = y[:, None] + h * f(y[:, None], cand, a[:, None], b[:, None], w[:, None])
        cost = abs(z - 1j * ref) ** 2
        if penalty:
            cost += penalty * (S[prev, None, :] != S[None, :, :]).sum(2)
        cmd = np.argmin(cost, axis=1)
        applied = np.where(mode == "ideal", cmd, prev)
        v = u[idx, applied]
        # RK4 plant with fixed stationary-frame voltage throughout each hold
        k1 = f(x, v, ld, lq, w)
        k2 = f(x + 0.5 * h * k1, v * rot, ld, lq, w)
        k3 = f(x + 0.5 * h * k2, v * rot, ld, lq, w)
        k4 = f(x + h * k3, v * rot**2, ld, lq, w)
        x += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        # Score the final 40 ms, after the command step has settled.
        if t >= 80000:
            stat[0] += abs(x - 1j * ref) ** 2
            stat[1] += x.real**2
            stat[2] += (x.imag - ref) ** 2
            stat[3] += (S[prev] != S[cmd]).sum(1)
            n += 1
        if save_trace and not test and not penalty and us == 10 and 38000 <= t <= 50000:
            trace.append([(t + us) / 1000, *x[24:30].imag])
        prev = cmd
    assert np.isfinite(stat).all()
    if trace:
        np.savetxt(
            out / "trace.csv",
            trace,
            delimiter=",",
            header="ms," + ",".join("_".join(c[3:]) for c in cases[24:30]),
            comments="",
        )
    return [
        [us, *case, *np.sqrt(row[:3] / n), row[3] / (n * h)] for case, row in zip(cases, stat.T)
    ]


def full_sweep():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sum([run(h, save_trace=True) for h in [10, 50, 100]], [])
    with open(out / "results.csv", "w", newline="") as g:
        c = csv.writer(g)
        c.writerow(
            "us plant electrical_rad_s phase_rad predictor mode rms_A d_rms_A q_rms_A leg_changes_per_s".split()
        )
        c.writerows(rows)

    def summary(h, p, a, m):
        return np.median(
            [r[6:] for r in rows if r[0] == h and r[1] == p and r[4:6] == [a, m]], axis=0
        )

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    for ax, p in zip(axs, plants):
        for m, color in zip(modes, ["#60748b", "#c84a27", "#008578"]):
            for a, ls in [("legacy", "--"), ("matched", "-")]:
                if p == "salient" and a == "legacy":
                    continue
                ax.plot(
                    [10, 50, 100],
                    [1000 * summary(h, p, a, m)[0] for h in (10, 50, 100)],
                    ls,
                    marker="o",
                    color=color,
                    label=m + " / " + a,
                )
        ax.set(title=p, xlabel="Sample period (us)", xticks=[10, 50, 100], yscale="log")
        ax.grid(alpha=0.2)
    axs[0].set_ylabel("Median vector RMSE (mA, log scale)")
    axs[2].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.savefig(out / "comparison.png", dpi=165)
    assert all(
        np.array_equal(summary(h, "salient", "legacy", m), summary(h, "salient", "matched", m))
        for h in (10, 50, 100)
        for m in modes
    )

    # Sensitivity to a leg-transition penalty, legacy predictor, round56, 10 us
    pairs = []
    for lam in [0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0008, 0.001, 0.0015, 0.002]:
        if lam == 0:
            group = [
                r
                for r in rows
                if r[0] == 10 and r[1] == "round56" and r[4] == "legacy" and r[5] == "delay"
            ]
        else:
            group = run(10, lam)
        pairs.extend([[lam, *r] for r in group])
        print(lam, np.median([r[6:] for r in group], axis=0))
    with open(out / "penalty.csv", "w", newline="") as g:
        c = csv.writer(g)
        c.writerow(
            "penalty_A2 us plant electrical_rad_s phase_rad predictor mode rms_A d_rms_A q_rms_A leg_changes_per_s".split()
        )
        c.writerows(pairs)

    plt.close(fig)


def compare_holdout(penalty=0.0001):
    """Compare the same 12 speed/phase pairs. All results stay in memory."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Choose a positive switching penalty for the compensated case.")
    groups = [run(10, lam, True) for lam in (0, penalty)]
    for label, group in zip(["delay", "two-step + penalty"], groups):
        rms, _, _, changes = np.median([r[6:] for r in group], axis=0)
        print(f"{label:20s} {1000 * rms:.2f} mA   {changes:.0f} leg changes/s")
    improved = sum(x[6] > y[6] for x, y in zip(*groups))
    print(f"Lower RMSE in {improved}/12 paired cases")
    return groups[0] + groups[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the motor study or try one penalty.")
    parser.add_argument(
        "--holdout", action="store_true", help="Only compare 12 pairs, without writing files."
    )
    parser.add_argument(
        "--penalty", type=float, help="Positive switching penalty in A^2, for --holdout only."
    )
    args = parser.parse_args()
    if args.penalty is not None and (
        not args.holdout or not np.isfinite(args.penalty) or args.penalty <= 0
    ):
        parser.error("Use --holdout with a positive, finite --penalty.")
    if args.holdout:
        compare_holdout(0.0001 if args.penalty is None else args.penalty)
    else:
        full_sweep()
        records = compare_holdout()
        with (out / "holdout.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                "us plant electrical_rad_s phase_rad predictor mode rms_A d_rms_A q_rms_A leg_changes_per_s".split()
            )
            writer.writerows(records)
