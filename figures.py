"""Rebuild the figures from the archived CSV files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
ink, blue, teal, amber = "#172f47", "#3560b0", "#007d70", "#bd5424"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cdd8df",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.axisbelow": True,
        "grid.color": "#e2e8f0",
        "legend.frameon": False,
    }
)


def pair(a, b):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.95), layout="constrained")
    fig.set_constrained_layout_pads(wspace=0.06, w_pad=0.16, h_pad=0.16)
    for ax, title in zip(axes, [a, b]):
        ax.set_title(title, loc="left")
        ax.grid(axis="y")
        ax.tick_params(length=0, pad=7)
    return fig, axes


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=165)
    plt.close(fig)


def localization():
    fig, (ax, bx) = pair(
        "A    Four-anchor coverage by session", "B    Three-anchor replay · median error"
    )
    logs = pd.read_csv(ROOT / "zigbee/walk.csv").drop_duplicates("session")
    rates = logs.all4 / logs.rows * 100
    bars = ax.bar(logs.session, rates, color=[blue] * 6 + [teal], width=0.62)
    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    ax.set(ylim=(0, 105), ylabel="Complete rows (%)", xlabel="Session", xticks=logs.session)
    grid = pd.read_csv(ROOT / "zigbee/summary.csv", index_col=0).loc[
        ["base", "common6", "common12", "common20", "one2"]
    ]
    for i, (col, label, c) in enumerate([("abs", "Absolute", blue), ("free", "Mean-free", teal)]):
        bars = bx.bar(
            np.arange(len(grid)) + (i - 0.5) * 0.34, grid[col], 0.31, label=label, color=c
        )
        bx.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    bx.set_xticks(range(5), ["None", "All\n−6", "All\n−12", "All\n−20", "Only #2\n−12"])
    bx.set(ylim=(0, 2.2), ylabel="Position error (m)", xlabel="Added attenuation (dB)")
    bx.legend(loc="upper left", fontsize=9)
    save(fig, "localization")


def motor():
    df = pd.read_csv(ROOT / "pmsm/holdout.csv")
    fig, (ax, bx) = pair("A    Current error · 12 paired cases", "B    Switching cost · same cases")
    for axis, measure, scale, unit in [
        (ax, "rms_A", 1000, "Vector RMSE (mA)"),
        (bx, "leg_changes_per_s", 0.001, "Leg transitions (thousands/s)"),
    ]:
        v = (
            df.pivot(index=["electrical_rad_s", "phase_rad"], columns="mode", values=measure)[
                ["delay", "compensated"]
            ]
            * scale
        )
        for row in v.values:
            axis.plot([0, 1], row, "o-", lw=1.1, ms=4, color="#9cbbd2", alpha=0.82)
        med = v.median().values
        axis.plot([0, 1], med, "o-", color=teal, lw=3, ms=8, label="Median")
        for i, value in enumerate(med):
            axis.annotate(
                f"{value:.2f}",
                (i, value),
                xytext=(-9 if not i else 9, 0),
                textcoords="offset points",
                ha="left" if i else "right",
                va="center",
                color=teal,
                fontweight="bold",
            )
        axis.set_xticks([0, 1], ["Uncompensated", "Two-step + penalty"])
        axis.set(xlim=(-0.39, 1.39), ylabel=unit)
        axis.margins(y=0.18)
        axis.legend(loc="upper center", fontsize=9)
    save(fig, "motor")


def servo():
    df = pd.read_csv(ROOT / "servo/pid.csv")
    fig, (ax, bx) = pair("A    Overshoot vs. settling time", "B    Steady-state error")
    for (k, part), color, marker in zip(
        df.groupby("sweep", sort=False), [blue, teal, amber], ["o", "s", "^"]
    ):
        d = part[part.converged == 1]
        for axis, col in [(ax, "overshoot"), (bx, "steady")]:
            axis.plot(d.settling, d[col], marker, ms=8, alpha=0.8, color=color, label=k)
    for axis, unit in [(ax, "Overshoot (%)"), (bx, "Steady-state error (%)")]:
        axis.set(xlabel="Settling time (s)", ylabel=unit, xlim=(1.4, 10))
        axis.axvline(2, color=ink, ls=":", lw=1.2)
        axis.text(
            2.15, 0.96, "2 s target", va="top", transform=axis.get_xaxis_transform(), fontsize=9
        )
        axis.legend(loc="upper center", ncol=3, fontsize=9)
        axis.set_ylim(0, axis.get_ylim()[1] * 1.2)
    save(fig, "servo")


def static_modes():
    s = pd.read_csv(ROOT / "zigbee/static.csv")
    fig, (ax, bx) = pair("A    Static error · 5D EKF vs. LM", "B    Output coverage · 189 inputs")
    for axis, col, ylabel in [
        (ax, "median_m", "Median error (m)"),
        (bx, "outputs", "Rows with an estimate"),
    ]:
        modes = ["tight_ekf", "gn_lm", "legacy_tri"]
        for i, (shift, name, c) in enumerate([(0, "Measured", blue), (-20, "All −20 dB", teal)]):
            v = s[s.shift_db == shift].set_index("mode").loc[modes, col]
            bars = axis.bar(np.arange(3) + (i - 0.5) * 0.34, v, 0.31, color=c, label=name)
            axis.bar_label(bars, fmt="%.3f" if col == "median_m" else "%d", padding=3, fontsize=9)
        axis.set_xticks(range(3), ["5D EKF", "LM", "Trilateration"])
        axis.set(ylabel=ylabel, ylim=(0, 1.98 if col == "median_m" else 245))
        axis.legend(loc="upper left", ncol=2, fontsize=9)
    ax.text(2.17, 0.06, "N/A", ha="center", fontsize=9)
    save(fig, "static")


def positions():
    from zigbee.grid import anchors, truths

    data = pd.read_csv(ROOT / "zigbee/grid.csv")
    fig, axes = pair("Recorded RSSI", "Anchor B only, −12 dB added")
    colors = ["#3474ac", "#137b66", "#87589d", "#8a702f", "#d44c29"]
    for ax, scenario in zip(axes, ["base", "one2"]):
        part = data[(data.scenario == scenario) & (data.model == "free")]
        ax.grid(True)
        ax.set(
            aspect="equal", xlim=(-0.18, 2.62), ylim=(-0.15, 2.32), xlabel="x (m)", ylabel="y (m)"
        )
        for label, (x, y) in zip("ABC", anchors):
            ax.scatter(x, y, marker="^", s=65, color=ink, zorder=5)
            ax.annotate(label, (x, y), xytext=(-12, 4), textcoords="offset points", weight="bold")
        for i, (x, y) in enumerate(truths, 1):
            rows = part[part.point == i]
            color = colors[i - 1]
            unique = rows.groupby(["xhat", "yhat"]).size().reset_index(name="n")
            ax.scatter(
                unique.xhat,
                unique.yhat,
                s=14 + 12 * unique.n,
                color=color,
                alpha=0.5,
                lw=0.5,
                edgecolors="white",
            )
            ax.scatter(x, y, color=color, marker="x", s=70, lw=2.2, zorder=4)
            ax.annotate(
                f"P{i}",
                (x, y),
                xytext=(6, 5),
                textcoords="offset points",
                weight="bold",
                color=color,
            )
    save(fig, "positions")


if __name__ == "__main__":
    positions()
    localization()
    motor()
    servo()
    static_modes()
