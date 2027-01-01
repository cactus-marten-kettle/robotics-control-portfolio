"""Replay the desktop estimators without serial devices or wall-clock timing."""

from pathlib import Path

import config
import locate
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRUTH = [(1.23, 0.71), (0.71, 0.41), (1.75, 0.41), (1.23, 1.31), (0.19, 0.11)]
KEYS = [k for k, *_ in locate.ALGO_REGISTRY]


def static_replay(data):
    cfg = config.load()
    cfg.map_w, cfg.map_h = 2.45, 2.12
    cfg.rssi_d0, cfg.pathloss_n = -43.0, 3.1
    cfg.smooth_window, cfg.grid_step_m = 3, 0.05
    cfg.nodes = [config.Node("A", 2.45, 0), config.Node("B", 0, 0), config.Node("C", 1.225, 2.121)]
    for shift in [0, -20]:
        for key in KEYS:
            arena = locate.MultiAlgoArena(cfg, pf_seed=2026)
            errors = []
            for point, part in data.groupby("point"):
                arena.reset()
                for i, row in part.iterrows():
                    r = [float(v + shift) if v > -120 else -128.0 for v in row.iloc[1:]]
                    pos = arena.step(r, now=i * 0.2, active_solver=key, run_all=False).get(key)
                    if pos is not None:
                        errors.append(np.linalg.norm(np.array(pos) - TRUTH[point - 1]))
            yield dict(
                mode=key,
                shift_db=shift,
                inputs=len(data),
                outputs=len(errors),
                median_m=np.median(errors) if errors else np.nan,
                p90_m=np.percentile(errors, 90) if errors else np.nan,
            )


def assemble(part, cfg):
    assembler = locate.SeqAssembler(4, cfg.fp_max_rssi, merge_timeout_s=0.18)
    for row in part.itertuples(index=False):
        t = row.rel_ms / 1000
        packet = dict(type="D", seq=row.seq, ms=row.rel_ms, rssi=list(row[3:]))
        for frame in assembler.push(packet, now=t):
            yield t, frame["rssi"]
    for frame in assembler.flush_expired(t + 0.5):
        yield t + 0.2, frame["rssi"]


def walk_replay(data):
    cfg = config.load()
    cfg.grid_step_m, cfg.smooth_window = 0.05, 3
    for session, part in data.groupby("session"):
        counts = (part[["r1", "r2", "r3", "r4"]] > -120).sum(axis=1)
        frames = list(assemble(part, cfg))
        print("Session", session, len(part), "rows,", len(frames), "assembled frames", flush=True)
        for key in KEYS:
            arena = locate.MultiAlgoArena(cfg, pf_seed=2026)
            points = [
                arena.step(r, now=t, active_solver=key, run_all=False).get(key) for t, r in frames
            ]
            xy = np.array([p for p in points if p is not None])
            jumps = np.linalg.norm(np.diff(xy, axis=0), axis=1) if len(xy) > 1 else [np.nan]
            yield dict(
                session=session,
                mode=key,
                rows=len(part),
                all4=(counts == 4).sum(),
                at_least3=(counts >= 3).sum(),
                assembled=len(frames),
                outputs=len(xy),
                p95_step_m=np.percentile(jumps, 95),
            )


if __name__ == "__main__":
    for name, func, source in [
        ("static", static_replay, "measurements"),
        ("walk", walk_replay, "sessions"),
    ]:
        result = pd.DataFrame(func(pd.read_csv(ROOT / (source + ".csv"))))
        result.to_csv(ROOT / (name + ".csv"), index=False, float_format="%.6f")
        print(result.head(9))
