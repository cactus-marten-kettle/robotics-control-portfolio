"""Compare a random split to held-out profiles. Never uses profile_id as input."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline

cols = "u_q u_d i_q i_d motor_speed torque ambient coolant stator_winding stator_tooth stator_yoke".split()


def audit(df):
    x = df[cols].copy()
    x["I"] = np.hypot(x.i_q, x.i_d)
    x["U"] = np.hypot(x.u_q, x.u_d)
    x["power_proxy"] = x.i_q * x.u_q + x.i_d * x.u_d
    x["gap"] = x.stator_winding - x.coolant
    y = df.pm
    g = df.profile_id
    assert g.nunique() >= 5 and g.notna().all() and y.notna().all()
    rows = []
    for name, folds in [
        ("row", [train_test_split(np.arange(len(x)), test_size=0.2, random_state=42)]),
        ("profile", GroupKFold(5).split(x, y, g)),
    ]:
        for k, (a, b) in enumerate(folds):
            overlap = set(g.iloc[a]) & set(g.iloc[b])
            if name == "profile":
                assert not overlap
            m = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(n_estimators=45, n_jobs=2, random_state=42),
            )
            yp = m.fit(x.iloc[a], y.iloc[a]).predict(x.iloc[b])
            rows.append(
                [
                    name,
                    k,
                    len(b),
                    len(overlap),
                    mean_absolute_error(y.iloc[b], yp),
                    np.sqrt(mean_squared_error(y.iloc[b], yp)),
                    r2_score(y.iloc[b], yp),
                ]
            )
    return pd.DataFrame(rows, columns="split fold test_rows common_profiles MAE RMSE R2".split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="CSV of motor samples")
    parser.add_argument(
        "--self-test", action="store_true", help="Check splitting on synthetic profiles"
    )
    args = parser.parse_args()
    if args.self_test == (args.csv is not None):
        parser.error("Provide either a CSV path or --self-test.")
    if args.self_test:
        df = pd.DataFrame(np.random.default_rng(8).normal(size=(100, 12)), columns=cols + ["pm"])
        df["profile_id"] = np.repeat(np.arange(10), 10)
        results = audit(df)
        assert len(results) == 6 and results.iloc[1:].common_profiles.sum() == 0
        print("Synthetic routing check passed. No motor results generated.")
    else:
        audit(pd.read_csv(args.csv)).to_csv(
            Path(__file__).with_name("group_results.csv"), index=False
        )
