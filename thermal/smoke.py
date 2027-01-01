"""Exercise the recovered appendix in a temporary directory on generated rows."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import train


def main():
    rng = np.random.default_rng(17)
    data = pd.DataFrame(
        rng.normal(size=(300, len(train.RAW_FEATURE_COLUMNS))), columns=train.RAW_FEATURE_COLUMNS
    )
    data["profile_id"] = np.repeat(np.arange(10), 30)
    data["pm"] = data["coolant"] + rng.normal(size=len(data))
    assert len(train.get_feature_columns()) == 27
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(train.__file__, root / "train.py")
        data.to_csv(root / "data.csv", index=False)
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            LOKY_MAX_CPU_COUNT="2",
        )
        subprocess.run(
            [sys.executable, "train.py"], cwd=root, env=env, stdout=subprocess.DEVNULL, check=True
        )
        paths = train.ProjectPaths.from_base(root)
        scores = pd.read_csv(paths.metrics_path)
        assert len(scores) == 3 and np.isfinite(scores.RMSE).all()
        assert (paths.model_dir / "best_model.pkl").exists()
        assert len(list(paths.figure_dir.glob("*.png"))) >= 5
    print("Three pipelines, export and prediction passed on synthetic rows only.")


if __name__ == "__main__":
    main()
