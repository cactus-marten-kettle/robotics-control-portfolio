# -*- coding: utf-8 -*-
"""配置加载与保存。所有可调参数集中在 config.json，代码里不写死。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")


@dataclass
class Node:
    name: str
    x: float
    y: float
    height: float = 0.0
    ieee: str = ""  # IEEE 低 2 字节（4 位 hex），用于把协调器槽位映射到本节点
    rssi_offset: float = 0.0  # 该板的 RSSI 系统偏差(dB)，实测标定后填入，解算前扣除
    enabled: bool = True  # 是否参与定位解算（例如协调器第 4 槽可一键开关）


@dataclass
class Config:
    map_w: float
    map_h: float
    grid: float
    port: str
    baudrate: int
    timeout_s: float
    reconnect_s: float
    nodes: List[Node]
    rssi_d0: float
    d0: float
    pathloss_n: float
    fp_db_path: str
    fp_k: int
    fp_max_rssi: int
    locate_mode: str
    smooth_window: int
    kf_accel_std: float
    kf_meas_std: float
    record_dir: str
    # v2/v2.5 动态跟踪参数（兼容旧 config.json，缺省取稳健默认值）
    solver: str = "evo_imm_bayes"
    rssi_sigma: float = 4.5
    common_lambda: float = 0.08
    huber_delta: float = 6.0
    max_speed_mps: float = 1.4
    grid_step_m: float = 0.08

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def node_xy(self):
        return [(n.x, n.y) for n in self.nodes]


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)


def load(path: str = CONFIG_PATH) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    m, s, pl, fp, lc, rc = (
        raw["map"],
        raw["serial"],
        raw["pathloss"],
        raw["fingerprint"],
        raw["locate"],
        raw["recording"],
    )

    nodes = [
        Node(
            name=n["name"],
            x=float(n["x"]),
            y=float(n["y"]),
            height=float(n.get("height", 0.0)),
            ieee=str(n.get("ieee", "") or "").strip().upper().replace("0X", ""),
            rssi_offset=float(n.get("rssi_offset", 0.0) or 0.0),
            enabled=bool(n.get("enabled", True)),
        )
        for n in raw["nodes"]
    ]
    if len(nodes) < 3:
        raise ValueError("参考节点至少 3 个，否则无法解算平面坐标")

    return Config(
        map_w=float(m["width_m"]),
        map_h=float(m["height_m"]),
        grid=float(m["grid_m"]),
        port=str(s["port"]),
        baudrate=int(s["baudrate"]),
        timeout_s=float(s["timeout_s"]),
        reconnect_s=float(s["reconnect_s"]),
        nodes=nodes,
        rssi_d0=float(pl["rssi_d0"]),
        d0=float(pl["d0_m"]),
        pathloss_n=float(pl["n"]),
        fp_db_path=_abs(fp["db_path"]),
        fp_k=int(fp["k"]),
        fp_max_rssi=int(fp["max_rssi"]),
        locate_mode=str(lc["mode"]),
        smooth_window=int(lc.get("smooth_window", 3)),
        kf_accel_std=float(lc.get("kf_accel_std", 0.6)),
        kf_meas_std=float(lc.get("kf_meas_std", 1.0)),
        record_dir=_abs(rc["out_dir"]),
        solver=str(lc.get("solver", "hybrid_bayes")),
        rssi_sigma=float(lc.get("rssi_sigma", 4.5)),
        common_lambda=float(lc.get("common_lambda", 0.08)),
        huber_delta=float(lc.get("huber_delta", 6.0)),
        max_speed_mps=float(lc.get("max_speed_mps", 1.4)),
        grid_step_m=float(lc.get("grid_step_m", 0.08)),
    )
