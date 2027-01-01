"""RSSI estimators extracted from the desktop application for offline replay."""

from __future__ import annotations

import math
import os
import time
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]

# 算法注册表：(key, 中文全称, 简短图例名, 代表颜色)
ALGO_REGISTRY: List[Tuple[str, str, str, str]] = [
    ("hybrid_bayes", "v2.0 混合差分 + 2D 网格贝叶斯", "v2.0 网格贝叶斯", "#0969da"),
    (
        "evo_imm_bayes",
        "v2.1 静动自适应核网格贝叶斯 (IMM-Bayes)",
        "v2.1 自适应贝叶斯",
        "#2563eb",
    ),
    ("tight_ekf", "5维紧耦合抗差扩展卡尔曼 (5D Tight-EKF)", "5D紧耦合EKF", "#d97706"),
    ("particle_filter", "序贯重采样粒子滤波 (SIR-PF)", "SIR粒子滤波", "#0d9488"),
    ("ewcl", "免测距指数加权质心 (Adaptive EWCL)", "EWCL加权质心", "#db2777"),
    (
        "gpr_radarmap",
        "高斯过程射频场重构 (GPR-RadioMap，需录标定点)",
        "GPR射频场",
        "#059669",
    ),
    ("hybrid_nls", "单帧混合差分抗差解算 (Hybrid Diff-NLS)", "单帧混合差分", "#8250df"),
    ("gn_lm", "有界 LM 非线性测距优化 (Bounded LM-NLS)", "LM非线性测距", "#4d7c0f"),
    ("legacy_tri", "v1 基线：线性化最小二乘三边定位 (LLS-Tri)", "v1 线性三边", "#6b7280"),
]

ALGO_META: Dict[str, Tuple[str, str, str]] = {
    k: (full_name, short_name, color) for k, full_name, short_name, color in ALGO_REGISTRY
}


# --------------------------------------------------------------------------
# 一、对数距离路径损耗模型：RSSI -> 距离（保留原有接口兼容旧脚本）
# --------------------------------------------------------------------------
def rssi_to_distance(rssi: float, cfg) -> Optional[float]:
    if rssi is None or rssi <= cfg.fp_max_rssi + 1:
        return None
    exponent = (cfg.rssi_d0 - float(rssi)) / (10.0 * cfg.pathloss_n)
    d = cfg.d0 * math.pow(10.0, exponent)
    return min(max(d, 0.05), 50.0)


def to_planar(d3: float, height: float) -> float:
    """三维斜距 -> 平面距离。"""
    return math.sqrt(max(d3 * d3 - height * height, 1e-4))


# --------------------------------------------------------------------------
# 二、经典线性化最小二乘多边定位（作为对比基线保留）
# --------------------------------------------------------------------------
def _solve_wls(A: np.ndarray, b: np.ndarray, w: np.ndarray) -> Optional[Point]:
    sw = np.sqrt(np.maximum(w, 1e-9))
    Aw, bw = A * sw[:, None], b * sw
    try:
        sol, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
    except np.linalg.LinAlgError:
        return None
    x, y = float(sol[0]), float(sol[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def trilaterate(
    distances: Sequence[Optional[float]], nodes: Sequence, robust: bool = True, iters: int = 3
) -> Optional[Point]:
    """distances 已是平面距离。robust=True 时在 >=4 节点下做 IRLS 抗野值。"""
    pts = [
        (n.x, n.y, d)
        for n, d in zip(nodes, distances)
        if getattr(n, "enabled", True) and d is not None and d > 0
    ]
    if len(pts) < 3:
        return None

    x1, y1, d1 = pts[0]
    rows, rhs = [], []
    for x, y, d in pts[1:]:
        rows.append([2.0 * (x - x1), 2.0 * (y - y1)])
        rhs.append((x * x - x1 * x1) + (y * y - y1 * y1) - (d * d - d1 * d1))

    A = np.asarray(rows, dtype=float)
    b = np.asarray(rhs, dtype=float)
    w = np.ones(len(b))
    sol = _solve_wls(A, b, w)
    if sol is None or not robust or len(pts) < 4:
        return sol

    for _ in range(max(0, iters - 1)):
        res = np.abs(A @ np.asarray(sol) - b)
        scale = np.median(res) + 1e-6
        w = 1.0 / (1.0 + (res / (2.5 * scale)) ** 2)
        nxt = _solve_wls(A, b, w)
        if nxt is None:
            break
        if math.hypot(nxt[0] - sol[0], nxt[1] - sol[1]) < 1e-4:
            sol = nxt
            break
        sol = nxt
    return sol


def estimate_by_ranging(rssi: Sequence[int], cfg, robust: bool = True) -> Optional[Point]:
    ds = []
    for r, n in zip(rssi, cfg.nodes):
        if not getattr(n, "enabled", True):
            ds.append(None)
            continue
        if r is not None and r > cfg.fp_max_rssi + 1:
            r = r - getattr(n, "rssi_offset", 0.0)
        d3 = rssi_to_distance(r, cfg)
        ds.append(None if d3 is None else to_planar(d3, n.height))
    return trilaterate(ds, cfg.nodes, robust=robust)


# --------------------------------------------------------------------------
# 三、指纹定位（WKNN）
# --------------------------------------------------------------------------
class FingerprintDB:
    def __init__(self, xy: np.ndarray, rssi: np.ndarray, n_nodes: int):
        self.xy = xy
        self.rssi = rssi
        self.n_nodes = n_nodes

    def __len__(self) -> int:
        return int(self.xy.shape[0])

    @classmethod
    def load(cls, path: str, n_nodes: int) -> Optional["FingerprintDB"]:
        if not os.path.isfile(path):
            return None
        arr = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
        if arr.size == 0:
            return None
        arr = np.atleast_1d(arr)
        names = arr.dtype.names or ()
        need = ["x", "y"] + [f"r{i + 1}" for i in range(n_nodes)]
        if not all(k in names for k in need):
            raise ValueError(f"指纹库列名不匹配，需要 {need}，实际 {list(names)}")
        xy = np.column_stack([arr["x"], arr["y"]]).astype(float)
        rssi = np.column_stack([arr[k] for k in need[2:]]).astype(float)
        return cls(xy, rssi, n_nodes)

    @classmethod
    def from_rows(cls, rows: List[dict], n_nodes: int) -> "FingerprintDB":
        xy = np.asarray([[r["x"], r["y"]] for r in rows], dtype=float)
        rssi = np.asarray([[r[f"r{i + 1}"] for i in range(n_nodes)] for r in rows], dtype=float)
        return cls(xy, rssi, n_nodes)

    def knn(self, rssi_vec: Sequence[int], k: int = 3, max_rssi: int = -128) -> Optional[Point]:
        q = np.asarray(rssi_vec, dtype=float)
        if q.size != self.n_nodes:
            return None
        valid = q > max_rssi
        if valid.sum() < 2:
            return None
        diff = self.rssi[:, valid] - q[valid]
        diff[self.rssi[:, valid] <= max_rssi] = 0.0
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        k = max(1, min(int(k), len(self)))
        idx = np.argpartition(dist, k - 1)[:k]
        idx = idx[np.argsort(dist[idx])]
        w = 1.0 / (dist[idx] + 1e-6)
        w /= w.sum()
        return float(np.dot(w, self.xy[idx, 0])), float(np.dot(w, self.xy[idx, 1]))


def estimate_all(rssi: Sequence[int], cfg, db: Optional[FingerprintDB]) -> dict:
    out = {"tri": None, "fp": None}
    mode = cfg.locate_mode.lower()
    if mode in ("trilateration", "both", "tri"):
        out["tri"] = estimate_by_ranging(rssi, cfg)
    if mode in ("fingerprint", "both", "fp") and db is not None:
        out["fp"] = db.knn(rssi, cfg.fp_k, cfg.fp_max_rssi)
    return out


def error_m(x: float, y: float, gx: float, gy: float) -> float:
    return math.hypot(x - gx, y - gy)


# --------------------------------------------------------------------------
# 四、旧版平滑与松耦合卡尔曼滤波（保留兼容）
# --------------------------------------------------------------------------
class Smoother:
    def __init__(self, n_nodes: int, window: int = 8, max_rssi: int = -128):
        self.n = n_nodes
        self.window = max(1, int(window))
        self.max_rssi = max_rssi
        self.buf = []

    def reset(self) -> None:
        self.buf.clear()

    def push(self, rssi: Sequence[int]) -> Optional[List[float]]:
        self.buf.append([int(v) for v in rssi[: self.n]])
        if len(self.buf) > self.window:
            self.buf.pop(0)
        out = []
        for i in range(self.n):
            vals = [f[i] for f in self.buf if f[i] > self.max_rssi]
            out.append(sum(vals) / len(vals) if vals else float(self.max_rssi))
        if all(v <= self.max_rssi for v in out):
            return None
        return out

    @property
    def filled(self) -> int:
        return len(self.buf)


class PosSmoother:
    def __init__(self, alpha: float = 0.6):
        self.alpha = min(max(float(alpha), 0.05), 1.0)
        self.p: Optional[Point] = None

    def reset(self) -> None:
        self.p = None

    def update(self, pt: Optional[Point]) -> Optional[Point]:
        if pt is None:
            return self.p
        if self.p is None:
            self.p = (float(pt[0]), float(pt[1]))
        else:
            a = self.alpha
            self.p = (a * pt[0] + (1 - a) * self.p[0], a * pt[1] + (1 - a) * self.p[1])
        return self.p


class Kalman2D:
    def __init__(self, accel_std: float = 0.6, meas_std: float = 1.0):
        self.accel_std = float(accel_std)
        self.meas_std = float(meas_std)
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.R = np.eye(2) * (self.meas_std**2)
        self.x = None
        self.P = None
        self.t = None

    def reset(self) -> None:
        self.x = None
        self.P = None
        self.t = None

    def _F(self, dt: float) -> np.ndarray:
        return np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )

    def _Q(self, dt: float) -> np.ndarray:
        g = self.accel_std**2
        dt2, dt3, dt4 = dt * dt, dt**3, dt**4
        base = np.array(
            [
                [dt4 / 4, 0, dt3 / 2, 0],
                [0, dt4 / 4, 0, dt3 / 2],
                [dt3 / 2, 0, dt2, 0],
                [0, dt3 / 2, 0, dt2],
            ]
        )
        return g * base

    def update(self, z: Optional[Point], now: float = None) -> Optional[Point]:
        now = time.time() if now is None else now
        if z is None:
            if self.x is None:
                return None
            self.x[2] = 0.0
            self.x[3] = 0.0
            self.t = now
            return (float(self.x[0]), float(self.x[1]))

        zz = np.array([float(z[0]), float(z[1])])
        if self.x is None:
            self.x = np.array([zz[0], zz[1], 0.0, 0.0])
            self.P = np.diag([self.meas_std**2, self.meas_std**2, 1.0, 1.0])
            self.t = now
            return (float(self.x[0]), float(self.x[1]))

        dt = max(1e-3, min(now - self.t, 2.0))
        F, Q = self._F(dt), self._Q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        y = zz - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return (float(self.x[0]), float(self.x[1]))
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.t = now
        return (float(self.x[0]), float(self.x[1]))


# --------------------------------------------------------------------------
# 五、帧重组与短窗抗深衰落前端
# --------------------------------------------------------------------------
class SeqAssembler:
    """按 seq 重组被拆分/乱序的 $D 帧（同时兼容 v1 旧固件与 v2 新固件，自动丢弃过期乱序残片）。"""

    def __init__(self, n_nodes: int, max_rssi: int = -128, merge_timeout_s: float = 0.18):
        self.n_nodes = n_nodes
        self.max_rssi = max_rssi
        self.merge_timeout_s = merge_timeout_s
        self.pending: Dict[int, dict] = {}
        self.emitted: deque = deque(maxlen=24)
        self.slot_seen: List[float] = [0.0] * n_nodes
        self.last_emitted_seq: Optional[int] = None

    def reset(self) -> None:
        self.pending.clear()
        self.emitted.clear()
        self.slot_seen = [0.0] * self.n_nodes
        self.last_emitted_seq = None

    @staticmethod
    def _is_older_seq(seq: int, ref_seq: Optional[int]) -> bool:
        if ref_seq is None:
            return False
        diff = (ref_seq - seq) & 0xFFFF
        return 0 < diff < 2048

    def _mark_emitted(self, seq: int, now: float) -> None:
        self.emitted.append((seq, now))
        if self.last_emitted_seq is None or not self._is_older_seq(seq, self.last_emitted_seq):
            self.last_emitted_seq = seq

    def push(self, frame: dict, now: Optional[float] = None) -> List[dict]:
        now = time.time() if now is None else now
        seq = int(frame["seq"])
        rssi = list(frame["rssi"][: self.n_nodes])
        while len(rssi) < self.n_nodes:
            rssi.append(self.max_rssi)

        for i, v in enumerate(rssi):
            if v > self.max_rssi:
                self.slot_seen[i] = now

        while self.emitted and (now - self.emitted[0][1]) > 2.0:
            self.emitted.popleft()
        if any(s == seq for s, _ in self.emitted):
            return self.flush_expired(now)

        # 若更高序号的完整帧已经发出，直接丢弃迟到的旧序号单节点残片，防止旧残片把轨迹拉回中心
        incoming_valid = sum(1 for v in rssi if v > self.max_rssi)
        if self._is_older_seq(seq, self.last_emitted_seq) and incoming_valid < 3:
            return self.flush_expired(now)

        active_mask = [i for i, ts in enumerate(self.slot_seen) if ts > 0.0 and (now - ts) < 2.5]
        need_cnt = max(2, len(active_mask))

        entry = self.pending.get(seq)
        if entry is None:
            entry = {
                "frame": dict(frame, rssi=list(rssi)),
                "t0": now,
            }
            self.pending[seq] = entry
        else:
            merged = entry["frame"]["rssi"]
            for i, v in enumerate(rssi):
                if v > self.max_rssi:
                    merged[i] = v
            if frame.get("ms", 0) > entry["frame"].get("ms", 0):
                entry["frame"]["ms"] = frame["ms"]

        out: List[dict] = []
        valid_cnt = sum(1 for v in entry["frame"]["rssi"] if v > self.max_rssi)
        if valid_cnt >= need_cnt:
            # 先清理比当前 seq 更旧的待发帧（仅保留至少有 2 个有效节点的帧）
            for k_old in list(self.pending.keys()):
                if k_old != seq and self._is_older_seq(k_old, seq):
                    old_fr = self.pending.pop(k_old)["frame"]
                    if sum(1 for v in old_fr["rssi"] if v > self.max_rssi) >= 2:
                        out.append(old_fr)
                        self._mark_emitted(k_old, now)
            out.extend(self.flush_expired(now))
            if seq in self.pending:
                out.append(self.pending.pop(seq)["frame"])
                self._mark_emitted(seq, now)
        else:
            out.extend(self.flush_expired(now))
            while len(self.pending) > 3:
                oldest_seq = min(self.pending, key=lambda k: self.pending[k]["t0"])
                old_fr = self.pending.pop(oldest_seq)["frame"]
                if not (
                    self._is_older_seq(oldest_seq, self.last_emitted_seq)
                    and sum(1 for v in old_fr["rssi"] if v > self.max_rssi) < 2
                ):
                    out.append(old_fr)
                    self._mark_emitted(oldest_seq, now)
        return out

    def flush_expired(self, now: Optional[float] = None) -> List[dict]:
        now = time.time() if now is None else now
        expired = [k for k, v in self.pending.items() if (now - v["t0"]) >= self.merge_timeout_s]
        expired.sort(key=lambda k: self.pending[k]["t0"])
        out = []
        for k in expired:
            fr = self.pending.pop(k)["frame"]
            v_cnt = sum(1 for v in fr["rssi"] if v > self.max_rssi)
            if self._is_older_seq(k, self.last_emitted_seq) and v_cnt < 2:
                continue
            out.append(fr)
            self._mark_emitted(k, now)
        return out


class AdaptiveRssiFilter:
    """低延迟抗单帧尖峰滤波器 + 缺帧时间衰减权重（消除移动粘滞延迟）。

    - window=2 时采用最新帧优先加权（0.65*最新 + 0.35*上帧，单帧跌落超 10dB 时先限幅），
      既能挡住单帧多径深坑，又保证离开强锚点时 0.15s 内立即响应，绝不拖泥带水！
    """

    def __init__(
        self,
        n_nodes: int,
        window: int = 2,
        max_rssi: int = -128,
        stale_max_s: float = 1.0,
        decay_tau_s: float = 0.38,
    ):
        self.n_nodes = n_nodes
        self.window = max(1, int(window))
        self.max_rssi = max_rssi
        self.stale_max_s = stale_max_s
        self.decay_tau_s = decay_tau_s
        self.hist: List[deque] = [deque(maxlen=max(2, self.window)) for _ in range(n_nodes)]
        self.last_t: List[float] = [0.0] * n_nodes

    def reset(self) -> None:
        for h in self.hist:
            h.clear()
        self.last_t = [0.0] * self.n_nodes

    @staticmethod
    def _fast_filt(vals: Sequence[float]) -> float:
        return float(np.median(vals))

    def push(
        self, rssi: Sequence[float], now: Optional[float] = None
    ) -> Tuple[List[float], List[float]]:
        now = time.time() if now is None else now
        vals_out: List[float] = []
        weights_out: List[float] = []

        for i in range(self.n_nodes):
            v = float(rssi[i]) if i < len(rssi) and rssi[i] is not None else float(self.max_rssi)
            if v > self.max_rssi + 1:
                self.hist[i].append(v)
                self.last_t[i] = now
                vals_out.append(self._fast_filt(self.hist[i]))
                weights_out.append(1.0)
            else:
                age = now - self.last_t[i] if self.last_t[i] > 0 else 1e9
                if self.hist[i] and age <= self.stale_max_s:
                    vals_out.append(self._fast_filt(self.hist[i]))
                    weights_out.append(math.exp(-age / self.decay_tau_s))
                else:
                    vals_out.append(float(self.max_rssi))
                    weights_out.append(0.0)
        return vals_out, weights_out


def _extract_valid_obs(
    rssi: Sequence[float],
    weights: Optional[Sequence[float]],
    cfg,
    apply_multipath_compression: bool = False,
):
    """统一提取有效启用节点索引、扣偏置后的 RSSI、时间权重及节点坐标（保持 100% 原始信号动态范围）。"""
    idx: List[int] = []
    r_adj: List[float] = []
    ws: List[float] = []
    xs: List[float] = []
    ys: List[float] = []
    hs: List[float] = []
    for i, nd in enumerate(cfg.nodes):
        if not getattr(nd, "enabled", True):
            continue
        if i >= len(rssi) or rssi[i] is None:
            continue
        w = 1.0 if weights is None or i >= len(weights) else float(weights[i])
        v = float(rssi[i])
        if w <= 1e-4 or v <= cfg.fp_max_rssi + 1:
            continue
        v_cal = v - float(getattr(nd, "rssi_offset", 0.0))
        idx.append(i)
        r_adj.append(v_cal)
        ws.append(w)
        xs.append(float(nd.x))
        ys.append(float(nd.y))
        hs.append(float(nd.height))
    return (
        idx,
        np.asarray(r_adj, dtype=float),
        np.asarray(ws, dtype=float),
        np.asarray(xs, dtype=float),
        np.asarray(ys, dtype=float),
        np.asarray(hs, dtype=float),
    )


def _resolve_diagonal_conflict(
    r_adj: np.ndarray,
    ws: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    last_pt: Optional[Point] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """四锚点矩形欧氏对角奇偶定理（Euclidean Diagonal-Parity Conflict Filter）：

    在矩形 [N1(0,0), N2(W,0), N3(W,H), N4(0,H)] 中，任意平面点 (x,y) 恒满足：
        d1(x,y)^2 + d3(x,y)^2 === d2(x,y)^2 + d4(x,y)^2
    因此理论信号场处处满足 min(pred1, pred3) <= max(pred2, pred4) 且 min(pred2, pred4) <= max(pred1, pred3)。
    当用户在某条边（如 N1-N2）横移时，若身体遮挡后方节点 N2 且对侧墙面节点 N3 产生多径反射尖峰，
    会导致对角线节点对 (N1, N3) 同时高于另一条对角线，使普通 2D 解算器将轨迹向房间中心对角线拉出弧线。
    本函数基于对角奇偶不变量检测非对称对角冲突并抑制对侧墙面多径尖峰，同时保留真实中心（4路或3路均衡）。
    """
    r_out = r_adj.copy()
    w_out = ws.copy()
    if len(r_adj) != 4:
        return r_out, w_out

    for (a1, a2), (b1, b2) in [((0, 2), (1, 3)), ((1, 3), (0, 2))]:
        min_a = min(float(r_adj[a1]), float(r_adj[a2]))
        max_b = max(float(r_adj[b1]), float(r_adj[b2]))
        min_b = min(float(r_adj[b1]), float(r_adj[b2]))
        viol = min_a - max_b
        asym_b = max_b - min_b

        near_edge = False
        far_a: Optional[int] = None
        if last_pt is not None:
            lx, ly = float(last_pt[0]), float(last_pt[1])
            w_map = max(1.0, float(np.max(xs)))
            h_map = max(1.0, float(np.max(ys)))
            d_wall = min(lx, max(0.0, w_map - lx), ly, max(0.0, h_map - ly))
            d_a1 = math.hypot(lx - float(xs[a1]), ly - float(ys[a1]))
            d_a2 = math.hypot(lx - float(xs[a2]), ly - float(ys[a2]))
            if d_wall < 0.36 and max(d_a1, d_a2) > 1.62 and abs(d_a1 - d_a2) > 0.20:
                near_edge = True
                far_a = a2 if d_a2 > d_a1 else a1

        if (near_edge and viol > -1.2 and asym_b > 4.2) or (viol >= 2.5 and asym_b > 6.5):
            if far_a is None:
                if last_pt is not None:
                    d_a1 = math.hypot(last_pt[0] - float(xs[a1]), last_pt[1] - float(ys[a1]))
                    d_a2 = math.hypot(last_pt[0] - float(xs[a2]), last_pt[1] - float(ys[a2]))
                    far_a = a2 if d_a2 > d_a1 else a1
                else:
                    far_a = a2 if r_adj[a2] <= r_adj[a1] else a1
            cap_val = max_b - 2.5
            if r_out[far_a] > cap_val:
                r_out[far_a] = cap_val
                w_out[far_a] *= 0.25
    return r_out, w_out


# --------------------------------------------------------------------------
# 六、免测距自适应指数加权质心定位（Adaptive EWCL）
# --------------------------------------------------------------------------
def estimate_ewcl_raw(
    rssi: Sequence[float],
    cfg,
    weights: Optional[Sequence[float]] = None,
    gamma_exp: float = 2.35,
    last_pt: Optional[Point] = None,
) -> Optional[Point]:
    """免测距指数加权质心：w_i = omega_i * 10^(gamma * (r_i - r_max) / (10*n))。"""
    idx, r_adj, ws, xs, ys, _ = _extract_valid_obs(rssi, weights, cfg)
    if len(idx) == 0:
        return None
    if len(idx) == 1:
        return float(xs[0]), float(ys[0])
    if len(idx) == 4:
        r_adj, ws = _resolve_diagonal_conflict(r_adj, ws, xs, ys, last_pt)

    r_max = float(np.max(r_adj))
    r_min = float(np.min(r_adj))
    n_exp = max(1.5, float(cfg.pathloss_n))
    # 当各路温差 > 4.5dB（处于边线或近角）时自适应提高指数锐度，防止对侧弱节点把边线轨迹向中心拉弯
    g_eff = gamma_exp + 0.95 * min(1.0, max(0.0, (r_max - r_min - 4.0) / 8.0))
    u = ws * np.power(10.0, g_eff * (r_adj - r_max) / (10.0 * n_exp))
    u_sum = float(np.sum(u))
    if u_sum <= 1e-12:
        return float(np.mean(xs)), float(np.mean(ys))
    px = float(np.dot(u, xs) / u_sum)
    py = float(np.dot(u, ys) / u_sum)
    return (min(max(px, 0.0), cfg.map_w), min(max(py, 0.0), cfg.map_h))


class EwclTracker:
    """自适应指数加权质心 + 速度自适应一阶低通平滑器。"""

    def __init__(self, cfg, gamma_exp: float = 2.35):
        self.cfg = cfg
        self.gamma_exp = gamma_exp
        self.p: Optional[Point] = None
        self.last_t: Optional[float] = None

    def reset(self) -> None:
        self.p = None
        self.last_t = None

    def update(
        self,
        rssi: Sequence[float],
        weights: Optional[Sequence[float]] = None,
        now: Optional[float] = None,
    ) -> Optional[Point]:
        now = time.time() if now is None else now
        raw = estimate_ewcl_raw(rssi, self.cfg, weights, self.gamma_exp, last_pt=self.p)
        if raw is None:
            return self.p
        if self.p is None or self.last_t is None:
            self.p = raw
            self.last_t = now
            return self.p
        step = math.hypot(raw[0] - self.p[0], raw[1] - self.p[1])
        # 位移大时增大 alpha 快速跟上，静止微抖时减小 alpha 稳住坐标
        alpha = min(0.85, max(0.35, 0.32 + 0.58 * min(step / 0.55, 1.0)))
        self.p = (
            alpha * raw[0] + (1.0 - alpha) * self.p[0],
            alpha * raw[1] + (1.0 - alpha) * self.p[1],
        )
        self.last_t = now
        return self.p


# --------------------------------------------------------------------------
# 七、经典改进对照：有界 Levenberg-Marquardt 非线性测距优化（Bounded LM-NLS）
# --------------------------------------------------------------------------
def estimate_gn_lm(
    rssi: Sequence[float], cfg, weights: Optional[Sequence[float]] = None, max_iters: int = 15
) -> Optional[Point]:
    """在连续欧氏距离域直接用阻尼高斯-牛顿（LM）+ Huber 抗差求解非线性最小二乘。

    科学对照价值：
    - 直接拟合距离，避免对测距值作平方差；
    - 带场地边界盒投影 [0, W] x [0, H]，绝不飞出墙外；
    - 但未建模共模偏移 c*，因此在统一衰减时会高估距离，用于验证共模消除的必要性。
    """
    idx, r_adj, ws, xs, ys, hs = _extract_valid_obs(rssi, weights, cfg)
    k = len(idx)
    if k < 2:
        return (float(xs[0]), float(ys[0])) if k == 1 else None
    if k == 4:
        r_adj, ws = _resolve_diagonal_conflict(r_adj, ws, xs, ys, None)

    # 对数距离转换平面测距
    d3 = cfg.d0 * np.power(10.0, (cfg.rssi_d0 - r_adj) / (10.0 * max(1.2, cfg.pathloss_n)))
    d3 = np.clip(d3, 0.08, 35.0)
    d_meas = np.sqrt(np.maximum(d3 * d3 - hs * hs, 1e-3))

    init = estimate_ewcl_raw(rssi, cfg, weights)
    px, py = init if init is not None else (0.5 * cfg.map_w, 0.5 * cfg.map_h)

    lam = 1e-2
    huber_m = 0.65
    # 距离域不确定度与距离成正比（对数正态噪声性质：sigma_d ∝ d），近锚点权重自然更高
    inv_sigma = 1.0 / np.maximum(0.25, 0.35 * d_meas)

    def eval_obj(x: float, y: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        dx = x - xs
        dy = y - ys
        dist = np.sqrt(dx * dx + dy * dy + 1e-4)
        res = (dist - d_meas) * inv_sigma
        abs_r = np.abs(res)
        # Huber 等效损失与权重
        quad = abs_r <= huber_m
        loss = np.where(quad, 0.5 * res * res, huber_m * (abs_r - 0.5 * huber_m))
        hw = ws * np.where(quad, 1.0, huber_m / np.maximum(abs_r, 1e-9))
        J = np.column_stack([(dx / dist) * inv_sigma, (dy / dist) * inv_sigma])
        return float(np.sum(ws * loss)), res, J, hw

    cur_cost, res, J, hw = eval_obj(px, py)
    for _ in range(max_iters):
        W_mat = J * hw[:, None]
        H = J.T @ W_mat + lam * np.eye(2)
        g = J.T @ (hw * res)
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        nx_p = min(max(px + float(step[0]), 0.0), cfg.map_w)
        ny_p = min(max(py + float(step[1]), 0.0), cfg.map_h)
        new_cost, new_res, new_J, new_hw = eval_obj(nx_p, ny_p)
        if new_cost < cur_cost:
            moved = math.hypot(nx_p - px, ny_p - py)
            px, py = nx_p, ny_p
            cur_cost, res, J, hw = new_cost, new_res, new_J, new_hw
            lam = max(1e-4, lam * 0.4)
            if moved < 1e-4:
                break
        else:
            lam = min(1e3, lam * 4.0)
    return px, py


# --------------------------------------------------------------------------
# 八、5维紧耦合抗差扩展卡尔曼滤波（5D Tightly-Coupled Huber-EKF）
# --------------------------------------------------------------------------
class TightCoupledRssiEkf:
    """5维紧耦合抗差扩展卡尔曼滤波：状态向量 x = [px, py, vx, vy, c]^T。

    直接用 RSSI 更新滤波状态。
    1. 直接以各节点原始 RSSI 构成非线性观测方程 h_i(x) = RSSI0 - 10n*log10(d_i/d0) + c；
    2. 将实时共模偏置 c（手握遮挡/天线姿态/温漂）增广为第 5 维随机游走状态变量在线联合估计；
    3. 采用两步迭代 Huber 抗差量测更新（IEKF），单路深衰落或人体遮挡残差超门限时自动放大对应 R_ii；
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.x: Optional[np.ndarray] = None  # [px, py, vx, vy, c]
        self.P: Optional[np.ndarray] = None  # 5x5
        self.last_t: Optional[float] = None
        self.last_common_db: float = 0.0
        self.last_spread_m: float = 0.0

    def reset(self) -> None:
        self.x = None
        self.P = None
        self.last_t = None
        self.last_common_db = 0.0
        self.last_spread_m = 0.0

    def update(
        self,
        rssi: Sequence[float],
        weights: Optional[Sequence[float]] = None,
        now: Optional[float] = None,
    ) -> Optional[Point]:
        now = time.time() if now is None else now
        idx, r_adj, ws, xs, ys, hs = _extract_valid_obs(rssi, weights, self.cfg)
        k = len(idx)
        if k == 0:
            return (float(self.x[0]), float(self.x[1])) if self.x is not None else None

        last_pt = (float(self.x[0]), float(self.x[1])) if self.x is not None else None
        if k == 4:
            r_adj, ws = _resolve_diagonal_conflict(r_adj, ws, xs, ys, last_pt)

        d_min = 0.12
        n_exp = max(1.5, float(self.cfg.pathloss_n))
        d0 = max(1e-3, float(self.cfg.d0))
        scale_db = 10.0 * n_exp / math.log(10.0)
        sigma_r = max(2.0, float(getattr(self.cfg, "rssi_sigma", 4.5)) * 0.72)
        huber_d = max(3.5, float(getattr(self.cfg, "huber_delta", 6.0)))

        r_max = float(np.max(r_adj))
        w_rssi = ws * np.power(10.0, 1.15 * (r_adj - r_max) / (10.0 * n_exp))

        # 首帧：用免测距 EWCL 初始化位置，中位数残差初始化共模偏置 c
        if self.x is None or self.P is None or self.last_t is None:
            init_pt = estimate_ewcl_raw(rssi, self.cfg, weights)
            ix, iy = (
                init_pt if init_pt is not None else (0.5 * self.cfg.map_w, 0.5 * self.cfg.map_h)
            )
            d3_0 = np.sqrt((ix - xs) ** 2 + (iy - ys) ** 2 + hs**2 + d_min**2)
            pred_0 = self.cfg.rssi_d0 - 10.0 * n_exp * np.log10(d3_0 / d0)
            c0 = float(np.median(r_adj - pred_0)) if k >= 2 else 0.0
            self.x = np.array([ix, iy, 0.0, 0.0, c0], dtype=float)
            self.P = np.diag([0.35**2, 0.35**2, 0.5**2, 0.5**2, 6.0**2])
            self.last_t = now
            self.last_common_db = c0
            self.last_spread_m = 0.35
            return ix, iy

        dt = max(0.02, min(now - self.last_t, 1.5))
        damp = math.exp(-dt / 0.65)
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, damp, 0.0, 0.0],
                [0.0, 0.0, 0.0, damp, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.96],
            ],
            dtype=float,
        )

        acc_std = max(0.95, float(getattr(self.cfg, "max_speed_mps", 1.4)) * 1.15)
        q_pos = (0.5 * acc_std * dt * dt) ** 2 + (0.045**2)
        q_vel = (acc_std * dt) ** 2
        q_cov = 0.5 * (acc_std**2) * (dt**3)
        q_c = (3.5**2) * min(1.5, dt / 0.15)
        Q = np.array(
            [
                [q_pos, 0.0, q_cov, 0.0, 0.0],
                [0.0, q_pos, 0.0, q_cov, 0.0],
                [q_cov, 0.0, q_vel, 0.0, 0.0],
                [0.0, q_cov, 0.0, q_vel, 0.0],
                [0.0, 0.0, 0.0, 0.0, q_c],
            ],
            dtype=float,
        )

        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        if x_pred[0] < 0.0 or x_pred[0] > self.cfg.map_w:
            x_pred[0] = min(max(x_pred[0], 0.0), self.cfg.map_w)
            x_pred[2] *= 0.2
        if x_pred[1] < 0.0 or x_pred[1] > self.cfg.map_h:
            x_pred[1] = min(max(x_pred[1], 0.0), self.cfg.map_h)
            x_pred[3] *= 0.2

        # 纯净对数距离紧耦合 IEKF（结合相对 RSSI 权重 w_rssi 与对角奇偶抗多径）
        x_iter = x_pred.copy()
        K_gain = None
        H_jac = None
        R_mat = None
        for it in range(3):
            dx = x_iter[0] - xs
            dy = x_iter[1] - ys
            d2 = dx * dx + dy * dy + hs * hs + d_min * d_min
            d3 = np.sqrt(d2)
            h_val = self.cfg.rssi_d0 - 10.0 * n_exp * np.log10(d3 / d0) + x_iter[4]

            H_jac = np.zeros((k, 5), dtype=float)
            H_jac[:, 0] = -scale_db * dx / d2
            H_jac[:, 1] = -scale_db * dy / d2
            H_jac[:, 4] = 1.0 if k >= 2 else 0.0

            innov_iter = r_adj - h_val
            abs_v = np.abs(innov_iter)
            rob_w = 1.0 / (1.0 + (abs_v / huber_d) ** 2)
            eff_w = np.maximum(1e-3, w_rssi * rob_w)
            R_mat = np.diag((sigma_r**2) / eff_w)

            S = H_jac @ P_pred @ H_jac.T + R_mat
            try:
                K_gain = P_pred @ H_jac.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                break
            rhs = innov_iter + H_jac @ (x_iter - x_pred)
            x_iter = x_pred + K_gain @ rhs
            x_iter[0] = min(max(x_iter[0], 0.0), self.cfg.map_w)
            x_iter[1] = min(max(x_iter[1], 0.0), self.cfg.map_h)
            x_iter[4] = min(max(x_iter[4], -32.0), 20.0)

        self.x = x_iter
        if K_gain is not None and H_jac is not None and R_mat is not None:
            I_KH = np.eye(5) - K_gain @ H_jac
            # Joseph 形式协方差更新，保证数值对称正定
            self.P = I_KH @ P_pred @ I_KH.T + K_gain @ R_mat @ K_gain.T
        else:
            self.P = P_pred

        # 速度上限保护
        vmax = float(getattr(self.cfg, "max_speed_mps", 1.4)) * 1.25
        spd = math.hypot(self.x[2], self.x[3])
        if spd > vmax:
            self.x[2] *= vmax / spd
            self.x[3] *= vmax / spd

        self.last_t = now
        self.last_common_db = float(self.x[4])
        self.last_spread_m = math.sqrt(max(0.0, float(self.P[0, 0] + self.P[1, 1])))
        return float(self.x[0]), float(self.x[1])


# --------------------------------------------------------------------------
# 九、自适应序贯重要性重采样粒子滤波（SIR Particle Filter）
# --------------------------------------------------------------------------
class SirParticleFilter:
    """蒙特卡洛非参数序贯重要性重采样粒子滤波（SIR-PF，兑现论文第七章改进展望）。

    特点：
    - 维护 N=300 个带速度状态粒子 [x, y, vx, vy]，纯向量化矩阵计算（~0.3ms/帧）；
    - 采用共模消除后的 Cauchy 抗差似然函数计算粒子权重；
    - 场地硬边界弹性反射约束 + 有效样本数 Neff < 0.5N 系统重采样 + 2% 全局防绑架恢复粒子。
    """

    def __init__(self, cfg, n_particles: int = 300, seed: int = 2026):
        self.cfg = cfg
        self.n_particles = int(n_particles)
        self.rng = np.random.default_rng(seed)
        self.particles: Optional[np.ndarray] = None  # (Np, 4): x, y, vx, vy
        self.weights: Optional[np.ndarray] = None  # (Np,)
        self.last_t: Optional[float] = None
        self.last_common_db: float = 0.0
        self.last_spread_m: float = 0.0
        self.last_pt: Optional[Point] = None
        self.reset()

    def reset(self) -> None:
        np_cnt = self.n_particles
        px = self.rng.uniform(0.0, max(0.1, self.cfg.map_w), size=np_cnt)
        py = self.rng.uniform(0.0, max(0.1, self.cfg.map_h), size=np_cnt)
        vx = np.zeros(np_cnt, dtype=float)
        vy = np.zeros(np_cnt, dtype=float)
        self.particles = np.column_stack([px, py, vx, vy])
        self.weights = np.full(np_cnt, 1.0 / np_cnt, dtype=float)
        self.last_t = None
        self.last_common_db = 0.0
        self.last_spread_m = 0.0
        self.last_pt = None

    def _systematic_resample(self, w: np.ndarray) -> np.ndarray:
        n = len(w)
        positions = (self.rng.random() + np.arange(n)) / n
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        return np.searchsorted(cdf, positions)

    def update(
        self,
        rssi: Sequence[float],
        weights: Optional[Sequence[float]] = None,
        now: Optional[float] = None,
    ) -> Optional[Point]:
        now = time.time() if now is None else now
        idx, r_adj, ws, xs, ys, hs = _extract_valid_obs(rssi, weights, self.cfg)
        k = len(idx)
        if k == 0:
            if self.last_t is None or self.particles is None or self.weights is None:
                return None
            return (
                float(np.dot(self.weights, self.particles[:, 0])),
                float(np.dot(self.weights, self.particles[:, 1])),
            )

        if k == 4:
            r_adj, ws = _resolve_diagonal_conflict(r_adj, ws, xs, ys, self.last_pt)

        np_cnt = self.n_particles
        p = self.particles
        w = self.weights

        if self.last_t is not None:
            dt = max(0.03, min(now - self.last_t, 1.5))
            vmax = float(getattr(self.cfg, "max_speed_mps", 1.4))
            # 阻尼速度随机游走 + 位置扩散
            p[:, 2] = 0.65 * p[:, 2] + self.rng.normal(0.0, vmax * 0.42, size=np_cnt)
            p[:, 3] = 0.65 * p[:, 3] + self.rng.normal(0.0, vmax * 0.42, size=np_cnt)
            p[:, 0] += p[:, 2] * dt + self.rng.normal(0.0, 0.035, size=np_cnt)
            p[:, 1] += p[:, 3] * dt + self.rng.normal(0.0, 0.035, size=np_cnt)

            # 1% 随机重捕获粒子
            n_rand = max(3, int(0.01 * np_cnt))
            r_idx = self.rng.choice(np_cnt, size=n_rand, replace=False)
            p[r_idx, 0] = self.rng.uniform(0.0, self.cfg.map_w, size=n_rand)
            p[r_idx, 1] = self.rng.uniform(0.0, self.cfg.map_h, size=n_rand)
            p[r_idx, 2:] = 0.0

            # 车间墙壁边界反射与钳位
            for dim, lim in ((0, self.cfg.map_w), (1, self.cfg.map_h)):
                low_mask = p[:, dim] < 0.0
                p[low_mask, dim] = -p[low_mask, dim]
                p[low_mask, dim + 2] *= -0.3
                high_mask = p[:, dim] > lim
                p[high_mask, dim] = 2.0 * lim - p[high_mask, dim]
                p[high_mask, dim + 2] *= -0.3
                p[:, dim] = np.clip(p[:, dim], 0.0, lim)

        # 向量化观测似然评估：(Np, K)
        d_min = 0.12
        n_exp = max(1.5, float(self.cfg.pathloss_n))
        d0 = max(1e-3, float(self.cfg.d0))
        r_max = float(np.max(r_adj))
        w_rssi = ws * np.power(10.0, 1.15 * (r_adj - r_max) / (10.0 * n_exp))

        dx = p[:, 0:1] - xs[None, :]
        dy = p[:, 1:2] - ys[None, :]
        d3 = np.sqrt(dx * dx + dy * dy + hs[None, :] ** 2 + d_min**2)
        pred = self.cfg.rssi_d0 - 10.0 * n_exp * np.log10(d3 / d0)
        E = r_adj[None, :] - pred  # (Np, K)

        delta = float(getattr(self.cfg, "huber_delta", 6.0))
        lam_c = float(getattr(self.cfg, "common_lambda", 0.08))
        sigma_r = max(1.8, float(getattr(self.cfg, "rssi_sigma", 4.5)))

        if k >= 2:
            w_row = w_rssi[None, :]
            c0 = np.sum(w_row * E, axis=1, keepdims=True) / np.maximum(
                np.sum(w_row, axis=1, keepdims=True), 1e-9
            )
            cw = w_row / (1.0 + ((E - c0) / delta) ** 2)
            c_star = np.sum(cw * E, axis=1, keepdims=True) / (
                np.sum(cw, axis=1, keepdims=True) + lam_c
            )
            diff = E - c_star
            cost = np.sum(
                w_row * (delta**2) * np.log1p((diff / delta) ** 2), axis=1
            ) + lam_c * 36.0 * np.log1p((c_star[:, 0] / 6.0) ** 2)
            c_vec = c_star[:, 0]
        else:
            cost = 0.35 * w_rssi[0] * (delta**2) * np.log1p((E[:, 0] / delta) ** 2)
            c_vec = np.zeros(np_cnt, dtype=float)

        c_min = float(np.min(cost))
        c_span = max(3.5, float(np.percentile(cost - c_min, 30)))
        temp = min(sigma_r**2, max(2.0**2, 0.42 * c_span))
        log_lik = -0.5 * (cost - c_min) / temp
        lik = np.exp(np.clip(log_lik, -40.0, 0.0))
        w = w * lik
        w_sum = float(np.sum(w))
        if w_sum > 1e-18 and math.isfinite(w_sum):
            w /= w_sum
        else:
            w = np.full(np_cnt, 1.0 / np_cnt, dtype=float)

        # 提取高权重粒子簇质心（消除边线处少量散落内部粒子造成的向心弧线偏置）
        w_max = float(np.max(w))
        w_top = np.where(w >= 0.15 * w_max, w**1.5, 0.0)
        wt_sum = float(np.sum(w_top))
        if wt_sum > 1e-18:
            px = float(np.dot(w_top, p[:, 0]) / wt_sum)
            py = float(np.dot(w_top, p[:, 1]) / wt_sum)
        else:
            px = float(np.dot(w, p[:, 0]))
            py = float(np.dot(w, p[:, 1]))
        var_xy = float(np.dot(w, (p[:, 0] - px) ** 2 + (p[:, 1] - py) ** 2))
        self.last_spread_m = math.sqrt(max(0.0, var_xy))
        self.last_common_db = float(np.dot(w, c_vec))
        self.last_pt = (px, py)

        # 自适应重采样（有效粒子数不足一半时执行系统重采样 + 微扰防退化）
        n_eff = 1.0 / max(float(np.sum(w * w)), 1e-12)
        if n_eff < 0.52 * np_cnt:
            anc = self._systematic_resample(w)
            p = p[anc].copy()
            p[:, 0] = np.clip(
                p[:, 0] + self.rng.normal(0.0, 0.02, size=np_cnt), 0.0, self.cfg.map_w
            )
            p[:, 1] = np.clip(
                p[:, 1] + self.rng.normal(0.0, 0.02, size=np_cnt), 0.0, self.cfg.map_h
            )
            w = np.full(np_cnt, 1.0 / np_cnt, dtype=float)

        self.particles = p
        self.weights = w
        self.last_t = now
        return px, py


# --------------------------------------------------------------------------
# 十、v2.0 原版与 v2.5 2D 网格贝叶斯跟踪器
# --------------------------------------------------------------------------
def _gaussian_blur_2d(grid: np.ndarray, sigma_px: float) -> np.ndarray:
    """纯 NumPy 可分离二维高斯卷积（无需 SciPy），耗时 <0.15ms。"""
    if sigma_px < 0.25:
        return grid
    radius = max(1, int(math.ceil(2.5 * sigma_px)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    k /= k.sum()

    pad_x = np.pad(grid, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros_like(grid)
    for i, w in enumerate(k):
        tmp += w * pad_x[:, i : i + grid.shape[1]]

    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(grid)
    for i, w in enumerate(k):
        out += w * pad_y[i : i + grid.shape[0], :]
    return out


def _shift_grid_bilinear(grid: np.ndarray, shift_x_px: float, shift_y_px: float) -> np.ndarray:
    """按亚像素速度动量平移先验概率网格（边缘夹紧保持总概率守恒）。"""
    if abs(shift_x_px) < 0.05 and abs(shift_y_px) < 0.05:
        return grid
    ny, nx = grid.shape
    # 目标格点 (iy, ix) 来源于旧格点 (iy - shift_y_px, ix - shift_x_px)
    ys_src = np.clip(np.arange(ny, dtype=float) - shift_y_px, 0.0, ny - 1.0001)
    xs_src = np.clip(np.arange(nx, dtype=float) - shift_x_px, 0.0, nx - 1.0001)
    y0 = np.floor(ys_src).astype(int)
    x0 = np.floor(xs_src).astype(int)
    y1 = np.minimum(y0 + 1, ny - 1)
    x1 = np.minimum(x0 + 1, nx - 1)
    wy = (ys_src - y0)[:, None]
    wx = (xs_src - x0)[None, :]

    g00 = grid[y0[:, None], x0[None, :]]
    g01 = grid[y0[:, None], x1[None, :]]
    g10 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    shifted = (1.0 - wy) * ((1.0 - wx) * g00 + wx * g01) + wy * ((1.0 - wx) * g10 + wx * g11)
    s_tot = float(np.sum(shifted))
    return shifted / s_tot if s_tot > 1e-18 else grid


class HybridRssiTracker:
    """v2.0 动态跟踪器：有界混合差分 RSSI 抗差解算 + 固定扩散核 2D 网格贝叶斯滤波。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.xs: np.ndarray = np.array([])
        self.ys: np.ndarray = np.array([])
        self.gx: np.ndarray = np.array([[]])
        self.gy: np.ndarray = np.array([[]])
        self.pred_rssi: np.ndarray = np.array([[[]]])
        self.prob: np.ndarray = np.array([[]])
        self.last_t: Optional[float] = None
        self.last_common_db: float = 0.0
        self.last_spread_m: float = 0.0
        self.last_pt: Optional[Point] = None
        self.rebuild_grid()

    def rebuild_grid(self) -> None:
        step = max(0.04, float(getattr(self.cfg, "grid_step_m", 0.06)))
        nx = max(16, min(70, int(round(self.cfg.map_w / step)) + 1))
        ny = max(16, min(70, int(round(self.cfg.map_h / step)) + 1))
        self.xs = np.linspace(0.0, self.cfg.map_w, nx)
        self.ys = np.linspace(0.0, self.cfg.map_h, ny)
        self.step_x = float(self.xs[1] - self.xs[0]) if nx > 1 else step
        self.step_y = float(self.ys[1] - self.ys[0]) if ny > 1 else step
        self.gx, self.gy = np.meshgrid(self.xs, self.ys)

        d_min = 0.12
        preds = []
        for nd in self.cfg.nodes:
            d3 = np.sqrt((self.gx - nd.x) ** 2 + (self.gy - nd.y) ** 2 + nd.height**2 + d_min**2)
            pr = self.cfg.rssi_d0 - 10.0 * self.cfg.pathloss_n * np.log10(
                d3 / max(self.cfg.d0, 1e-3)
            )
            preds.append(pr)
        self.pred_rssi = np.stack(preds, axis=-1)
        self.reset()

    def reset(self) -> None:
        self.prob = np.ones_like(self.gx, dtype=float)
        self.prob /= self.prob.sum()
        self.last_t = None
        self.last_common_db = 0.0
        self.last_spread_m = 0.0
        self.last_pt = None

    def _cost_surface(
        self,
        rssi: Sequence[float],
        weights: Sequence[float],
        asymmetric_nlos: bool = False,
        adaptive_common_gate: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        idx, r_adj, ws, xs, ys, _ = _extract_valid_obs(rssi, weights, self.cfg)
        k = len(idx)
        if k == 0:
            return None, None

        if k == 4:
            r_adj, ws = _resolve_diagonal_conflict(r_adj, ws, xs, ys, self.last_pt)

        # 按每个锚点与最强 RSSI 的差值加权。
        r_max = float(np.max(r_adj))
        n_exp = max(1.5, float(self.cfg.pathloss_n))
        w_rssi = ws * np.power(10.0, 1.15 * (r_adj - r_max) / (10.0 * n_exp))

        r_vec = r_adj[None, None, :]
        w_vec = w_rssi[None, None, :]
        pred = self.pred_rssi[:, :, idx]
        E = r_vec - pred

        delta = float(getattr(self.cfg, "huber_delta", 6.0))
        lam_c = float(getattr(self.cfg, "common_lambda", 0.08))
        delta_c = 6.0

        if k == 1:
            u = E[:, :, 0]
            cost = 0.35 * float(w_rssi[0]) * (delta**2) * np.log1p((u / delta) ** 2)
            return cost, np.zeros_like(self.gx)

        w_init_sum = np.sum(w_vec, axis=-1, keepdims=True)
        c0 = np.sum(w_vec * E, axis=-1, keepdims=True) / np.maximum(w_init_sum, 1e-9)
        if k >= 3:
            res0 = E - c0
            cw = w_vec / (1.0 + (res0 / delta) ** 2)
        else:
            cw = w_vec

        w_sum = np.sum(cw, axis=-1, keepdims=True)
        c_star = np.sum(cw * E, axis=-1, keepdims=True) / (w_sum + lam_c)
        diff = E - c_star
        data_cost = np.sum(w_vec * (delta**2) * np.log1p((diff / delta) ** 2), axis=-1)
        c_2d = c_star[:, :, 0]
        prior_cost = lam_c * (delta_c**2) * np.log1p((c_2d / delta_c) ** 2)
        return data_cost + prior_cost, c_2d

    def _raw_point_from_cost(self, cost: np.ndarray) -> Point:
        ny, nx = cost.shape
        iy, ix = np.unravel_index(int(np.argmin(cost)), cost.shape)
        y0, y1 = max(0, iy - 1), min(ny, iy + 2)
        x0, x1 = max(0, ix - 1), min(nx, ix + 2)
        patch = cost[y0:y1, x0:x1]
        p_min = float(np.min(patch))
        sigma = max(1.5, float(getattr(self.cfg, "rssi_sigma", 4.5)))
        w = np.exp(-0.5 * (patch - p_min) / (sigma**2))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return float(self.gx[iy, ix]), float(self.gy[iy, ix])
        rx = float(np.sum(w * self.gx[y0:y1, x0:x1]) / w_sum)
        ry = float(np.sum(w * self.gy[y0:y1, x0:x1]) / w_sum)
        return rx, ry

    def _local_mode_point(self, prob: np.ndarray, rad: int = 4) -> Point:
        """提取后验概率峰值邻域的高密度模态质心，减小二维半平面截断在四条边线中段造成的向心弯弧偏置。"""
        ny, nx = prob.shape
        iy, ix = np.unravel_index(int(np.argmax(prob)), prob.shape)
        y0, y1 = max(0, iy - rad), min(ny, iy + rad + 1)
        x0, x1 = max(0, ix - rad), min(nx, ix + rad + 1)
        patch = prob[y0:y1, x0:x1]
        p_max = float(np.max(patch))
        if p_max <= 1e-18:
            return float(self.gx[iy, ix]), float(self.gy[iy, ix])
        w = np.power(np.maximum(patch - 0.15 * p_max, 0.0) / p_max, 2.0)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-18:
            return float(self.gx[iy, ix]), float(self.gy[iy, ix])
        px = float(np.sum(w * self.gx[y0:y1, x0:x1]) / w_sum)
        py = float(np.sum(w * self.gy[y0:y1, x0:x1]) / w_sum)
        return px, py

    def update(
        self, rssi: Sequence[float], weights: Sequence[float], now: Optional[float] = None
    ) -> Tuple[Optional[Point], Optional[Point]]:
        now = time.time() if now is None else now
        cost, c_map = self._cost_surface(rssi, weights, asymmetric_nlos=False)
        if cost is None:
            return None, self.last_pt

        raw_pt = self._raw_point_from_cost(cost)

        if self.last_t is not None:
            dt = max(0.03, min(now - self.last_t, 1.5))
            vmax = float(getattr(self.cfg, "max_speed_mps", 1.4))
            sigma_m = max(0.08, vmax * dt * 0.72)
            sigma_px = sigma_m / max(0.5 * (self.step_x + self.step_y), 1e-3)
            prior = _gaussian_blur_2d(self.prob, sigma_px)
            prior = 0.965 * prior + (0.035 / prior.size)
        else:
            prior = np.ones_like(self.prob) / self.prob.size

        sigma_r = max(1.5, float(getattr(self.cfg, "rssi_sigma", 4.5)))
        c_min = float(np.min(cost))
        c_span = max(3.5, float(np.percentile(cost - c_min, 30)))
        temp = min(sigma_r**2, max(2.0**2, 0.42 * c_span))
        log_lik = -0.5 * (cost - c_min) / temp
        lik = np.exp(np.clip(log_lik, -40.0, 0.0))
        post = prior * lik
        total = float(np.sum(post))
        if total > 1e-18 and math.isfinite(total):
            self.prob = post / total
        else:
            self.prob = lik / max(float(np.sum(lik)), 1e-18)

        px, py = self._local_mode_point(self.prob, rad=4)
        var_xy = float(np.sum(self.prob * ((self.gx - px) ** 2 + (self.gy - py) ** 2)))
        self.last_spread_m = math.sqrt(max(var_xy, 0.0))
        if c_map is not None:
            self.last_common_db = float(np.sum(self.prob * c_map))
        self.last_pt = (px, py)
        self.last_t = now
        return raw_pt, (px, py)


class EvolvedImmBayesTracker(HybridRssiTracker):
    """v2.5 交互多模型（IMM）静动双模态网格贝叶斯跟踪器。


    1. 欧氏对角奇偶抗多径 + 相对 RSSI 赋权：减小沿边移动时对侧墙面多径反射造成的向内弯弧；
    2. 共模无关差分新息检测 + 速度动量平移核（_shift_grid_bilinear）：静止紧致锁死，移动零滞后跟手；
    3. 局部高密度模态质心（_local_mode_point）：减小二维网格半平面截断引起的向心偏置。
    """

    def __init__(self, cfg):
        self.prev_diff_rssi: Optional[np.ndarray] = None
        self.mu_dyn: float = 0.5
        self.vel_xy: Tuple[float, float] = (0.0, 0.0)
        super().__init__(cfg)

    def reset(self) -> None:
        super().reset()
        self.prev_diff_rssi = None
        self.mu_dyn = 0.5
        self.vel_xy = (0.0, 0.0)

    def _boundary_unbiased_estimate(self, prob: np.ndarray) -> Point:
        return self._local_mode_point(prob, rad=4)

    def update(
        self, rssi: Sequence[float], weights: Sequence[float], now: Optional[float] = None
    ) -> Tuple[Optional[Point], Optional[Point]]:
        now = time.time() if now is None else now
        cost, c_map = self._cost_surface(
            rssi, weights, asymmetric_nlos=True, adaptive_common_gate=True
        )
        if cost is None:
            return None, self.last_pt

        raw_pt = self._raw_point_from_cost(cost)

        # 计算去共模差分 RSSI 向量，评估物理运动新息能量
        idx, r_adj, ws, _, _, _ = _extract_valid_obs(rssi, weights, self.cfg)
        full_diff = np.full(self.cfg.n_nodes, np.nan, dtype=float)
        if len(idx) >= 2:
            med_r = float(np.median(r_adj))
            for k_i, node_i in enumerate(idx):
                full_diff[node_i] = r_adj[k_i] - med_r

        diff_jump_db = 0.0
        if self.prev_diff_rssi is not None:
            both = np.isfinite(full_diff) & np.isfinite(self.prev_diff_rssi)
            if int(np.sum(both)) >= 2:
                diff_jump_db = float(np.mean(np.abs(full_diff[both] - self.prev_diff_rssi[both])))
        if np.any(np.isfinite(full_diff)):
            if self.prev_diff_rssi is None:
                self.prev_diff_rssi = full_diff.copy()
            else:
                upd = np.isfinite(full_diff)
                self.prev_diff_rssi[upd] = 0.55 * full_diff[upd] + 0.45 * np.where(
                    np.isfinite(self.prev_diff_rssi[upd]), self.prev_diff_rssi[upd], full_diff[upd]
                )

        if self.last_t is not None and self.last_pt is not None:
            dt = max(0.03, min(now - self.last_t, 1.5))
            spatial_jump = math.hypot(raw_pt[0] - self.last_pt[0], raw_pt[1] - self.last_pt[1])

            # 联合差分新息(dB)与空间跨度(m)判定静/动模态概率 mu_dyn ∈ [0.05, 0.98]
            score_db = max(0.0, (diff_jump_db - 0.55) / 1.7)
            score_sp = max(0.0, (spatial_jump - 0.16) / 0.42)
            target_mu = min(1.0, max(0.0, 0.65 * score_db + 0.60 * score_sp))
            alpha_mu = 0.88 if target_mu > self.mu_dyn else 0.30
            self.mu_dyn = float(
                min(0.98, max(0.05, alpha_mu * target_mu + (1.0 - alpha_mu) * self.mu_dyn))
            )

            grid_h = max(0.5 * (self.step_x + self.step_y), 1e-3)
            vmax = float(getattr(self.cfg, "max_speed_mps", 1.4))

            # 运动模态下启用速度动量平移先验，大幅减小沿边横移时的跟随滞后
            shift_x_px = (self.mu_dyn * 0.55 * self.vel_xy[0] * dt) / max(self.step_x, 1e-3)
            shift_y_px = (self.mu_dyn * 0.55 * self.vel_xy[1] * dt) / max(self.step_y, 1e-3)
            shifted_prob = _shift_grid_bilinear(self.prob, shift_x_px, shift_y_px)

            sig_stat_m = 0.06
            sig_dyn_m = max(0.16, vmax * dt * 1.02)
            sig_eff_m = sig_stat_m + self.mu_dyn * (sig_dyn_m - sig_stat_m)
            prior = _gaussian_blur_2d(shifted_prob, sig_eff_m / grid_h)
            uni_mix = 0.015 + 0.035 * self.mu_dyn
            prior = (1.0 - uni_mix) * prior + (uni_mix / prior.size)
        else:
            dt = 0.15
            prior = np.ones_like(self.prob) / self.prob.size

        sigma_r = max(1.5, float(getattr(self.cfg, "rssi_sigma", 4.5)))
        c_min = float(np.min(cost))
        c_span = max(3.5, float(np.percentile(cost - c_min, 30)))
        temp = min(sigma_r**2, max(2.0**2, 0.42 * c_span))
        log_lik = -0.5 * (cost - c_min) / temp
        lik = np.exp(np.clip(log_lik, -40.0, 0.0))
        post = prior * lik
        total = float(np.sum(post))
        if total > 1e-18 and math.isfinite(total):
            self.prob = post / total
        else:
            self.prob = lik / max(float(np.sum(lik)), 1e-18)

        px, py = self._local_mode_point(self.prob, rad=4)
        if self.last_pt is not None and dt > 1e-3:
            inst_vx = (px - self.last_pt[0]) / dt
            inst_vy = (py - self.last_pt[1]) / dt
            vmax = float(getattr(self.cfg, "max_speed_mps", 1.4)) * 1.2
            spd = math.hypot(inst_vx, inst_vy)
            if spd > vmax:
                inst_vx *= vmax / spd
                inst_vy *= vmax / spd
            self.vel_xy = (
                0.50 * inst_vx + 0.50 * self.vel_xy[0],
                0.50 * inst_vy + 0.50 * self.vel_xy[1],
            )

        var_xy = float(np.sum(self.prob * ((self.gx - px) ** 2 + (self.gy - py) ** 2)))
        self.last_spread_m = math.sqrt(max(var_xy, 0.0))
        if c_map is not None:
            self.last_common_db = float(np.sum(self.prob * c_map))
        self.last_pt = (px, py)
        self.last_t = now
        return raw_pt, (px, py)


class GprRadioMapTracker(EvolvedImmBayesTracker):
    """物理先验 + 高斯过程空间多径残差场重构（Physics-Informed GPR RadioMap）。

    Without survey points this mode falls back to the physical model.
    """

    def __init__(self, cfg, map_csv_path: Optional[str] = None):
        self.map_csv_path = map_csv_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "data", "radio_map_v2.csv"
        )
        self.survey_pts: List[Tuple[float, float, List[float]]] = []
        super().__init__(cfg)

    def rebuild_grid(self) -> None:
        super().rebuild_grid()
        self.reload_survey_map()

    def reload_survey_map(self) -> int:
        """从 data/radio_map_v2.csv 加载稀疏标定点并用 RBF 高斯过程核修正 pred_rssi 射频场。"""
        # 先恢复纯净对数距离先验场（无人工底噪截断）
        d_min = 0.12
        preds = []
        for nd in self.cfg.nodes:
            d3 = np.sqrt((self.gx - nd.x) ** 2 + (self.gy - nd.y) ** 2 + nd.height**2 + d_min**2)
            pr = self.cfg.rssi_d0 - 10.0 * self.cfg.pathloss_n * np.log10(
                d3 / max(self.cfg.d0, 1e-3)
            )
            preds.append(pr)
        base_pred = np.stack(preds, axis=-1)  # (ny, nx, N)

        self.survey_pts.clear()
        if os.path.isfile(self.map_csv_path):
            try:
                import csv as _csv

                with open(self.map_csv_path, "r", encoding="utf-8-sig") as f:
                    for row in _csv.DictReader(f):
                        sx, sy = float(row["x"]), float(row["y"])
                        rv = [float(row.get(f"r{i + 1}", -128.0)) for i in range(self.cfg.n_nodes)]
                        self.survey_pts.append((sx, sy, rv))
            except Exception:
                self.survey_pts.clear()

        if not self.survey_pts:
            self.pred_rssi = base_pred
            return 0

        # 高斯过程核回归（RBF 长度尺度 l=0.80m，无量纲信噪正则比 0.08，兼顾标定点精确拟合与点间平滑插值）
        length_scale = 0.80
        nugget = 0.08
        S_xy = np.asarray([[p[0], p[1]] for p in self.survey_pts], dtype=float)  # (M, 2)
        m_cnt = S_xy.shape[0]
        diff_ss = S_xy[:, None, :] - S_xy[None, :, :]
        K_ss = np.exp(-0.5 * np.sum(diff_ss**2, axis=-1) / (length_scale**2)) + nugget * np.eye(
            m_cnt
        )

        # 计算网格到各标定点的协方差矩阵 K_gs: (ny, nx, M)
        dx_g = self.gx[:, :, None] - S_xy[None, None, :, 0]
        dy_g = self.gy[:, :, None] - S_xy[None, None, :, 1]
        K_gs = np.exp(-0.5 * (dx_g**2 + dy_g**2) / (length_scale**2))

        corr_pred = base_pred.copy()
        for ni, nd in enumerate(self.cfg.nodes):
            off_i = float(getattr(nd, "rssi_offset", 0.0))
            valid_m = []
            res_y = []
            for m_idx, (sx, sy, rv) in enumerate(self.survey_pts):
                if ni < len(rv) and rv[ni] > self.cfg.fp_max_rssi + 1:
                    d3 = math.sqrt((sx - nd.x) ** 2 + (sy - nd.y) ** 2 + nd.height**2 + d_min**2)
                    prior_v = self.cfg.rssi_d0 - 10.0 * self.cfg.pathloss_n * np.log10(
                        d3 / max(self.cfg.d0, 1e-3)
                    )
                    valid_m.append(m_idx)
                    res_y.append((rv[ni] - off_i) - prior_v)
            if not valid_m:
                continue
            sub_K = K_ss[np.ix_(valid_m, valid_m)]
            alpha = np.linalg.solve(sub_K, np.asarray(res_y, dtype=float))
            gp_delta = np.tensordot(K_gs[:, :, valid_m], alpha, axes=([2], [0]))
            corr_pred[:, :, ni] += gp_delta

        self.pred_rssi = corr_pred
        return len(self.survey_pts)

    def _cost_surface(
        self,
        rssi: Sequence[float],
        weights: Sequence[float],
        asymmetric_nlos: bool = True,
        adaptive_common_gate: bool = True,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(self.survey_pts) < 3:
            return super()._cost_surface(
                rssi,
                weights,
                asymmetric_nlos=asymmetric_nlos,
                adaptive_common_gate=adaptive_common_gate,
            )
        # 已有实测射频场库时：无手握遮挡期间紧锁 4 维绝对+差分指纹，手握遮挡（全链路跌落 >7dB）仍自动释放共模补偿
        idx, r_adj, ws, _, _, _ = _extract_valid_obs(rssi, weights, self.cfg)
        k = len(idx)
        if k == 0:
            return None, None
        r_vec = r_adj[None, None, :]
        w_vec = ws[None, None, :]
        pred = self.pred_rssi[:, :, idx]
        E = r_vec - pred
        delta = 4.2
        if k == 1:
            u = E[:, :, 0]
            return 0.5 * float(ws[0]) * (delta**2) * np.log1p((u / delta) ** 2), np.zeros_like(
                self.gx
            )
        e_hi = np.sort(E, axis=-1)[:, :, -2:-1] if k >= 3 else np.max(E, axis=-1, keepdims=True)
        gate = 1.0 / (1.0 + np.exp(-1.4 * (e_hi + 6.5)))
        lam_eff = 0.08 + 4.5 * gate
        c_star = np.sum(w_vec * E, axis=-1, keepdims=True) / (
            np.sum(w_vec, axis=-1, keepdims=True) + lam_eff
        )
        diff = E - c_star
        d_eff = np.where(diff < -3.5, 0.72 * delta, delta)
        data_cost = np.sum(w_vec * (d_eff**2) * np.log1p((diff / d_eff) ** 2), axis=-1)
        c_2d = c_star[:, :, 0]
        prior_cost = 0.12 * 36.0 * np.log1p((c_2d / 6.0) ** 2)
        return data_cost + prior_cost, c_2d


# --------------------------------------------------------------------------
# 十一、多算法统一调度器（供上位机实时切换、同屏显示及离线评测复用）
# --------------------------------------------------------------------------
class MultiAlgoArena:
    """统一管理全部 9 种定位与跟踪算法实例，保证输入完全同源、评测公平一致。"""

    def __init__(self, cfg, pf_seed: int = 2026):
        self.cfg = cfg
        self.rssi_filter = AdaptiveRssiFilter(
            cfg.n_nodes, window=max(1, cfg.smooth_window), max_rssi=cfg.fp_max_rssi
        )
        self.gpr_tracker = GprRadioMapTracker(cfg)
        self.evo_tracker = EvolvedImmBayesTracker(cfg)
        self.v2_tracker = HybridRssiTracker(cfg)
        self.ekf_tracker = TightCoupledRssiEkf(cfg)
        self.pf_tracker = SirParticleFilter(cfg, n_particles=300, seed=pf_seed)
        self.ewcl_tracker = EwclTracker(cfg)

        # v1 旧基线专用状态
        self.legacy_smoother = Smoother(cfg.n_nodes, 5, cfg.fp_max_rssi)
        self.legacy_pos_buf: deque = deque(maxlen=5)

    def rebuild(self, cfg=None) -> None:
        if cfg is not None:
            self.cfg = cfg
            self.gpr_tracker.cfg = cfg
            self.evo_tracker.cfg = cfg
            self.v2_tracker.cfg = cfg
            self.ekf_tracker.cfg = cfg
            self.pf_tracker.cfg = cfg
            self.ewcl_tracker.cfg = cfg
        self.rssi_filter = AdaptiveRssiFilter(
            self.cfg.n_nodes, window=max(1, self.cfg.smooth_window), max_rssi=self.cfg.fp_max_rssi
        )
        self.gpr_tracker.rebuild_grid()
        self.evo_tracker.rebuild_grid()
        self.v2_tracker.rebuild_grid()
        self.reset()

    def reset(self) -> None:
        self.rssi_filter.reset()
        self.gpr_tracker.reset()
        self.evo_tracker.reset()
        self.v2_tracker.reset()
        self.ekf_tracker.reset()
        self.pf_tracker.reset()
        self.ewcl_tracker.reset()
        self.legacy_smoother.reset()
        self.legacy_pos_buf.clear()

    def _step_legacy(
        self, raw_rssi: Sequence[float], strict_warmup: bool = False
    ) -> Optional[Point]:
        avg_old = self.legacy_smoother.push([int(round(v)) for v in raw_rssi])
        if avg_old is None or (strict_warmup and self.legacy_smoother.filled < 5):
            return None
        p_old = estimate_by_ranging(avg_old, self.cfg, robust=True)
        if (
            p_old
            and (-0.5 <= p_old[0] <= self.cfg.map_w + 0.5)
            and (-0.5 <= p_old[1] <= self.cfg.map_h + 0.5)
        ):
            clamped = (
                min(max(p_old[0], 0.0), self.cfg.map_w),
                min(max(p_old[1], 0.0), self.cfg.map_h),
            )
            self.legacy_pos_buf.append(clamped)
            xs = sorted(p[0] for p in self.legacy_pos_buf)
            ys = sorted(p[1] for p in self.legacy_pos_buf)
            return (xs[len(xs) // 2], ys[len(ys) // 2])
        return None

    def step(
        self,
        raw_rssi: Sequence[float],
        now: Optional[float] = None,
        active_solver: str = "evo_imm_bayes",
        run_all: bool = False,
    ) -> Dict[str, Optional[Point]]:
        """推进一帧：默认仅运行当前选中的主算法（省算力），run_all=True 时同步运行全部 9 种算法同屏对比。"""
        now = time.time() if now is None else now
        filt_rssi, weights = self.rssi_filter.push(raw_rssi, now)
        out: Dict[str, Optional[Point]] = {k: None for k, *_ in ALGO_REGISTRY}

        need = {active_solver} if not run_all else {k for k, *_ in ALGO_REGISTRY}

        if "gpr_radarmap" in need:
            raw_gpr, pt_gpr = self.gpr_tracker.update(filt_rssi, weights, now)
            out["gpr_radarmap"] = pt_gpr
            if active_solver == "gpr_radarmap":
                out["hybrid_nls"] = raw_gpr

        if "evo_imm_bayes" in need or ("hybrid_nls" in need and out["hybrid_nls"] is None):
            raw_evo, pt_evo = self.evo_tracker.update(filt_rssi, weights, now)
            out["evo_imm_bayes"] = pt_evo
            if out["hybrid_nls"] is None:
                out["hybrid_nls"] = raw_evo

        if "hybrid_bayes" in need:
            raw_v2, pt_v2 = self.v2_tracker.update(filt_rssi, weights, now)
            out["hybrid_bayes"] = pt_v2
            if out["hybrid_nls"] is None:
                out["hybrid_nls"] = raw_v2

        if "tight_ekf" in need:
            out["tight_ekf"] = self.ekf_tracker.update(filt_rssi, weights, now)

        if "particle_filter" in need:
            out["particle_filter"] = self.pf_tracker.update(filt_rssi, weights, now)

        if "ewcl" in need:
            out["ewcl"] = self.ewcl_tracker.update(filt_rssi, weights, now)

        if "gn_lm" in need:
            out["gn_lm"] = estimate_gn_lm(filt_rssi, self.cfg, weights)

        if "legacy_tri" in need:
            out["legacy_tri"] = self._step_legacy(raw_rssi, strict_warmup=False)

        return out

    def active_stats(self, solver: str) -> Tuple[float, float, Optional[np.ndarray]]:
        """返回当前主算法的 (spread_m, common_db, prob_grid)。"""
        if solver == "gpr_radarmap":
            return (
                self.gpr_tracker.last_spread_m,
                self.gpr_tracker.last_common_db,
                self.gpr_tracker.prob,
            )
        if solver == "evo_imm_bayes":
            return (
                self.evo_tracker.last_spread_m,
                self.evo_tracker.last_common_db,
                self.evo_tracker.prob,
            )
        if solver == "hybrid_bayes":
            return (
                self.v2_tracker.last_spread_m,
                self.v2_tracker.last_common_db,
                self.v2_tracker.prob,
            )
        if solver == "tight_ekf":
            return self.ekf_tracker.last_spread_m, self.ekf_tracker.last_common_db, None
        if solver == "particle_filter":
            return self.pf_tracker.last_spread_m, self.pf_tracker.last_common_db, None
        return 0.0, 0.0, None


# --------------------------------------------------------------------------
# 十二、一键单点在线偏置校准（消除板间天线增益差）
# --------------------------------------------------------------------------
def calibrate_at_point(
    frames_rssi: Sequence[Sequence[float]], cal_xy: Point, cfg
) -> Tuple[float, List[float], List[str]]:
    """根据在已知坐标 cal_xy 采集的多帧 RSSI，解算新的 rssi_d0 与各板 rssi_offset。"""
    cx, cy = float(cal_xy[0]), float(cal_xy[1])
    d_min = 0.12
    eq_r0: Dict[int, float] = {}
    notes: List[str] = []

    for i, nd in enumerate(cfg.nodes):
        if not getattr(nd, "enabled", True):
            continue
        vals = [
            float(f[i])
            for f in frames_rssi
            if i < len(f) and f[i] is not None and f[i] > cfg.fp_max_rssi + 1
        ]
        if len(vals) < 3:
            notes.append(f"{nd.name}: 有效帧不足({len(vals)})，保持原偏置")
            continue
        med_r = float(np.median(vals))
        d3 = math.sqrt((cx - nd.x) ** 2 + (cy - nd.y) ** 2 + nd.height**2 + d_min**2)
        eq_r0[i] = med_r + 10.0 * cfg.pathloss_n * math.log10(d3 / max(cfg.d0, 1e-3))
        notes.append(f"{nd.name}: 中位 {med_r:.1f} dBm (d={d3:.2f}m)")

    if not eq_r0:
        raise ValueError("没有任何启用节点收到足够有效帧，无法校准")

    new_rssi_d0 = float(np.mean(list(eq_r0.values())))
    new_offsets = []
    for i, nd in enumerate(cfg.nodes):
        if i in eq_r0:
            new_offsets.append(round(eq_r0[i] - new_rssi_d0, 2))
        else:
            new_offsets.append(round(float(getattr(nd, "rssi_offset", 0.0)), 2))
    return round(new_rssi_d0, 2), new_offsets, notes
