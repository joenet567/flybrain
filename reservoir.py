"""The reach chain: J1/J2/J3, driven by a connectome-constrained reservoir.

Honesty first: **the fly has no arm.** Nothing in the connectome knows about
link lengths or inverse kinematics, so unlike the steering circuit in cx.py
this part is not the fly's own computation repurposed -- it is the fly's
*wiring* used as a substrate.

The method is standard reservoir computing, with the reservoir's recurrent
matrix taken from the connectome instead of drawn at random: a fixed recurrent
population supplies a rich nonlinear expansion of the input, and only a linear
readout is trained (ridge regression) against a conventional damped-least-
squares IK teacher.  What is biological is the recurrent structure; what is
learned is the readout.

The substrate is the fan-shaped body columnar network -- PFN, hDelta and vDelta
cells.  That choice is not arbitrary: the FB is where the fly does vector
arithmetic (PFN cells carry travelling direction in body coordinates, hDelta
cells sum them into a home vector for path integration), and a reach is vector
arithmetic too.

Accuracy against the teacher is reported by `train.py`; the controller keeps
the teacher available as a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import arm
from connectome import DEFAULT_DATASET, Connectome, load

def weights_path(dataset: str = DEFAULT_DATASET) -> Path:
    """Readout weights live beside the dataset they were fitted on -- the
    reservoir is a different set of cells in each, so they are not portable."""
    return Path(__file__).parent / "data" / dataset / "reach_readout.npz"

# Types forming the reservoir: the FB columnar network.
FB_TYPES_PREFIX = ("PFN", "hDelta", "vDelta")

# Workspace normalisation, mm -- keeps inputs O(1).
R_SCALE = 500.0
Z_SCALE = 700.0


def features(pitch_deg: np.ndarray, target_rz) -> np.ndarray:
    """Input vector: where the arm is, where it should be, and the gap."""
    r, z, ta = arm.planar_fk(pitch_deg)
    a = np.radians(np.cumsum(pitch_deg))
    return np.concatenate([
        np.sin(a), np.cos(a),                                    # 6: pose
        [r / R_SCALE, z / Z_SCALE],                              # 2: current
        [target_rz[0] / R_SCALE, target_rz[1] / Z_SCALE],        # 2: target
        [(target_rz[0] - r) / R_SCALE, (target_rz[1] - z) / Z_SCALE],   # 2: error
        [np.sin(np.radians(ta)), np.cos(np.radians(ta))],        # 2: tool angle
    ])


N_FEAT = 14


@dataclass
class ReachReservoir:
    conn: Connectome
    g_rec: float = 0.9         # recurrent gain (row-normalised weights)
    g_in: float = 1.4          # input gain
    tau: float = 0.05
    dt: float = 0.02
    seed: int = 7
    W_out: np.ndarray | None = None      # (3, N+N_FEAT+1), set by fit()

    sel: np.ndarray = field(init=False)
    W: np.ndarray = field(init=False)
    W_in: np.ndarray = field(init=False)
    v: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        c = self.conn
        self.sel = c.idx_prefix(*FB_TYPES_PREFIX)
        self.W = c.W[np.ix_(self.sel, self.sel)].astype(np.float64)
        rng = np.random.default_rng(self.seed)
        # Fixed sparse input projection -- the only random part of the network.
        self.W_in = rng.normal(0, 1, (len(self.sel), N_FEAT))
        self.W_in *= rng.random((len(self.sel), N_FEAT)) < 0.25
        self.v = np.zeros(len(self.sel))

    @property
    def n(self) -> int:
        return len(self.sel)

    @property
    def r(self) -> np.ndarray:
        return np.tanh(self.v)

    def reset(self) -> None:
        self.v[:] = 0.0

    def step(self, u: np.ndarray) -> np.ndarray:
        dv = (-self.v + self.g_rec * (self.W @ self.r) + self.g_in * (self.W_in @ u))
        self.v += dv * (self.dt / self.tau)
        np.clip(self.v, -6.0, 6.0, out=self.v)
        return self.r

    # ------------------------------------------------------------------
    def state(self, u: np.ndarray) -> np.ndarray:
        """Readout input: reservoir state, the raw features, and a bias term.

        Passing the features through alongside the reservoir is standard -- it
        lets the readout use the error directly and keeps the reservoir
        responsible for the nonlinear part.
        """
        return np.concatenate([self.r, u, [1.0]])

    def predict(self, pitch_deg: np.ndarray, target_rz) -> np.ndarray:
        """One step of joint deltas (degrees) toward the target."""
        if self.W_out is None:
            raise RuntimeError("readout not fitted -- run train.py")
        u = features(pitch_deg, target_rz)
        self.step(u)
        return self.W_out @ self.state(u)

    # ------------------------------------------------------------------
    def save(self, path: Path | None = None, dataset: str = DEFAULT_DATASET) -> None:
        path = path or weights_path(dataset)
        if self.W_out is None:
            raise RuntimeError("nothing to save")
        np.savez_compressed(path, W_out=self.W_out, sel=self.sel,
                            g_rec=self.g_rec, g_in=self.g_in,
                            tau=self.tau, dt=self.dt, seed=self.seed)

    @classmethod
    def load_fitted(cls, conn: Connectome | None = None, path: Path | None = None,
                    dataset: str = DEFAULT_DATASET) -> "ReachReservoir":
        p = path or weights_path(dataset)
        if not p.exists():
            raise FileNotFoundError(
                f"No trained reach readout at {p} -- run "
                f"`python train.py {dataset}` (needs the connectome data first)")
        d = np.load(p)
        m = cls(conn if conn is not None else load(dataset=dataset),
                g_rec=float(d["g_rec"]), g_in=float(d["g_in"]),
                tau=float(d["tau"]), dt=float(d["dt"]), seed=int(d["seed"]))
        m.W_out = d["W_out"]
        return m


def sample_targets(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random reachable (r, z) points in the aimed plane."""
    out = []
    reach = arm.L1 + arm.L2 + arm.L3
    while len(out) < n:
        d = reach * np.sqrt(rng.random()) * 0.95
        a = rng.uniform(-np.pi / 2, np.pi / 2)
        r, z = d * np.sin(a), arm.Z0 + d * np.cos(a)
        if r < 40 or z < 30 or not arm.reachable(r, z):
            continue
        # Only keep targets the teacher can actually hit, so the readout is not
        # trained on unreachable requests it has no way to satisfy.
        _, err = arm.planar_ik((r, z))
        if err < 1.0:
            out.append((r, z))
    return np.array(out)


def rollouts(n_targets: int, steps: int, seed: int = 0):
    """Teacher trajectories: (features, reservoir-driving sequence, target dth)."""
    rng = np.random.default_rng(seed)
    targets = sample_targets(n_targets, rng)
    episodes = []
    for tgt in targets:
        th = np.array([
            rng.uniform(*arm.PITCH_LIMITS[0]) * 0.7,
            rng.uniform(*arm.PITCH_LIMITS[1]) * 0.7,
            rng.uniform(*arm.PITCH_LIMITS[2]) * 0.7,
        ])
        us, ys = [], []
        for _ in range(steps):
            u = features(th, tgt)
            dth = arm.planar_ik_step(th, tgt)
            us.append(u)
            ys.append(dth)
            th = th + dth
        episodes.append((np.array(us), np.array(ys), tgt))
    return episodes
