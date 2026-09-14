"""Does the fly's actual wiring matter, or would any network do?

    python ablate.py

Both halves of the controller are compared against a **row-preserving shuffle**:
presynaptic identity is permuted within each row, so every neuron keeps its
in-degree, its total input strength and the weight distribution -- only
*who connects to whom* is destroyed.  That isolates the wiring from the
statistics of the wiring, which a cruder shuffle confounds.

The answer differs for the two halves, and it is worth knowing which is which
before trusting either:

  * **Steering (J0)** collapses without the real wiring.  The PFL3 readout
    depends on the anatomical phase relationship between the heading and goal
    bumps; shuffles land at chance and sometimes inverted.  This really is the
    fly's computation.
  * **Reach (J1/J2/J3)** does not care.  A shuffled network reaches about as
    well.  The recurrence is doing essential work -- without any reservoir the
    error is an order of magnitude worse -- but it is working as a generic
    dynamical substrate, not as fly-specific circuitry.
"""

from __future__ import annotations

import numpy as np

import cx as C
from connectome import load
from reservoir import ReachReservoir, rollouts, sample_targets
from train import RIDGE, STEPS, closed_loop, collect

N_SEEDS = 6


def row_shuffle(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute presynaptic identity within each row.

    In-degree, total input and weight distribution preserved; the specific
    wiring destroyed.
    """
    out = np.zeros_like(W)
    n = W.shape[1]
    for i in range(W.shape[0]):
        nz = np.flatnonzero(W[i])
        if not len(nz):
            continue
        out[i, rng.choice(n, size=len(nz), replace=False)] = W[i, nz]
    return out


# ---------------------------------------------------------------------------
def steering_score(model: C.CentralComplex, n: int = 25, hold: int = 40):
    """Quality of the steering command against the ideal.

    `steer()` returns a *command*, not the error: for an internal error
    e = heading - goal the correction points the other way, so the ideal curve
    is -sin(e).  Scoring against +sin(e) would report a perfect controller as
    perfectly wrong.

    Returns (correlation with the ideal, fraction of the circle where the
    command actually points toward the goal).
    """
    errs = np.linspace(-np.pi, np.pi, n, endpoint=False)
    ideal = -np.sin(errs)
    model.calibrate()
    raw = np.empty(n)
    for k, e in enumerate(errs):
        model.reset(0.0, 0.0)
        for _ in range(hold):
            model.step(heading=e, goal=0.0)
        raw[k] = model.steer()
    live = np.abs(errs) > 1e-9
    return (float(np.corrcoef(raw, ideal)[0, 1]),
            float(np.mean(np.sign(raw[live]) == np.sign(ideal[live]))))


def reach_score(res: ReachReservoir, episodes, test, features_only=False) -> np.ndarray:
    X, Y = collect(res, episodes)
    if features_only:
        X = X[:, res.n:]
    A = X.T @ X + RIDGE * len(X) * np.eye(X.shape[1])
    W = np.linalg.solve(A, X.T @ Y).T
    res.W_out = np.hstack([np.zeros((3, res.n)), W]) if features_only else W
    errs, _ = closed_loop(res, test)
    return errs


# ---------------------------------------------------------------------------
def main() -> None:
    conn = load()

    print("=" * 72)
    print("STEERING (J0) -- central complex, PFL3 readout")
    print("=" * 72)
    real = C.CentralComplex(conn, C.CXParams())
    r, ag = steering_score(real)
    print(f"  real connectome        corr_ideal {r:+.3f}   sign agreement {ag:.2f}")

    W0 = real.W.copy()
    rs, ags = [], []
    for seed in range(N_SEEDS):
        m = C.CentralComplex(conn, C.CXParams())
        m.W = row_shuffle(W0, np.random.default_rng(seed))
        a, b = steering_score(m)
        rs.append(a)
        ags.append(b)
        print(f"    shuffle seed {seed}      corr_ideal {a:+.3f}   sign agreement {b:.2f}")
    print(f"  shuffled mean          corr_ideal {np.mean(rs):+.3f} +- {np.std(rs):.3f}"
          f"   sign agreement {np.mean(ags):.2f} +- {np.std(ags):.2f}")
    print("  -> the real wiring is doing the work.")

    print()
    print("=" * 72)
    print("REACH (J1/J2/J3) -- fan-shaped body reservoir, trained readout")
    print("=" * 72)
    eps = rollouts(400, STEPS, seed=1)
    test = sample_targets(120, np.random.default_rng(99))

    def line(e, label):
        print(f"  {label:26s} median {np.median(e):7.2f} mm   mean {e.mean():7.2f}"
              f"   p90 {np.percentile(e, 90):7.2f}")

    base = ReachReservoir(conn)
    W0r = base.W.copy()
    line(reach_score(base, eps, test), "real connectome")

    nores = ReachReservoir(conn)
    line(reach_score(nores, eps, test, features_only=True), "no reservoir at all")

    meds = []
    for seed in range(3):
        m = ReachReservoir(conn)
        m.W = row_shuffle(W0r, np.random.default_rng(seed))
        e = reach_score(m, eps, test)
        meds.append(np.median(e))
        line(e, f"shuffled wiring (s{seed})")

    tea, _ = closed_loop(None, test)
    line(tea, "DLS teacher (reference)")
    print(f"\n  shuffled median {np.mean(meds):.2f} mm vs real "
          f"{np.median(reach_score(base, eps, test)):.2f} mm")
    print("  -> the recurrence matters; the specific fly wiring does not.")


if __name__ == "__main__":
    main()
