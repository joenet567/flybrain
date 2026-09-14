"""Fit the reach readout, then report how well it actually reaches.

    python train.py

Two numbers matter and both are printed:

  * **step MSE** -- how closely the readout imitates the teacher's next move.
    Easy to make look good and not what we care about.
  * **closed-loop final error, mm** -- run the readout on its own for a fixed
    number of steps from a cold start and measure the distance left to the
    target.  This is the honest one: small step errors compound.

The damped-least-squares teacher is scored the same way for comparison.
"""

from __future__ import annotations

import numpy as np

import arm
from connectome import DEFAULT_DATASET, load
from reservoir import ReachReservoir, rollouts, sample_targets

# 1e-5 rather than 1e-4: the denser male-cns graph over-regularises at 1e-4 and
# its worst-case reach blows out to 81 mm. At 1e-5 both datasets improve.
RIDGE = 1e-5
TRAIN_TARGETS = 700
TEST_TARGETS = 200
STEPS = 90


def collect(res: ReachReservoir, episodes):
    """Run the reservoir along each teacher trajectory, gathering states."""
    X, Y = [], []
    for us, ys, _ in episodes:
        res.reset()
        for u, y in zip(us, ys):
            res.step(u)
            X.append(res.state(u))
            Y.append(y)
    return np.array(X), np.array(Y)


def closed_loop(res: ReachReservoir | None, targets, steps=STEPS, seed=3):
    """Drive the arm with the readout (or the teacher if res is None)."""
    rng = np.random.default_rng(seed)
    errs, limit_hits = [], 0
    for tgt in targets:
        th = np.array([20.0, 40.0, 0.0]) + rng.normal(0, 8, 3)
        th = np.clip(th, arm.PITCH_LIMITS[:, 0], arm.PITCH_LIMITS[:, 1])
        if res is not None:
            res.reset()
        for _ in range(steps):
            if res is None:
                dth = arm.planar_ik_step(th, tgt)
            else:
                dth = res.predict(th, tgt)
                # Same per-step clamp the teacher obeys, so the comparison is
                # like for like and the readout cannot cheat with huge jumps.
                n = np.abs(dth).max()
                if n > 4.0:
                    dth = dth * (4.0 / n)
            new = np.clip(th + dth, arm.PITCH_LIMITS[:, 0], arm.PITCH_LIMITS[:, 1])
            if np.any(np.abs(new - (th + dth)) > 1e-9):
                limit_hits += 1
            th = new
        r, z, _ = arm.planar_fk(th)
        errs.append(np.hypot(tgt[0] - r, tgt[1] - z))
    return np.array(errs), limit_hits


def main(dataset: str = DEFAULT_DATASET) -> None:
    conn = load(dataset=dataset)
    res = ReachReservoir(conn)
    print(f"dataset: {dataset}")
    print(f"reservoir: {res.n} FB columnar neurons "
          f"({', '.join(sorted(set(conn.types[res.sel]))[:6])}, ...)")

    print(f"generating {TRAIN_TARGETS} teacher trajectories ...")
    train_eps = rollouts(TRAIN_TARGETS, STEPS, seed=1)
    X, Y = collect(res, train_eps)
    print(f"  design matrix {X.shape}")

    # Ridge regression: (X'X + lam I) W' = X'Y
    A = X.T @ X + RIDGE * len(X) * np.eye(X.shape[1])
    res.W_out = np.linalg.solve(A, X.T @ Y).T
    pred = X @ res.W_out.T
    print(f"  step MSE {np.mean((pred - Y) ** 2):.5f} deg^2  "
          f"(teacher step std {Y.std():.3f} deg)")

    rng = np.random.default_rng(99)
    test = sample_targets(TEST_TARGETS, rng)

    e_res, hits_res = closed_loop(res, test)
    e_tea, hits_tea = closed_loop(None, test)

    def fmt(e, hits, name):
        return (f"  {name:24s} median {np.median(e):7.2f} mm   "
                f"mean {e.mean():7.2f}   p90 {np.percentile(e, 90):7.2f}   "
                f"max {e.max():7.2f}   limit-clamps {hits}")

    print(f"\nclosed loop over {TEST_TARGETS} targets, {STEPS} steps, cold start:")
    print(fmt(e_res, hits_res, "connectome reservoir"))
    print(fmt(e_tea, hits_tea, "DLS teacher"))
    within = lambda e, t: 100.0 * np.mean(e < t)                      # noqa: E731
    print(f"\n  reservoir within 5 mm: {within(e_res, 5):.0f}%   "
          f"within 15 mm: {within(e_res, 15):.0f}%   within 30 mm: {within(e_res, 30):.0f}%")

    res.save(dataset=dataset)
    print(f"\nsaved readout -> {res.W_out.shape} weights")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET)
