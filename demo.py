"""End-to-end exercise of the controller: reach, track, withdraw.

    python demo.py              # simulation only
    python demo.py 192.168.1.50 # also stream J0/J1 to the bench ESP32

Everything here runs the same code path the hardware would; with no host
argument nothing is transmitted.
"""

from __future__ import annotations

import sys

import numpy as np

import arm
from connectome import DEFAULT_DATASET, load
from controller import FlyBrainController
from tracker import Detection

N_TARGETS = 40
MAX_SECONDS = 12.0


def random_targets(n: int, seed: int = 4) -> np.ndarray:
    """Reachable world points inside J0's +-120 deg cone."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        az = np.radians(rng.uniform(-115, 115))
        d = rng.uniform(180, 480)
        el = rng.uniform(-0.5, 1.1)
        r, z = d * np.cos(el * 0.8), arm.Z0 + d * np.sin(el * 0.8)
        if r < 80 or z < 60 or not arm.reachable(r, z):
            continue
        out.append([r * np.cos(az), r * np.sin(az), z])
    return np.array(out)


def reach_test(conn, ds=DEFAULT_DATASET) -> None:
    print("=" * 72)
    print(f"REACH -- {N_TARGETS} random targets, closed loop, {MAX_SECONDS:.0f}s cap")
    print("=" * 72)
    errs, times, misses = [], [], 0
    c = FlyBrainController(conn=conn, dataset=ds)
    for tgt in random_targets(N_TARGETS):
        c.joints = np.array([0.0, 30.0, 45.0, 0.0, 0.0])
        c.cx.reset(0.0, 0.0)
        if c.reach is not None:
            c.reach.reset()
        c.goto(tgt)
        t_arrive = None
        for k in range(int(MAX_SECONDS / c.dt)):
            c.step()
            if t_arrive is None and c.arrived():
                t_arrive = k * c.dt
                break
        e = float(np.linalg.norm(c.tool_point() - tgt))
        errs.append(e)
        if t_arrive is None:
            misses += 1
        else:
            times.append(t_arrive)
    errs = np.array(errs)
    print(f"  final error   median {np.median(errs):6.2f} mm   mean {errs.mean():6.2f}"
          f"   p90 {np.percentile(errs, 90):6.2f}   max {errs.max():6.2f}")
    print(f"  settling time median {np.median(times):6.2f} s    "
          f"(reached {len(times)}/{N_TARGETS} inside the cap)")
    print(f"  within 8 mm: {100*np.mean(errs < 8):.0f}%    "
          f"within 20 mm: {100*np.mean(errs < 20):.0f}%")


def track_lag(conn, lead_s: float, period=8.0, amp=45.0, steps=600, ds=DEFAULT_DATASET):
    """Mean/p90 tracking lag in degrees for a given goal-lead setting."""
    c = FlyBrainController(conn=conn, dataset=ds, goal_lead_s=lead_s)
    c.joints = np.array([0.0, 30.0, 45.0, 0.0, 0.0])
    fov = c.tracker.fov_deg
    lags, lost = [], 0
    for k in range(steps):
        t = k * c.dt
        obj = amp * np.sin(2 * np.pi * t / period)
        ia = (obj - c.joints[0]) / fov
        seen = abs(ia) <= 1.0
        c.track(Detection(az=float(np.clip(ia, -1, 1)), el=0.0, size=0.05) if seen else None)
        c.step()
        lost += not seen
        if t > 2.0:
            lags.append(abs(obj - c.joints[0]))
    return np.mean(lags), np.percentile(lags, 90), lost


def track_test(conn, ds=DEFAULT_DATASET) -> None:
    print()
    print("=" * 72)
    print("TRACK -- object sweeping across the visual field")
    print("=" * 72)
    c = FlyBrainController(conn=conn, dataset=ds)
    c.joints = np.array([0.0, 30.0, 45.0, 0.0, 0.0])
    print("   t    object(world)    J0       lag    seen")
    lags, lost = [], 0
    fov = c.tracker.fov_deg
    for k in range(600):
        t = k * c.dt
        # The object has a real world azimuth; the camera rides on J0, so what
        # it sees depends on where the arm is already pointing.  That feedback
        # is the whole point -- turning toward the object re-centres it.
        obj_world = 45.0 * np.sin(2 * np.pi * t / 8.0)
        image_az = (obj_world - c.joints[0]) / fov
        seen = abs(image_az) <= 1.0
        c.track(Detection(az=float(np.clip(image_az, -1, 1)), el=0.0, size=0.05)
                if seen else None)
        c.step()
        if not seen:
            lost += 1
        if t > 2.0:
            lags.append(abs(obj_world - c.joints[0]))
        if k % 120 == 119:
            print(f"  {t:5.2f}    {obj_world:+8.2f}   {c.joints[0]:+7.2f}  "
                  f"{obj_world - c.joints[0]:+7.2f}   {'yes' if seen else 'NO'}")
    print(f"  steady-state tracking lag: mean {np.mean(lags):.2f} deg, "
          f"p90 {np.percentile(lags, 90):.2f} deg, max {np.max(lags):.2f} deg")
    print(f"  frames with the object outside the {fov:.0f} deg half-field: {lost}/600")

    # What the goal-velocity lead buys, measured rather than asserted.
    print("\n  effect of the target-velocity lead on the goal bump:")
    for label, kw in (("+-45 deg / 8 s", {}), ("+-60 deg / 5 s", dict(period=5.0, amp=60.0))):
        off = track_lag(conn, 0.0, ds=ds, **kw)
        on = track_lag(conn, c.goal_lead_s, ds=ds, **kw)
        print(f"    {label:16s} lead off: mean {off[0]:5.2f} deg  p90 {off[1]:5.2f}   "
              f"| lead {c.goal_lead_s}s: mean {on[0]:5.2f}  p90 {on[1]:5.2f}"
              f"   ({100*(1-on[0]/off[0]):.0f}% better)")


def loom_test(conn, ds=DEFAULT_DATASET) -> None:
    print()
    print("=" * 72)
    print("WITHDRAW -- LPLC2 looming reflex")
    print("=" * 72)
    c = FlyBrainController(conn=conn, dataset=ds)
    c.joints = np.array([0.0, 30.0, 45.0, 0.0, 0.0])
    size, fired = 0.04, None
    r0 = arm.planar_fk(c.joints[1:4])[0]
    for k in range(160):
        if k > 40:
            size *= 1.04                      # something rushing at the tool
        c.track(Detection(az=0.0, el=0.0, size=size))
        c.step()
        if c.tel.withdrawing and fired is None:
            fired = k * c.dt
            print(f"  looming detected at t={fired:.2f}s (apparent size {size:.3f})")
    r1 = arm.planar_fk(c.joints[1:4])[0]
    print(f"  reach radius {r0:.1f} -> {r1:.1f} mm "
          f"({'retracted' if r1 < r0 - 1 else 'NO RETRACTION'})")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ds = DEFAULT_DATASET
    for a in sys.argv[1:]:
        if a.startswith("--dataset="):
            ds = a.split("=", 1)[1]
    print(f"dataset: {ds}")
    print()
    conn = load(dataset=ds)
    reach_test(conn, ds)
    track_test(conn, ds)
    loom_test(conn, ds)

    if args:
        from esp32_link import ESP32Link, run
        host = args[0]
        print()
        print("=" * 72)
        print(f"HARDWARE -- streaming J0/J1 to {host}")
        print("=" * 72)
        c = FlyBrainController(conn=conn, dataset=ds)
        c.goto([320.0, 160.0, 300.0])
        link = ESP32Link(host)
        run(c, link, seconds=15.0)


if __name__ == "__main__":
    main()
