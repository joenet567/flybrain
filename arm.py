"""Kinematics for the 5-DOF cycloidal arm.

Geometry and conventions are taken from `simulator/arm-simulator.html` so the
two agree:

    base at origin, Z up; joint i rotates about its LOCAL axis, then its link
    extends along the local +Z.  Zero pose = arm straight up.

    J0 base yaw     Z   90 mm    +-120 deg   4:1 spur       (len is a PLACEHOLDER)
    J1 shoulder     Y  262.5 mm  +-102 deg   22:1 cycloidal
    J2 elbow        Y  210 mm    +-120 deg   22:1 cycloidal
    J3 wrist pitch  Y    0 mm    +- 85 deg   1:1 differential
    J4 wrist roll   Z   62 mm    +-180 deg   1:1 differential

J0->J1 has never been measured on the real arm; 90 mm is the simulator's
placeholder and every absolute height inherits that error.

Because J0's axis is vertical and every pitch joint shares a horizontal axis,
the arm decomposes cleanly: J0 sets the azimuth of a vertical plane, and
J1/J2/J3 solve a planar 3R reach inside it.  That split is what lets the fly's
steering circuit drive J0 for real (see cx.py) while the reach is handled
separately (reservoir.py).
"""

from __future__ import annotations



import numpy as np

AX = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}

# axis, link length mm, min deg, max deg, name
JOINTS = [
    ("Z", 90.0, -120.0, 120.0, "J0 base yaw"),
    ("Y", 262.5, -102.0, 102.0, "J1 shoulder"),
    ("Y", 210.0, -120.0, 120.0, "J2 elbow"),
    ("Y", 0.0, -85.0, 85.0, "J3 wrist pitch"),
    ("Z", 62.0, -180.0, 180.0, "J4 wrist roll"),
]

LIMITS = np.array([[j[2], j[3]] for j in JOINTS])          # degrees
LENGTHS = np.array([j[1] for j in JOINTS])
NAMES = [j[4] for j in JOINTS]

# Firmware speed ceilings (esp32_web_control): output deg/s.  These exist for
# encoder-wrap safety on J1 -- see the Cycloidal-arm firmware README.  Never raise them here.
DPS_MAX = np.array([90.0, 25.0, 25.0, 25.0, 25.0])

# Joints the bench firmware can actually drive today.
WIRED = (0, 1)


def _rot(axis: str, t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    if axis == "Z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def fk(theta_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics.

    Returns (points, axes, R):
      points (6,3) base .. end effector, mm
      axes   (5,3) world-frame rotation axis of each joint (for the Jacobian)
      R      (3,3) end-effector orientation; tool direction is R @ [0,0,1]
    """
    th = np.radians(theta_deg)
    pts = [np.zeros(3)]
    axes = []
    M = np.eye(3)
    p = np.zeros(3)
    for i, (axis, ln, *_rest) in enumerate(JOINTS):
        axes.append(M @ AX[axis])
        M = M @ _rot(axis, th[i])
        p = p + M @ np.array([0.0, 0.0, ln])
        pts.append(p.copy())
    return np.array(pts), np.array(axes), M


def tool_point(theta_deg: np.ndarray) -> np.ndarray:
    return fk(theta_deg)[0][-1]


def jacobian(theta_deg: np.ndarray) -> np.ndarray:
    """Position Jacobian (3,5), mm per radian."""
    pts, axes, _ = fk(theta_deg)
    ee = pts[-1]
    return np.column_stack([np.cross(axes[i], ee - pts[i]) for i in range(len(JOINTS))])


def clamp(theta_deg: np.ndarray) -> np.ndarray:
    return np.clip(theta_deg, LIMITS[:, 0], LIMITS[:, 1])


# ---------------------------------------------------------------------------
# Planar reach: J1/J2/J3 inside the vertical plane that J0 aims.
# ---------------------------------------------------------------------------
L1, L2, L3 = LENGTHS[1], LENGTHS[2], LENGTHS[3] + LENGTHS[4]   # 262.5, 210, 62
Z0 = LENGTHS[0]                                                # shoulder height


def planar_fk(pitch_deg: np.ndarray) -> tuple[float, float, float]:
    """(r, z, tool_angle) from the three pitch joints, in the aimed plane.

    r is horizontal distance from the base axis, z is height above the base.
    tool_angle is measured from straight-up, positive tipping outward.
    """
    a = np.radians(np.cumsum(pitch_deg))            # a1, a1+a2, a1+a2+a3
    r = L1 * np.sin(a[0]) + L2 * np.sin(a[1]) + L3 * np.sin(a[2])
    z = Z0 + L1 * np.cos(a[0]) + L2 * np.cos(a[1]) + L3 * np.cos(a[2])
    return float(r), float(z), float(np.degrees(a[2]))


def planar_jacobian(pitch_deg: np.ndarray) -> np.ndarray:
    """d(r,z)/d(theta) for the three pitch joints, (2,3), mm per radian."""
    a = np.radians(np.cumsum(pitch_deg))
    c, s = np.cos(a), np.sin(a)
    dr = np.array([L1 * c[0] + L2 * c[1] + L3 * c[2], L2 * c[1] + L3 * c[2], L3 * c[2]])
    dz = -np.array([L1 * s[0] + L2 * s[1] + L3 * s[2], L2 * s[1] + L3 * s[2], L3 * s[2]])
    return np.vstack([dr, dz])


PITCH_LIMITS = LIMITS[1:4]


def planar_ik_step(pitch_deg: np.ndarray, target_rz, lam: float = 12.0,
                   max_step_deg: float = 4.0) -> np.ndarray:
    """One damped-least-squares step toward (r, z).  Returns a delta in degrees.

    This is the *teacher* for the reach readout, and the fallback the controller
    drops to if the learned readout is not fitted.  Damped rather than pseudo-
    inverse so it degrades gracefully at singularities (arm straight out) and
    against joint limits instead of demanding a huge step.
    """
    r, z, _ = planar_fk(pitch_deg)
    e = np.array([target_rz[0] - r, target_rz[1] - z])
    J = planar_jacobian(pitch_deg)
    # (J^T J + lam^2 I) dth = J^T e
    dth = np.linalg.solve(J.T @ J + lam**2 * np.eye(3), J.T @ e)
    dth = np.degrees(dth)
    n = np.abs(dth).max()
    if n > max_step_deg:
        dth *= max_step_deg / n
    return np.clip(pitch_deg + dth, PITCH_LIMITS[:, 0], PITCH_LIMITS[:, 1]) - pitch_deg


def planar_ik(target_rz, start=None, iters: int = 300, tol: float = 0.5):
    """Solve the planar reach.  Returns (pitch_deg, residual_mm)."""
    th = np.array([30.0, 45.0, 0.0]) if start is None else np.array(start, float)
    for _ in range(iters):
        th = th + planar_ik_step(th, target_rz)
        r, z, _ = planar_fk(th)
        err = np.hypot(target_rz[0] - r, target_rz[1] - z)
        if err < tol:
            break
    return th, float(err)


def reachable(r: float, z: float) -> bool:
    """Cheap workspace test in the aimed plane."""
    d = np.hypot(r, z - Z0)
    return abs(L1 - L2 - L3) - 1e-9 <= d <= (L1 + L2 + L3)


def target_to_cylindrical(xyz) -> tuple[float, float, float]:
    """World (x,y,z) mm -> (azimuth_rad, r_mm, z_mm)."""
    x, y, z = xyz
    return float(np.arctan2(y, x)), float(np.hypot(x, y)), float(z)


if __name__ == "__main__":
    th = np.zeros(5)
    print("zero pose tool point:", tool_point(th).round(1), "(expect [0,0,624.5])")
    th = np.array([30.0, 45.0, 45.0, -20.0, 0.0])
    pts, _, R = fk(th)
    print("pose", th, "-> tool", pts[-1].round(1), " tool dir", (R @ [0, 0, 1]).round(3))
    r, z, ta = planar_fk(th[1:4])
    az, rr, zz = target_to_cylindrical(pts[-1])
    print(f"planar check: r={r:.1f} vs {rr:.1f}   z={z:.1f} vs {zz:.1f}   tool_angle={ta:.1f}")
    sol, err = planar_ik((350.0, 300.0))
    print(f"IK to (350,300): {sol.round(2)}  residual {err:.3f} mm  -> {planar_fk(sol)[:2]}")
