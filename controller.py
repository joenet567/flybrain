"""Top level: goal position or tracked object in, joint commands out.

    from controller import FlyBrainController
    c = FlyBrainController()
    c.goto([350, 120, 300])          # world mm
    while not c.arrived():
        cmd = c.step()               # 5 joint angles, degrees

Structure of one control step:

    target (xyz, or the tracker's estimate)
        |
        +-- azimuth --> central complex (EPG heading vs FC2 goal, PFL3 out)
        |                   |
        |                   +-- steer ----> J0 velocity
        |                   +-- alignment -> gate on the reach
        |
        +-- (r, z) in the aimed plane --> FB reservoir --> J1/J2/J3 deltas

Two safety layers sit on top and neither is negotiable:

  * every command is clamped to the joint limits and the firmware's output
    deg/s ceilings from arm.py -- those exist for encoder-wrap safety on J1 and
    must not be raised here;
  * LPLC2 looming -> withdraw, which overrides the reach and retracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import arm
import cx as C
import tracker as T
from connectome import DEFAULT_DATASET, Connectome, load
from reservoir import ReachReservoir, weights_path

# Largest error presented to the steering circuit, degrees.  J0 is a limited
# axis, not a circular one, so its error can exceed 180 deg; wrapping it would
# flip the command and send the joint the long way into a soft limit.  Clamping
# short of 180 keeps the presented error unambiguous.
MAX_PRESENTED_ERR_DEG = 150.0

ARRIVE_MM = 8.0

# Largest lead the target-velocity term may contribute, degrees.  The velocity
# estimate is a smoothed derivative of a noisy population decode, so it is
# capped rather than trusted.
MAX_LEAD_DEG = 35.0


@dataclass
class Telemetry:
    steer: float = 0.0
    alignment: float = 0.0
    looming: float = 0.0
    azimuth_err_deg: float = 0.0
    goal_lead_deg: float = 0.0
    reach_err_mm: float = 0.0
    withdrawing: bool = False
    tracking: bool = False


@dataclass
class FlyBrainController:
    conn: Connectome | None = None
    dataset: str = DEFAULT_DATASET
    dt: float = 0.02
    use_reservoir: bool = True       # False -> DLS teacher for the reach
    reach_gain: float = 1.0
    # Target-velocity lead on the goal bump.  See _goal_lead(); 0 disables it.
    goal_lead_s: float = 0.6
    omega_tau: float = 0.15          # s, smoothing on the velocity estimate
    joints: np.ndarray = field(default_factory=lambda: np.array([0.0, 30.0, 45.0, 0.0, 0.0]))

    def __post_init__(self) -> None:
        self.conn = self.conn if self.conn is not None else load(dataset=self.dataset)
        self.cx = C.build(conn=self.conn, dt=self.dt)
        self.tracker = T.build(self.conn, dt=self.dt)
        self.reach: ReachReservoir | None = None
        if self.use_reservoir:
            try:
                self.reach = ReachReservoir.load_fitted(self.conn, dataset=self.dataset)
            except FileNotFoundError:
                # No trained readout yet -- fall back rather than refusing to
                # run, and say so.
                print(f"[flybrain] no readout at {weights_path(self.dataset)}; using the DLS teacher "
                      f"for the reach (run train.py to fit the readout)")
        self.target_xyz: np.ndarray | None = None
        self.tel = Telemetry()
        self._det: T.Detection | None = None
        self._prev_goal_az: float | None = None
        self._omega_est = 0.0            # rad/s, smoothed target angular rate

    # ------------------------------------------------------------------
    def _goal_lead(self, goal_az: float) -> float:
        """Lead the goal by where the target is heading.  Returns degrees.

        A proportional loop against a moving target settles at a standing error
        of omega/K -- that is the whole of the tracking lag.  Placing the goal
        bump where the target *will be* cancels it.

        **This is not the PEN pathway.**  PEN_a/PEN_b are the fly's
        angular-velocity input, and rotating the heading bump with them is the
        biologically right way to do this -- but it was tried and measured, and
        this model cannot support it: released from its anchor the EPG bump
        collapses and drifts 80-175 deg at every recurrent gain tested, so there
        is no self-sustaining attractor for PEN to rotate.  That is a limit of
        the rate model, not of the data -- it is unchanged on the whole-CNS
        male-cns dataset, and row normalisation bounds the recurrent spectral
        radius at ~0.98 so the loop gain never reaches the unity persistence
        needs.  See README, "Why the ring attractor does not hold".  So the lead
        is applied to the goal instead, which is an engineered predictor, not
        fly computation.  The comparison it feeds is still the connectome's.
        """
        if self.goal_lead_s <= 0.0:
            return 0.0
        if self._prev_goal_az is None:
            self._prev_goal_az = goal_az
            return 0.0
        # Shortest-arc difference, so a wrap does not read as a huge velocity.
        d = float(np.angle(np.exp(1j * (goal_az - self._prev_goal_az))))
        self._prev_goal_az = goal_az
        a = self.dt / self.omega_tau
        self._omega_est += a * (d / self.dt - self._omega_est)
        lead = np.degrees(self._omega_est * self.goal_lead_s)
        return float(np.clip(lead, -MAX_LEAD_DEG, MAX_LEAD_DEG))

    # -- targets --------------------------------------------------------
    def goto(self, xyz) -> None:
        """Reach for a world-frame point, mm."""
        self.target_xyz = np.asarray(xyz, float)
        self.tel.tracking = False

    def track(self, det: T.Detection | None) -> None:
        """Feed one camera frame; the target follows the tracked object."""
        self._det = det
        self.tel.tracking = True

    # -- one step -------------------------------------------------------
    def step(self, measured: np.ndarray | None = None) -> np.ndarray:
        """Advance the controller. `measured` overrides the internal pose with
        real encoder angles when the hardware is in the loop."""
        if measured is not None:
            self.joints = np.asarray(measured, float).copy()

        self.tracker.step(self._det)
        self.tel.looming = self.tracker.looming()
        withdraw = self.tel.looming > self.tracker.loom_threshold
        self.tel.withdrawing = withdraw

        yaw = np.radians(self.joints[0])

        # --- where are we aiming? --------------------------------------
        if self.tel.tracking:
            goal_az = self.tracker.goal_azimuth(yaw)
            est = self.tracker.estimate()
            # Elevation steers height; range is not observable from one camera,
            # so hold the current reach distance and only track direction.
            r_cur, z_cur, _ = arm.planar_fk(self.joints[1:4])
            if est is not None:
                target_rz = (r_cur, z_cur + est[1] * 120.0)
            else:
                target_rz = (r_cur, z_cur)
            if goal_az is None:
                goal_az = yaw
        elif self.target_xyz is not None:
            az, r, z = arm.target_to_cylindrical(self.target_xyz)
            goal_az, target_rz = az, (r, z)
        else:
            return self.joints.copy()

        # --- J0: the fly's steering circuit ----------------------------
        lead = self._goal_lead(goal_az)
        self.tel.goal_lead_deg = lead
        goal_j0 = np.clip(np.degrees(goal_az) + lead, *arm.LIMITS[0])
        err = np.clip(goal_j0 - self.joints[0],
                      -MAX_PRESENTED_ERR_DEG, MAX_PRESENTED_ERR_DEG)
        self.tel.azimuth_err_deg = float(err)
        # The goal bump is parked at phase 0 and the error is carried by the
        # heading bump, rather than placing both at their true absolute angles.
        # This model is not translation-invariant -- measured directly: park the
        # goal anywhere but phase 0 and the steering curve degrades or saturates
        # (see README, "What is real and what is not").  24 PFL3 cells spread
        # over 7 glomeruli and 9 columns of a half-brain are too sparse and too
        # irregular for a phase-invariant comparison, so the comparison is done
        # in the one frame the readout was calibrated in.  heading = -err gives
        # steer = +sin(err), i.e. a command pointing at the goal.
        self.cx.step(heading=np.radians(-err), goal=0.0)
        self.tel.steer = self.cx.steer()
        self.tel.alignment = self.cx.alignment()

        dj0 = self.tel.steer * arm.DPS_MAX[0] * self.dt

        # --- J1/J2/J3: reach, gated on being aimed ---------------------
        if withdraw:
            # Pull the end effector back toward the base, keep the aim.
            r_cur, z_cur, _ = arm.planar_fk(self.joints[1:4])
            target_rz = (max(60.0, r_cur - 120.0), z_cur)
            gate = 1.0
        else:
            gate = self.tel.alignment

        if self.reach is not None:
            dpitch = self.reach.predict(self.joints[1:4], target_rz)
        else:
            dpitch = arm.planar_ik_step(self.joints[1:4], target_rz)
        dpitch = dpitch * gate * self.reach_gain

        # --- rate limits, then position limits -------------------------
        delta = np.concatenate([[dj0], dpitch, [0.0]])
        cap = arm.DPS_MAX * self.dt
        delta = np.clip(delta, -cap, cap)
        self.joints = arm.clamp(self.joints + delta)

        r, z, _ = arm.planar_fk(self.joints[1:4])
        self.tel.reach_err_mm = float(np.hypot(target_rz[0] - r, target_rz[1] - z))
        return self.joints.copy()

    # -- status ---------------------------------------------------------
    def tool_point(self) -> np.ndarray:
        return arm.tool_point(self.joints)

    def arrived(self, tol_mm: float = ARRIVE_MM) -> bool:
        if self.target_xyz is None:
            return False
        return bool(np.linalg.norm(self.tool_point() - self.target_xyz) < tol_mm)


def wrist_mix(pitch_deg: float, roll_deg: float) -> tuple[float, float]:
    """Wrist axes -> the two differential motor angles.

    The bevel differential has no one-motor-per-axis mapping: both motors drive
    both axes.  Convention is the 2026-08-01 one recorded in CLAUDE.md --
    motorA = pitch - roll, motorB = pitch + roll.  The wrist is 1:1, so these
    are motor degrees directly, with none of the 22:1 resolution the elbows get.
    """
    return pitch_deg - roll_deg, pitch_deg + roll_deg


def wrist_unmix(motor_a: float, motor_b: float) -> tuple[float, float]:
    """Inverse of wrist_mix -> (pitch, roll)."""
    return (motor_a + motor_b) / 2.0, (motor_b - motor_a) / 2.0


if __name__ == "__main__":
    c = FlyBrainController()
    c.goto([320.0, 180.0, 280.0])
    print("target", c.target_xyz, " start tool", c.tool_point().round(1))
    for k in range(600):
        c.step()
        if k % 100 == 99:
            print(f"  t={k*c.dt:5.2f}s  tool {c.tool_point().round(1)}  "
                  f"J {c.joints.round(1)}  steer {c.tel.steer:+.2f}  "
                  f"align {c.tel.alignment:.2f}")
        if c.arrived():
            print(f"  arrived at t={k*c.dt:.2f}s")
            break
    print("final tool", c.tool_point().round(1),
          " error", round(float(np.linalg.norm(c.tool_point() - c.target_xyz)), 2), "mm")
