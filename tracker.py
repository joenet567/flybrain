"""Object tracking through the fly's visual projection neurons.

Lobula columnar (LC) cells are the fly's object detectors: each one looks at a
small patch of the visual field and reports a feature there.  Three types are
used here, all present in the cached subgraph:

  * **LC11** -- small-object motion detector.  The classic "there is a little
    thing moving over there" cell.  Drives the tracking estimate.
  * **LC18** -- small-object responses over a broader field; widens coverage.
  * **LPLC2** -- looming detector.  In the fly it drives escape.  Here it drives
    a withdraw reflex, which is a genuinely useful thing for an arm to have:
    something rushing at the end effector should make it back off, not keep
    reaching.

Receptive-field positions come from each cell's synapse centroid in the lobula
(see connectome._receptive_fields) -- the lobula is retinotopic, so centroid
position stands in for where the cell looks.  The map is fitted per cell type
and spread by rank, because the raw centroid cloud is lopsided enough to bias
the decode badly; calibrate() then removes the residual gain and offset.

The tracker's output is a goal *direction*, which is what the central complex
wants: it feeds the FC2 goal bump in cx.py exactly as visual input anchors the
fly's own goal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from connectome import Connectome, load

TRACK_TYPES = ("LC11", "LC18")
LOOM_TYPE = "LPLC2"


@dataclass
class Detection:
    """One object in the camera frame.

    az, el: normalised image coordinates in [-1, 1], right and up positive.
    size:   apparent radius, normalised to image half-width.
    """
    az: float
    el: float
    size: float = 0.05


@dataclass
class VisualTracker:
    conn: Connectome
    sigma: float = 0.35          # receptive-field width, normalised units
    fov_deg: float = 60.0        # horizontal half-field of the camera
    tau: float = 0.12            # s, tracking smoothing
    dt: float = 0.02
    loom_threshold: float = 0.55  # normalised LPLC2 activity that triggers withdraw

    def __post_init__(self) -> None:
        c = self.conn
        self.i_track = self._with_rf(c, TRACK_TYPES)
        self.i_loom = self._with_rf(c, (LOOM_TYPE,))
        self.rf_track = np.array([c.rf[int(c.ids[i])] for i in self.i_track])
        self.rf_loom = np.array([c.rf[int(c.ids[i])] for i in self.i_loom])
        self.r_track = np.zeros(len(self.i_track))
        self.r_loom = np.zeros(len(self.i_loom))
        self._prev_size: float | None = None
        self._loom = 0.0
        # Decode correction, set by calibrate(): true ~ gain * decoded + offset
        self._gain = np.ones(2)
        self._bias = np.zeros(2)

    # ------------------------------------------------------------------
    def calibrate(self, n: int = 9, hold: int = 60) -> dict:
        """Linearise the population decode against known object positions.

        A population vector over finitely many receptive fields of finite width
        reads low near the edges and drifts wherever the cells are unevenly
        spread -- both are properties of the real cell positions, not mistakes.
        One linear fit per axis removes the resulting gain and bias.
        """
        grid = np.linspace(-0.85, 0.85, n)
        for axis in (0, 1):
            true, dec = [], []
            for g in grid:
                saved = (self.r_track.copy(), self.r_loom.copy())
                self.r_track[:] = 0.0
                det = Detection(az=g if axis == 0 else 0.0,
                                el=g if axis == 1 else 0.0)
                for _ in range(hold):
                    self.step(det)
                est = self.estimate(raw=True)
                self.r_track, self.r_loom = saved
                if est is None:
                    continue
                true.append(g)
                dec.append(est[axis])
            if len(true) >= 2:
                A = np.c_[dec, np.ones(len(dec))]
                g_, b_ = np.linalg.lstsq(A, np.array(true), rcond=None)[0]
                self._gain[axis], self._bias[axis] = float(g_), float(b_)
        self.r_track[:] = 0.0
        self._prev_size = None
        return {"gain": self._gain.tolist(), "bias": self._bias.tolist()}

    @staticmethod
    def _with_rf(c: Connectome, types) -> np.ndarray:
        idx = c.idx(*types)
        return np.array([i for i in idx if int(c.ids[i]) in c.rf], dtype=int)

    # ------------------------------------------------------------------
    def step(self, det: Detection | None) -> None:
        """Drive the LC populations with one camera frame (None = nothing seen)."""
        a = self.dt / self.tau
        if det is None:
            self.r_track *= (1 - a)
            self.r_loom *= (1 - a)
            self._loom *= (1 - a)
            self._prev_size = None
            return

        p = np.array([det.az, det.el])
        drive = np.exp(-((self.rf_track - p) ** 2).sum(1) / (2 * self.sigma**2))
        self.r_track += a * (drive - self.r_track)

        # LPLC2: responds to expansion, not position.  Rate of change of
        # apparent size is the looming cue.
        expand = 0.0
        if self._prev_size is not None and self._prev_size > 1e-6:
            expand = max(0.0, (det.size - self._prev_size) / (self._prev_size * self.dt))
        self._prev_size = det.size
        loom_drive = np.tanh(expand / 1.8) * np.exp(
            -((self.rf_loom - p) ** 2).sum(1) / (2 * (self.sigma * 1.6) ** 2)
        )
        self.r_loom += a * (loom_drive - self.r_loom)
        self._loom += a * (float(np.tanh(expand / 1.8)) - self._loom)

    # ------------------------------------------------------------------
    def estimate(self, raw: bool = False) -> tuple[float, float, float] | None:
        """Population-vector decode -> (az, el, confidence) in image coords.

        Returns None when the population is too quiet to trust.  `raw` skips the
        calibrate() correction (used by calibrate itself).
        """
        tot = self.r_track.sum()
        if tot < 1e-3:
            return None
        p = (self.r_track @ self.rf_track) / tot
        if not raw:
            p = p * self._gain + self._bias
        # Confidence: how concentrated the population is.  A single object gives
        # a tight cluster; noise spreads activity everywhere.
        spread = np.sqrt(((self.rf_track - p) ** 2).sum(1) @ self.r_track / tot)
        conf = float(np.clip(1.0 - spread / 1.2, 0.0, 1.0))
        return float(p[0]), float(p[1]), conf

    def looming(self) -> float:
        """Normalised looming signal in [0,1]; above loom_threshold -> withdraw."""
        return float(np.clip(self._loom, 0.0, 1.0))

    def goal_azimuth(self, current_yaw_rad: float) -> float | None:
        """Image azimuth -> world goal azimuth for the FC2 bump.

        The camera rides on the arm, so what it sees is relative to where J0 is
        already pointing -- the same egocentric-to-allocentric step the fly makes
        when it anchors its compass to a visual landmark.
        """
        est = self.estimate()
        if est is None:
            return None
        az, _el, _c = est
        return current_yaw_rad + np.radians(az * self.fov_deg)


def build(conn: Connectome | None = None, calibrate: bool = True, **kw) -> VisualTracker:
    t = VisualTracker(conn if conn is not None else load(), **kw)
    if calibrate:
        t.fit = t.calibrate()
    return t


if __name__ == "__main__":
    t = build()
    print(f"tracker: {len(t.i_track)} LC11/LC18 cells, {len(t.i_loom)} LPLC2 cells")
    print(f"  RF coverage az [{t.rf_track[:,0].min():+.2f},{t.rf_track[:,0].max():+.2f}] "
          f"el [{t.rf_track[:,1].min():+.2f},{t.rf_track[:,1].max():+.2f}]")
    print("\n  true_az  decoded_az   conf")
    for true_az in (-0.8, -0.4, 0.0, 0.4, 0.8):
        t2 = build(t.conn)
        for _ in range(60):
            t2.step(Detection(az=true_az, el=0.1, size=0.05))
        e = t2.estimate()
        print(f"  {true_az:+7.2f}  {e[0]:+9.3f}  {e[2]:6.3f}")

    print("\nlooming (object doubling in size over ~0.5 s):")
    t3 = build(t.conn)
    s = 0.05
    for k in range(40):
        s *= 1.035
        t3.step(Detection(az=0.0, el=0.0, size=s))
        if k % 10 == 9:
            print(f"  step {k+1:2d}  size {s:.3f}  looming {t3.looming():.3f}"
                  f"{'   WITHDRAW' if t3.looming() > t3.loom_threshold else ''}")
