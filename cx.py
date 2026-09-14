"""The fly's central complex as a goal-direction controller.

This is the part of the system that is *actually* the fly's circuit doing the
fly's job.  The central complex holds two angular variables as bumps of
activity -- current heading (EPG, a ring attractor stabilised by Delta7's
anti-phase inhibition) and desired heading (FC2) -- and the PFL3 cells read the
difference out as a left/right steering command.

The comparison is not coded here.  PFL3 receives EPG and FC2 through the real
connectome edges, and the left and right PFL3 populations sample those two
bumps with opposite +-80.6 deg anatomical offsets, so a phase-weighted readout
of the PFL3 population tracks sin(heading - goal) -- it emerges from the wiring.
`ablate.py` sweeps it and shows that shuffling the wiring destroys it.

One thing this model does *not* reproduce is a self-sustaining bump: released
from its anchor the EPG bump collapses and drifts.  That is a limit of the rate
model rather than of the data, and it is why the PEN angular-velocity pathway is
inert here -- see step()'s `omega` argument and README.

Pointing a turntable at a target is the same problem as pointing a fly at one,
so J0 is driven by this circuit directly.  The reach chain is a different
matter -- see reservoir.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from connectome import Connectome, load


def von_mises(phases: np.ndarray, centre: float, kappa: float = 2.0) -> np.ndarray:
    """Unit-peak bump over an array of anatomical phases (NaN -> 0)."""
    out = np.exp(kappa * (np.cos(phases - centre) - 1.0))
    return np.nan_to_num(out, nan=0.0)


@dataclass
class CXParams:
    """Gains fitted by grid search for a clean steering curve.

    The connectome fixes the *structure*; these few scalars set operating point.
    At these values the PFL3 population readout tracks sin(heading - goal) with
    R^2 = 0.9995 and the anchored EPG bump sits at amplitude ~0.44.
    """

    dt: float = 0.02             # s, integration step (50 Hz)
    tau: float = 0.08            # s, membrane time constant
    g_rec: float = 0.2           # recurrent gain on connectome weights
    g_anchor: float = 2.0        # heading input -> EPG
    g_goal: float = 1.0          # goal input -> FC2
    # Angular-velocity drive into PEN.  Present and wired, but measured to have
    # essentially no effect -- see step()'s `omega` argument.
    g_omega: float = 0.9
    kappa: float = 1.5           # bump width
    bias: float = 0.03           # tonic drive
    settle: int = 12             # steps run on reset to let the bump form


@dataclass
class CentralComplex:
    """Rate model over the non-visual connectome subgraph.

    tau dv/dt = -v + g_rec (W r) + I_ext + bias,   r = tanh(relu(v))

    Rates are non-negative and bounded, which is what keeps the network from
    running away given that the connectome supplies structure but not absolute
    synaptic strengths.
    """

    conn: Connectome
    p: CXParams = field(default_factory=CXParams)

    def __post_init__(self) -> None:
        c = self.conn
        self.sel = np.concatenate([c.group_idx("cx_core"), c.group_idx("cx_extra")])
        self.sel.sort()
        self.W = c.W[np.ix_(self.sel, self.sel)].astype(np.float64)
        self.phases = c.phases[self.sel]
        types = c.types[self.sel]
        sides = c.sides[self.sel]

        def where(*t):
            return np.flatnonzero(np.isin(types, t))

        self.i_epg = where("EPG")
        self.i_fc2 = where("FC2A", "FC2B", "FC2C")
        self.i_pen_l = np.intersect1d(where("PEN_a(PEN1)", "PEN_b(PEN2)"),
                                      np.flatnonzero(sides == "L"))
        self.i_pen_r = np.intersect1d(where("PEN_a(PEN1)", "PEN_b(PEN2)"),
                                      np.flatnonzero(sides == "R"))
        self.i_pfl3 = where("PFL3")
        self.i_pfl3_l = np.intersect1d(self.i_pfl3, np.flatnonzero(sides == "L"))
        self.i_pfl3_r = np.intersect1d(self.i_pfl3, np.flatnonzero(sides == "R"))
        self.i_pfl2 = where("PFL2")
        # Phase-weighting vector for the PFL3 population readout.
        self._pfl3_sin = np.nan_to_num(np.sin(self.phases[self.i_pfl3]), nan=0.0)

        self.v = np.zeros(len(self.sel))
        # Readout calibration, set by calibrate(): raw ~ amp*sin(err) + off
        self._amp, self._off = 1.0, 0.0
        self._drive_lo, self._drive_hi = 0.0, 1.0
        self.reset()

    # ------------------------------------------------------------------
    def calibrate(self, n: int = 25, hold: int = 40) -> dict:
        """Fit the downstream gain on the PFL3 steering readout.

        Two things have to be measured rather than assumed:

        * **Amplitude.** The readout is a small differential riding on a large
          common-mode drive, and the fly's own descending steering neurons
          (DNa02) are what amplify it.
        * **Offset.** That common mode is a DC pedestal; subtract it or the
          command never crosses zero.  It is measured at zero error directly
          rather than taken from the fitted DC term, so "aligned" reads as
          "no command" exactly.

        Also reports `sign_agreement`: the fraction of the circle over which the
        command actually points toward the goal.  Below 1.0 there is a band of
        headings where the loop would drive the wrong way -- controller.py
        clamps the presented error to keep out of it.
        """
        errs = np.linspace(-np.pi, np.pi, n, endpoint=False)
        basis = np.c_[np.sin(errs), np.cos(errs), np.ones_like(errs)]

        def sweep():
            raw = np.empty(n)
            drv = np.empty(n)
            bump = np.empty(n)
            for k, e in enumerate(errs):
                self.reset(0.0, 0.0)
                for _ in range(hold):
                    self.step(heading=e, goal=0.0)
                raw[k] = self._steer_raw()
                drv[k] = self.r[self.i_pfl2].mean() if len(self.i_pfl2) else 0.0
                bump[k] = self.bump_amplitude()
            coef, *_ = np.linalg.lstsq(basis, raw, rcond=None)
            ss = ((raw - raw.mean()) ** 2).sum()
            r2 = 1.0 - ((raw - basis @ coef) ** 2).sum() / max(ss, 1e-15)
            return raw, drv, bump, coef, r2

        raw, drv, bump, coef, r2 = sweep()
        a, b, _c = coef

        # Zero the command at zero error directly, rather than trusting the
        # fitted DC term -- what a controller needs is that "aligned" reads as
        # "no command", exactly.
        self.reset(0.0, 0.0)
        for _ in range(hold):
            self.step(heading=0.0, goal=0.0)
        self._off = self._steer_raw()
        self._amp = float(np.abs(raw - self._off).max()) or 1.0
        self._drive_lo, self._drive_hi = float(drv.min()), float(drv.max())

        # Sign check on the raw readout, which should track sin(heading - goal).
        # Where it does not, steer() points the wrong way and the loop runs away
        # instead of converging.
        cmd = (raw - self._off) / self._amp
        agree = float(np.mean(np.sign(cmd) == np.sign(np.sin(errs))))

        self.reset(0.0, 0.0)
        return {"r2": float(r2), "raw_amplitude": self._amp, "offset": self._off,
                "residual_phase_deg": float(np.degrees(np.arctan2(b, a))),
                "sign_agreement": agree, "bump": float(bump.mean())}

    def _steer_raw(self) -> float:
        """Phase-weighted projection of the PFL3 population.

        A downstream pool integrating PFL3 axons weights each by where its
        column sits, which is the standard central-complex population-vector
        readout.  Measured against a plain left-minus-right sum of the same
        cells, this tracks sin(heading - goal) with r = +0.996 rather than
        +0.877 and stays sign-correct over 97% of the circle rather than 84%
        -- the crude sum throws away the phase ordering inside each side.
        """
        r = self.r[self.i_pfl3]
        tot = r.sum()
        return float((r @ self._pfl3_sin) / tot) if tot > 1e-9 else 0.0

    def lr_difference(self) -> float:
        """Plain PFL3 left-minus-right, normalised -- kept for diagnostics."""
        r = self.r
        l, rr = r[self.i_pfl3_l].sum(), r[self.i_pfl3_r].sum()
        tot = l + rr
        return float((l - rr) / tot) if tot > 1e-9 else 0.0

    # ------------------------------------------------------------------
    @property
    def r(self) -> np.ndarray:
        return np.tanh(np.maximum(self.v, 0.0))

    def reset(self, heading: float = 0.0, goal: float = 0.0) -> None:
        self.v[:] = 0.0
        for _ in range(self.p.settle):
            self.step(heading, goal)

    def step(self, heading: float, goal: float, omega: float = 0.0) -> None:
        """Advance one dt.  `heading` and `goal` are angles in radians.

        `omega` is the angular-velocity drive into PEN_a/PEN_b, the fly's
        pathway for rotating its own heading bump.  **It is wired but does not
        work in this model, and the controller does not use it.**  Measured:

        * The anatomy is right.  Under the mirrored bridge convention (see
          connectome.phase_of) the EPG->PEN->EPG loop comes out at -12.4 deg via
          PEN_L and +12.1 deg via PEN_R -- opposite, symmetric to 0.3 deg, which
          is exactly the mechanism that should rotate a bump.
        * The attractor is not.  Released from its heading anchor the EPG bump
          collapses (amplitude 0.40 -> 0.04) and drifts 80-175 deg, at every
          recurrent gain from 0.2 to 2.2.  There is no self-sustaining bump for
          PEN to rotate, so with the anchor on, omega moves the readout by under
          1 deg per unit and steer() is unchanged to three decimals.

        This is a limit of the rate model, not of the data: it is unchanged on
        the whole-CNS male-cns dataset (the central complex is midline and was
        already complete in hemibrain -- identical counts), and row
        normalisation bounds the recurrent spectral radius at ~0.98 so the loop
        gain never reaches the unity that persistence needs.  See README, "Why
        the ring attractor does not hold".  Kept here because the pathway is
        real and the finding is worth preserving; controller.py gets its
        anticipation from a goal-velocity lead instead and says so.
        """
        p = self.p
        I = np.full(len(self.sel), p.bias)

        # Heading anchor: the fly pins its compass with visual input; we have an
        # encoder, so we pin it with the measured joint angle.
        I[self.i_epg] += p.g_anchor * von_mises(self.phases[self.i_epg], heading, p.kappa)
        # Goal bump.
        I[self.i_fc2] += p.g_goal * von_mises(self.phases[self.i_fc2], goal, p.kappa)
        # Angular velocity pushes the bump round: PEN_L and PEN_R oppose.
        if omega:
            I[self.i_pen_l] += p.g_omega * omega
            I[self.i_pen_r] -= p.g_omega * omega

        dv = (-self.v + p.g_rec * (self.W @ self.r) + I) * (p.dt / p.tau)
        self.v += dv
        np.clip(self.v, -4.0, 4.0, out=self.v)

    # ------------------------------------------------------------------
    def steer(self) -> float:
        """Commanded change of heading, in [-1, 1].

        **Sign convention: positive means "increase heading to reach the goal".**
        The underlying PFL3 readout tracks sin(heading - goal), which is the
        opposite sense -- it reports the error, not the correction -- so it is
        negated here.  Getting this backwards drives the joint away from the
        target and straight into a soft limit, so the convention lives in one
        place rather than at each call site.

        Offset and gain come from calibrate(); without that call this returns
        the raw (very small, DC-offset) differential.
        """
        err = np.clip((self._steer_raw() - self._off) / self._amp, -1.0, 1.0)
        return float(-err)

    def alignment(self) -> float:
        """How close heading is to goal, 1 aligned -> 0 orthogonal-or-worse.

        Taken from the magnitude of the steering command, which is the signal
        this model actually gets right.  Used to gate the reach: extend the arm
        once it is pointing at the target rather than sweeping sideways through
        the workspace.
        """
        return float(max(0.0, 1.0 - abs(self.steer())))

    def drive(self) -> float:
        """PFL2 population activity, normalised to [0,1] by calibrate().

        Diagnostic only.  In the fly PFL2 is reported as an alignment / forward
        -drive signal peaking when heading matches goal, but in this reduced
        model it comes out monotone in signed error (min near -100 deg, max near
        +100 deg) rather than peaked at zero -- so it is *not* wired to the
        reach gate.  Use alignment() for that.
        """
        if not len(self.i_pfl2):
            return 0.0
        raw = float(self.r[self.i_pfl2].mean())
        span = self._drive_hi - self._drive_lo
        return float(np.clip((raw - self._drive_lo) / span, 0.0, 1.0)) if span > 1e-12 else raw

    def heading_estimate(self) -> float:
        """Population-vector decode of the EPG bump -- what the circuit thinks."""
        r = self.r[self.i_epg]
        ph = self.phases[self.i_epg]
        ok = np.isfinite(ph)
        if not ok.any() or r[ok].sum() < 1e-9:
            return 0.0
        return float(np.angle(np.sum(r[ok] * np.exp(1j * ph[ok]))))

    def bump_amplitude(self) -> float:
        """Concentration of the EPG bump in [0,1]; low means no stable bump."""
        r = self.r[self.i_epg]
        ph = self.phases[self.i_epg]
        ok = np.isfinite(ph)
        if not ok.any() or r[ok].sum() < 1e-9:
            return 0.0
        return float(np.abs(np.sum(r[ok] * np.exp(1j * ph[ok]))) / r[ok].sum())


def build(calibrate: bool = True, conn: Connectome | None = None, **kw) -> CentralComplex:
    m = CentralComplex(conn if conn is not None else load(), CXParams(**kw))
    if calibrate:
        m.fit = m.calibrate()
    return m


if __name__ == "__main__":
    cx = build()
    print(f"CX network: {len(cx.sel)} neurons")
    print(f"  EPG {len(cx.i_epg)}  FC2 {len(cx.i_fc2)}  "
          f"PFL3 L/R {len(cx.i_pfl3_l)}/{len(cx.i_pfl3_r)}  PFL2 {len(cx.i_pfl2)}")
    print(f"  calibration: {cx.fit}")
    for e_deg in (-90, -30, 0, 30, 90):
        cx.reset(0.0, 0.0)
        for _ in range(40):
            cx.step(heading=np.radians(e_deg), goal=0.0)
        print(f"  err {e_deg:+4d} deg -> steer {cx.steer():+.3f}  drive {cx.drive():.3f}")
