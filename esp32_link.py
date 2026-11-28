"""HTTP client for the bench firmware in `firmware/esp32_web_control/`.

    link = ESP32Link("192.168.1.50")
    st = link.status()
    link.send({0: 30.0, 1: -12.0})       # joint index -> output degrees

**Coverage is 2 of the arm's 5 axes.**  The firmware drives J0 (turntable, vFOC
step/dir) and J1 (shoulder, MKS SERVO42C over UART).  J2 and the two wrist
motors are neither wired nor coded, so commands for them are computed and
reported but not sent.

Both goto endpoints retarget a move already in flight rather than rejecting it,
which is what makes streaming a control loop at 50 Hz work at all.  Even so the
loop is rate-limited here: the ESP32 runs a synchronous WebServer on the same
single thread as the step generator and the homing/move state machines, so
hammering it costs motion quality.  `min_interval` throttles to 20 Hz by
default and the controller keeps running at full rate underneath.

Safety notes from the Cycloidal-arm firmware README, none of them negotiable:
  * J1 refuses `goto` until homed -- rehome after every power-up, since its
    multi-turn encoder reference does not survive power-off;
  * speeds are capped in firmware (J1 25 deg/s, J0 90 deg/s) for encoder-wrap
    safety, and `arm.DPS_MAX` matches;
  * J0 is open loop -- blocked or phantom steps are invisible, so re-zero after
    any wiring work.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import requests

import arm


@dataclass
class ESP32Link:
    host: str
    timeout: float = 1.5
    min_interval: float = 0.05        # s between sends; 20 Hz
    dry_run: bool = False             # compute and log, send nothing

    _last: dict = field(default_factory=dict)
    _last_send: float = 0.0

    # -- plumbing -------------------------------------------------------
    def _url(self, path: str) -> str:
        h = self.host if self.host.startswith("http") else f"http://{self.host}"
        return f"{h}{path}"

    def _get(self, path: str, **params):
        if self.dry_run:
            return None
        r = requests.get(self._url(path), params=params, timeout=self.timeout)
        r.raise_for_status()
        return r

    # -- state ----------------------------------------------------------
    def status(self) -> dict:
        """Parsed /api/status. Keys: uart{deg,homed,min,max,err,...}, vfoc{deg,...}."""
        r = self._get("/api/status")
        return {} if r is None else r.json()

    def measured(self) -> np.ndarray | None:
        """Current angles as a 5-vector, with unwired joints left as NaN."""
        st = self.status()
        if not st:
            return None
        out = np.full(5, np.nan)
        out[0] = float(st.get("vfoc", {}).get("deg", np.nan))
        out[1] = float(st.get("uart", {}).get("deg", np.nan))
        return out

    def homed(self) -> bool:
        return bool(self.status().get("uart", {}).get("homed", False))

    # -- commands -------------------------------------------------------
    def set_speeds(self, j0_dps: float | None = None, j1_dps: float | None = None) -> None:
        """Firmware clamps these to its own ceilings; clamp here too so the
        requested value and the actual value do not silently diverge."""
        if j0_dps is not None:
            self._get("/api/vfoc/rate", v=min(j0_dps, arm.DPS_MAX[0]))
        if j1_dps is not None:
            self._get("/api/uart/speed", v=min(j1_dps, arm.DPS_MAX[1]))

    def send(self, targets: dict[int, float], force: bool = False) -> dict:
        """Stream joint targets. Keys are joint indices; values output degrees.

        Only wired joints are transmitted.  Returns what was actually sent.
        Deduplicated: a target that has not moved more than 0.05 deg is skipped,
        because re-sending it just costs the ESP32 a request.
        """
        now = time.monotonic()
        if not force and (now - self._last_send) < self.min_interval:
            return {}
        self._last_send = now

        sent = {}
        for j, deg in targets.items():
            if j not in arm.WIRED or not np.isfinite(deg):
                continue
            deg = float(np.clip(deg, *arm.LIMITS[j]))
            if not force and abs(self._last.get(j, 1e9) - deg) < 0.05:
                continue
            path = "/api/vfoc/goto" if j == 0 else "/api/uart/goto"
            try:
                self._get(path, deg=round(deg, 2))
                self._last[j] = deg
                sent[j] = deg
            except requests.RequestException as exc:
                # A dropped command is not fatal -- the next tick re-sends the
                # current target -- but a persistent failure must be visible.
                print(f"[esp32] J{j} -> {deg:.2f} failed: {exc}")
        return sent

    def stop(self) -> None:
        """Halt both axes.  Safe to call repeatedly."""
        for path in ("/api/uart/stop", "/api/vfoc/stop"):
            try:
                self._get(path)
            except requests.RequestException as exc:
                print(f"[esp32] {path} failed: {exc}")

    def log(self, after: int = 0) -> list[str]:
        r = self._get("/api/log", after=after)
        return [] if r is None else r.json().get("lines", [])


def run(controller, link: ESP32Link, seconds: float = 20.0,
        closed_loop: bool = True, verbose: bool = True) -> None:
    """Drive the arm from the controller for a while.

    closed_loop: feed the encoder angles back in each tick.  J1's are real; J0's
    come from the firmware's own open-loop step count, so they confirm what was
    commanded rather than what the shaft did.

    Stops the arm on any exception, including Ctrl-C -- leaving a stepper
    running after the controller dies is how gearboxes get hurt.
    """
    if not link.dry_run and not link.homed():
        raise RuntimeError("J1 is not homed - home it in the web UI first "
                           "(its encoder reference does not survive power-off)")
    link.set_speeds(j0_dps=arm.DPS_MAX[0], j1_dps=arm.DPS_MAX[1])

    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            meas = link.measured() if closed_loop else None
            if meas is not None:
                # Only overwrite the joints the hardware actually knows about.
                merged = controller.joints.copy()
                for j in arm.WIRED:
                    if np.isfinite(meas[j]):
                        merged[j] = meas[j]
                meas = merged
            cmd = controller.step(measured=meas)
            link.send({j: cmd[j] for j in arm.WIRED})
            if verbose:
                t = controller.tel
                print(f"  t={time.monotonic()-t0:5.2f}  J0 {cmd[0]:+7.2f}  J1 {cmd[1]:+7.2f}"
                      f"  steer {t.steer:+.2f}  align {t.alignment:.2f}"
                      f"{'  WITHDRAW' if t.withdrawing else ''}")
            time.sleep(controller.dt)
    finally:
        link.stop()


if __name__ == "__main__":
    import sys

    host = sys.argv[1] if len(sys.argv) > 1 else None
    if not host:
        print(__doc__)
        print("usage: python esp32_link.py <esp32-host-or-ip>")
        raise SystemExit(0)
    link = ESP32Link(host)
    print("status:", link.status())
