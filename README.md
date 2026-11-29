# flybrain — a *Drosophila* connectome as the arm's control module

Drives a 5-DOF robot arm from circuitry pulled out of the fly connectome
(neuPrint `hemibrain:v1.2.1`, optionally `male-cns:v1.0`): reach a goal position,
track a moving object, and withdraw from something looming at the tool. The arm
is [Cycloidal-arm](https://github.com/joenet567/Cycloidal-arm).

Runs on a PC and streams joint targets to the arm's bench ESP32 over its HTTP
API. It does **not** run on the ESP32: the network has thousands of neurons and
tens of thousands of edges (see Datasets).

**Status:** the controller, the ablation study and the simulated demo run
offline from fetched data. All figures below come from simulation. Streaming to
hardware is implemented in `esp32_link.py`, but the arm's bench firmware drives
only 2 of the 5 axes (see Hardware notes).

## Setup (required once)

The connectome data is **not** in the repo. It is derived CSV that
`fetch_connectome.py` reproduces. You need a free neuPrint token from
[neuprint.janelia.org/account](https://neuprint.janelia.org/account); it is read
from `NEUPRINT_TOKEN` (or `~/.neuprint_token`) and never written to the repo.

```bash
pip install numpy pandas requests neuprint-python

set NEUPRINT_TOKEN=...                           # Windows; export on POSIX
python fetch_connectome.py --dataset hemibrain   # needs network, writes data/hemibrain/
python train.py hemibrain                        # fits the reach readout
```

Then:

```bash
python demo.py                              # reach + track + withdraw, sim only
python demo.py 192.168.1.50                 # ... and stream J0/J1 to the bench
python ablate.py                            # does the fly's wiring matter?
```

For the whole-CNS connectome instead, repeat the two setup steps with
`--dataset male-cns` / `train.py male-cns`, then pass `--dataset=male-cns` to
`demo.py`. Note that `fetch_connectome.py` defaults to `male-cns`, while the
other scripts default to `hemibrain`, so always pass `--dataset` when fetching.

Python 3 with `numpy`, `pandas`, `requests` and `neuprint-python` is required.
Running anything before fetching raises a `FileNotFoundError` whose message
names the exact step you missed.

---

## What is real and what is not

This is the part worth reading before trusting any of it. The two halves of the
controller have very different claims behind them, and `ablate.py` measures the
difference rather than asserting it.

### J0 (base yaw) — genuinely the fly's computation

The fly's central complex *is* a goal-direction controller. A ring attractor of
**EPG** cells holds current heading as a bump of activity, stabilised by
**Δ7**'s anti-phase inhibition; a second bump in **FC2** holds the goal; and
**PFL3** cells read the angular difference out as a steering command.

None of that comparison is coded here. PFL3 receives EPG (1,519 synapses) and
FC2 (7,928 synapses) through real connectome edges, and the left and right PFL3
populations sample them with **opposite ±80.6° anatomical offsets** (exactly
symmetric) — so `sin(heading − goal)` falls out of the wiring. Measured:

| | corr. with ideal command | sign correct |
|---|---|---|
| **real connectome** | **+1.000** | **100%** |
| wiring shuffled (6 seeds) | +0.21 ± 0.71 | 54% ± 27% |

Shuffling preserves every neuron's in-degree, total input and weight
distribution, and destroys only *who connects to whom*. The circuit collapses to
chance, and two of six shuffles produced **inverted** controllers. The specific
fly wiring is doing the work.

Two supporting details also came out of the data rather than being assumed:
the EPG→Δ7 connection has a weighted mean phase offset of **159.5°**, broadly
the anti-phase inhibition that shapes a single bump; and the steering
readout works far better as a phase-weighted population vector over PFL3 than as a plain left-minus-right sum of the same cells (r = +0.996 vs
+0.877 when first measured), because the crude sum throws away the phase
ordering inside each side.

**The two halves of the protocerebral bridge tile heading with opposite
handedness**, and getting that wrong hides the mechanism entirely. Numbering
both sides the same way makes `EPG→PEN→EPG` come out as −29.7° on the left and
−27.7° on the right — both PEN populations shifting the bump the *same* way, so
there is no rotation mechanism at all. Mirroring the right side gives **−12.4°
and +12.1°**: opposite, and symmetric to within 0.3°. It also makes PFL3's two
sides exactly symmetric (−80.6°/+80.6°, against −80.6°/+67.5° unmirrored) and
improves the steering readout (r +0.996 → **+1.000**, residual phase
4.98° → 0.60°) and the reach.

One figure moves the other way: EPG→Δ7 drops from 174° to 159.5°, i.e. slightly
further from ideal anti-phase — probably because Δ7 cells span glomeruli on both
sides and this parser anchors them to the first. Three independent improvements
against one small regression is why the mirrored convention is the one used.
See `connectome.phase_of`.

### J1/J2/J3 (the reach) — the fly's wiring, not the fly's computation

**The fly has no arm.** Nothing in the connectome knows about link lengths or
inverse kinematics. This half is standard reservoir computing with the
recurrent matrix taken from the connectome instead of drawn at random: the
fan-shaped body columnar network (PFN / hDelta / vDelta, 707 cells) supplies a
fixed nonlinear dynamical substrate, and only a linear readout is trained, by
ridge regression against a damped-least-squares IK teacher.

The FB is at least a *thematically* apt substrate — it is where the fly does
vector arithmetic, carrying travelling direction and summing it into a home
vector for path integration — but the ablation says that is where the
resemblance stops:

| | closed-loop final error (median) |
|---|---|
| real connectome | 5.45 mm |
| wiring shuffled | 5.03 mm |
| **no reservoir at all** | **78.65 mm** |
| DLS teacher (reference) | 0.00 mm |

The recurrence is essential — an order of magnitude — but a shuffled network
reaches just as well. **For the reach, the fly's connectome is working as a
generic reservoir, not as fly-specific circuitry.** Said plainly so nobody
mistakes this half for neuroscience.

### Other honest limitations

- **The model is not translation-invariant.** Measured directly: park the goal
  bump anywhere but phase 0 and the steering curve degrades or saturates. 24
  PFL3 cells spread over 7 glomeruli and 9 columns of a *half* brain are too
  sparse for a phase-invariant comparison. So `controller.py` presents the
  error with the goal parked at phase 0 rather than placing both bumps at their
  true absolute angles. The comparison is real; the reference frame is chosen.
- **A handful of scalars are fitted, not derived.** The connectome gives
  relative synaptic strength, not absolute, so recurrent/input gains, an
  operating point, and a downstream readout gain and offset are fitted by grid
  search and calibration sweeps. Structure is biological; operating point is
  engineered.
- **Neurotransmitter signs come from the literature, not the data.**
  `hemibrain:v1.2.1` exposes no per-neuron `predictedNt`, so Δ7 and the ring
  neurons are marked inhibitory by published cell-type identity and everything
  else defaults to excitatory. See `INHIBITORY_PREFIXES` in
  `fetch_connectome.py`.
- **Input weights are row-normalised.** Without it the recurrent term swamps
  every external input and the network saturates. Relative weights and E/I
  ratio within each row are preserved.
- **PFL2 is not wired to anything.** In the fly it is reported as an alignment
  signal peaking when heading matches goal; in this reduced model it comes out
  monotone in signed error instead, so the reach gate uses the steering
  magnitude and PFL2 is exposed as a diagnostic only.
- **The angular-velocity pathway (PEN_a/PEN_b) is wired but does not work.** See
  "Why the ring attractor does not hold" below — it is a limit of the rate
  model, not of the data. The pathway is kept in `cx.py` because it is real and
  the negative result is worth preserving.
- **The tracking lead is engineered, not biological.** Since PEN could not
  supply anticipation, `controller._goal_lead()` places the goal bump where the
  target is heading — a lead term on a smoothed velocity estimate, capped at
  35°. The comparison it feeds is still the connectome's; the prediction is not.

---

## Why the ring attractor does not hold

The one thing this model does *not* reproduce is a self-sustaining heading bump.
Released from its anchor, the EPG bump collapses (amplitude 0.40 → 0.04) and
drifts 80–175°, at every recurrent gain from 0.2 to 2.2. That is why the
PEN angular-velocity pathway does nothing: PEN's job is to rotate a bump that
holds itself, and there isn't one.

**An earlier version of this README blamed hemibrain being half a brain. That was
wrong, and the whole-CNS dataset disproved it.** The central complex is a midline
structure and was already complete in hemibrain — male-cns has *identical* counts
(EPG 46, Δ7 42, PEN 20/22). Switching to it, with measured neurotransmitter signs
and 47% more edges, changes nothing: the bump still collapses to 0.044 and drifts
~175°.

The real cause is in the model:

| g_rec | max Re eig(g_rec·W·D) — hemibrain | male-cns |
|---|---|---|
| 0.2 | +0.196 | +0.195 |
| 1.0 | +0.940 | +0.930 |
| 2.2 | +0.766 | +1.144 |

Persistence needs the recurrent loop gain to reach 1 — recurrent drive matching
the leak. **Row normalisation bounds the spectral radius of W at ~0.98** (an
ℓ1-normalised matrix has spectral radius ≤ 1), so with `g_rec ≤ 1` it never gets
there. Push past it and the wrong mode goes unstable: a ring attractor needs loop
gain above 1 for the *spatially structured* mode while staying below 1 for the
*uniform* mode, and a single global gain on an ℓ1-normalised matrix cannot
separate the two. At g_rec = 2.2 on male-cns the eigenvalue does exceed 1 — and
the bump is destroyed at plant time (amplitude 0.199), because it is the uniform
mode that went unstable. Turning row normalisation off does not rescue it either.

Getting a real attractor would mean separating excitatory and inhibitory gains so
the bump and uniform modes can be tuned independently, rather than scaling one
signed matrix — i.e. a different model, not a different dataset.

---

## Datasets

Both are cached under `data/<name>/`; pass `--dataset` to `fetch_connectome.py`,
`train.py` and `demo.py`, or `load(dataset=...)`.

| | hemibrain:v1.2.1 (default) | male-cns:v1.0 |
|---|---|---|
| neurons / edges | 2,246 / 53,045 | 2,561 / 77,848 |
| central complex | complete | identical counts |
| visual projection cells | LC11 71, LC18 103, LPLC2 85 | **143 / 208 / 185** |
| E/I signs | published cell-type identity | **measured `consensusNt`** |
| steering sign-correct | **100%** | 96% |
| reach within 8 mm | **95%** (38/40) | 80% (32/40) |
| tracking lag | 3.92° | **2.96°** |

male-cns is better where data volume matters — twice the LC cells gives a better
retinotopic decode and the lowest tracking lag — and its signs are measured
rather than inferred, which corrected five cell types this project had wrong
(ExR1 and IbSpsP are cholinergic, not inhibitory; ExR2/ExR3/EL are modulators).
hemibrain is still the default because end to end it reaches better: its steering
readout is sign-correct over the whole circle, and male-cns's 4% shortfall
propagates through the alignment gate into reaches that never extend.

---

## Measured performance

`python demo.py`, simulation only, 50 Hz:

| | |
|---|---|
| Reach, 40 random targets | median **7.8 mm**, 95% within 8 mm, settles in **2.2 s** median (38/40 inside a 12 s cap) |
| Track, object sweeping ±45° | mean lag **3.9°**, p90 8.2°, object never lost (11.3° with the lead off — 65% better) |
| Withdraw | looming detected in **0.94 s**, tool retracted 394 → 127 mm |
| Track, faster ±60° / 5 s sweep | mean lag **10.6°** (31.3° with the lead off — 66% better) |

The reach figure is end-to-end through the whole controller — steering,
gating and reservoir together — so it is worse than `train.py`'s reach-only
number, which is the honest comparison to quote.

---

## Layout

| file | what it is |
|---|---|
| `fetch_connectome.py` | pulls the subgraph from neuPrint → `data/` (needs a token, run once) |
| `connectome.py` | loads the cache into signed weight matrices; anatomical phase; LC retinotopy |
| `cx.py` | the central complex: ring attractor, goal bump, PFL3 steering readout |
| `arm.py` | 5-DOF kinematics, limits, planar reach, the DLS teacher |
| `reservoir.py` | FB columnar reservoir + trained reach readout |
| `train.py` | fits the readout, reports closed-loop accuracy |
| `tracker.py` | LC11/LC18 object tracking, LPLC2 looming |
| `controller.py` | top level; also the wrist differential mixing |
| `esp32_link.py` | HTTP client for `firmware/esp32_web_control/` in [Cycloidal-arm](https://github.com/joenet567/Cycloidal-arm) |
| `ablate.py` | the shuffle controls behind the claims above |
| `demo.py` | reach / track / withdraw end to end |

---

## Hardware notes

**Coverage is 2 of 5 axes.** The bench firmware drives J0 (turntable, vFOC
step/dir) and J1 (shoulder, MKS SERVO42C over UART). J2 and the two wrist
motors are not wired or coded, so their commands are computed and reported but
not transmitted. `controller.wrist_mix()` implements the differential's
`motorA = pitch − roll` / `motorB = pitch + roll` convention for when they are.

Constraints from the bench firmware in
[Cycloidal-arm](https://github.com/joenet567/Cycloidal-arm/tree/main/firmware/esp32_web_control)
(see its README), none of them negotiable:

- **J1 must be homed after every power-up** — its multi-turn encoder reference
  does not survive power-off, and `goto` is refused until it is.
- **Speed ceilings are encoder-wrap safety, not performance tuning.** J1 is
  capped at 25 °/s and J0 at 90 °/s in firmware; `arm.DPS_MAX` matches and the
  controller clamps to it. Do not raise either.
- **J0 is open loop.** Blocked or phantom steps are invisible to the firmware —
  re-zero after any wiring work.
- The control loop is throttled to 20 Hz in `esp32_link.py`: the ESP32 runs its
  web server on the same single thread as the step generator and the motion
  state machines. Both `goto` endpoints retarget a move in flight, which is
  what makes streaming work at all.

`esp32_link.run()` stops both axes on any exception, Ctrl-C included.

## Provenance

Data: neuPrint (Janelia) — `hemibrain:v1.2.1` (2,246 neurons, 53,045
connections) and `male-cns:v1.0` (2,561 / 77,848), weight ≥ 3. Fetched into
`data/<name>/`, which is gitignored: the cache and the trained readouts are
derived artefacts, reproducible from `fetch_connectome.py` + `train.py`, so they
are not carried in the repo. Cell-type identities and the circuit interpretation follow Hulse et
al. 2021 (*eLife*), Turner-Evans et al. 2020 (*Neuron*), and Wolff & Rubin 2018
(*J. Comp. Neurol.*).

## License

MIT, see [LICENSE](LICENSE).
