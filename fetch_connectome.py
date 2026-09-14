"""Pull the Drosophila central-complex steering circuit + visual object detectors
from neuPrint and cache them locally as a weighted, signed graph.

Run once (needs network + a neuPrint token); everything else in this package
then runs offline from `data/`.

    set NEUPRINT_TOKEN=...        (Windows)   or   export NEUPRINT_TOKEN=...
    python fetch_connectome.py

Token: https://neuprint.janelia.org/account  -- never commit it.

What gets pulled and why
------------------------
The central complex (CX) is the fly's goal-direction controller: a ring
attractor (EPG) holds current heading, a second bump (FC2) holds the goal, and
PFL3 cells read the angular difference out as a left/right turn command.  That
is structurally the same problem as pointing a turntable at a target, so the
circuit is used for real rather than as a metaphor -- see README.md.

The `instance` field carries the anatomy we need:
    EPG(PB08)_L5          -> protocerebral bridge glomerulus L5      (heading phase)
    PFL3(PB12c)_L1_C3     -> PB glomerulus L1, fan-shaped body col 3 (heading vs goal)
    Delta7(PB15)_L1L9R8_R -> the glomeruli one Delta7 spans          (ring inhibition)
    FC2B(FQ7)_C1_L        -> FB column 1                             (goal phase)
"""

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

from connectome import phase_of

DATA = Path(__file__).parent / "data"
SERVER = "neuprint.janelia.org"

# slug -> neuPrint dataset name.  The slug names the data/ subdirectory.
DATASETS = {
    "male-cns": "male-cns:v1.0",
    "hemibrain": "hemibrain:v1.2.1",
}
DEFAULT = "male-cns"

# ---------------------------------------------------------------------------
# Cell types to pull.
#
# CX_CORE is the steering circuit proper; CX_EXTRA widens the subgraph so the
# recurrent reservoir (reservoir.py) has richer dynamics to draw on.  Visual
# types are the small-object and looming detectors that feed object tracking.
# ---------------------------------------------------------------------------
CX_CORE = [
    "EPG",                      # compass bump -- current heading
    "PEN_a(PEN1)", "PEN_b(PEN2)",   # rotate the bump by angular velocity
    "PEG",                      # bump maintenance
    "Delta7",                   # global inhibition -> single stable bump
    "FC2A", "FC2B", "FC2C",     # goal-direction bump
    "PFL1", "PFL2", "PFL3",     # heading-vs-goal readout -> steering / drive
    "ExR1", "ExR2", "ExR3",     # ring neurons, state/gain control
    "hDeltaB",                  # FB local, goal bump support
]
CX_EXTRA = [
    "PFNd", "PFNv", "PFNp_a", "PFNp_b", "PFNp_c",
    "PFNa", "PFNm_a", "PFNm_b",
    "hDeltaA", "hDeltaC", "hDeltaD", "hDeltaE", "hDeltaF",
    "hDeltaG", "hDeltaH", "hDeltaI", "hDeltaJ", "hDeltaK",
    "vDeltaA_a", "vDeltaB", "vDeltaC", "vDeltaD", "vDeltaE",
    "EL", "ER1_a", "ER2_a", "ER3a_a", "ER4d", "ER4m",
    "IbSpsP", "LNO1", "LNO2", "LCNOp",
]
VISUAL = ["LC10", "LC11", "LC18", "LPLC2", "LC12", "LC17"]

# ---------------------------------------------------------------------------
# Neurotransmitter sign.
#
# male-cns carries `consensusNt`, so signs come from the data.  hemibrain
# :v1.2.1 exposes none, and falls back to published cell-type identity.
#
# Fast synaptic sign in Drosophila: acetylcholine excites, GABA inhibits, and
# glutamate is inhibitory via the GluCl channel (which is why Delta7, the ring's
# inhibitory backbone, is glutamatergic).  Dopamine, serotonin and octopamine
# are neuromodulators rather than fast transmitters, so they get sign 0 and drop
# out of the recurrent dynamics instead of being forced into an E or I role they
# do not play on this timescale.
# ---------------------------------------------------------------------------
NT_SIGN = {
    "acetylcholine": 1,
    "gaba": -1,
    "glutamate": -1,
    "dopamine": 0,
    "serotonin": 0,
    "octopamine": 0,
    "histamine": -1,
}

# Fallback only, for datasets with no NT predictions.  Measured male-cns NT
# showed this list was wrong about ExR1 (cholinergic) and IbSpsP (cholinergic),
# and that ExR2/ExR3/EL are modulators rather than inhibitory -- kept as-is
# because it is what hemibrain-only runs had available, not because it is right.
# Sources: Hulse et al. 2021 eLife, Turner-Evans et al. 2020 Neuron,
# Wolff & Rubin 2018 JCN.
INHIBITORY_PREFIXES = ("Delta7", "ER", "ExR", "EL", "LNO", "LCNO", "IbSpsP")


def nt_sign(cell_type: str, nt: str | None = None) -> int:
    """+1 excitatory, -1 inhibitory, 0 neuromodulator.

    Uses the dataset's own neurotransmitter call where there is one, and falls
    back to published cell-type identity otherwise.
    """
    if isinstance(nt, str) and nt.strip():
        s = NT_SIGN.get(nt.strip().lower())
        if s is not None:
            return s
    return -1 if cell_type.startswith(INHIBITORY_PREFIXES) else 1


# ---------------------------------------------------------------------------
# instance parsing -> anatomical phase
# ---------------------------------------------------------------------------
_PB_RE = re.compile(r"_([LR])(\d)")            # _L5 / _R3
_COL_RE = re.compile(r"_C(\d+)")               # _C3
_D7_RE = re.compile(r"\(PB15\)_([LR0-9]+)_")   # Delta7 glomerulus span


def parse_instance(inst: str, cell_type: str) -> dict:
    """Extract side / PB glomerulus / FB column from a neuPrint instance name.

    PB glomeruli are numbered 1-9 on each side, and the two sides tile heading
    twice over with **opposite handedness** -- see connectome.phase_of, which
    owns that convention and is called at the end of this function.
    """
    out = {"side": None, "glom": None, "col": None, "phase": None}
    if not inst:
        return out

    if "_L" in inst or "(L" in inst or inst.endswith("_L"):
        out["side"] = "L"
    if "_R" in inst or "(R" in inst or inst.endswith("_R"):
        out["side"] = "R"

    m = _PB_RE.search(inst)
    if m:
        out["side"] = m.group(1)
        out["glom"] = int(m.group(2))

    m = _COL_RE.search(inst)
    if m:
        out["col"] = int(m.group(1))

    # Delta7 spans several glomeruli; take the first as its anchor phase.
    if cell_type == "Delta7":
        m = _D7_RE.search(inst)
        if m:
            gl = re.findall(r"([LR])(\d)", m.group(1))
            if gl:
                out["side"], out["glom"] = gl[0][0], int(gl[0][1])

    # Phase is derived by connectome.phase_of so the handedness convention
    # (the two halves of the bridge are mirror images) lives in one place.
    # Written to the cache for reference only -- load() recomputes it, so
    # changing the convention needs no re-fetch.
    out["phase"] = phase_of(out["glom"], out["side"], out["col"])
    return out


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DEFAULT, choices=sorted(DATASETS),
                    help="which connectome to pull (default: %(default)s)")
    args = ap.parse_args(argv)
    slug = args.dataset
    dataset = DATASETS[slug]
    out_dir = DATA / slug

    token = os.environ.get("NEUPRINT_TOKEN") or os.environ.get(
        "NEUPRINT_APPLICATION_CREDENTIALS"
    )
    if not token:
        # Fall back to a local file so the token never has to live in the repo.
        for cand in (Path.home() / ".neuprint_token", DATA.parent / ".token"):
            if cand.exists():
                token = cand.read_text().strip()
                break
    if not token:
        print("No token. Set NEUPRINT_TOKEN or write ~/.neuprint_token", file=sys.stderr)
        return 1

    os.environ["NEUPRINT_APPLICATION_CREDENTIALS"] = token
    from neuprint import Client, fetch_custom

    client = Client(SERVER, dataset=dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"connected: {dataset}  ->  {out_dir}")

    all_types = CX_CORE + CX_EXTRA + VISUAL
    tlist = ",".join(f"'{t}'" for t in all_types)
    # hemibrain has no neurotransmitter calls; ask for them only where they exist.
    has_nt = slug != "hemibrain"
    nt_field = "n.consensusNt" if has_nt else "null"

    # --- neurons -----------------------------------------------------------
    neurons = fetch_custom(
        f"""
        MATCH (n:Neuron)
        WHERE n.type IN [{tlist}] AND n.status STARTS WITH 'Traced'
        RETURN n.bodyId AS bodyId, n.type AS type, n.instance AS instance,
               n.pre AS pre, n.post AS post, {nt_field} AS nt
        ORDER BY n.type, n.instance, n.bodyId
        """,
        client=client,
    )
    print(f"neurons: {len(neurons)}")
    if neurons.empty:
        print("no neurons returned -- aborting", file=sys.stderr)
        return 1

    parsed = [parse_instance(r.instance, r.type) for r in neurons.itertuples()]
    for key in ("side", "glom", "col", "phase"):
        neurons[key] = [p[key] for p in parsed]
    neurons["sign"] = [nt_sign(t, nt) for t, nt in zip(neurons["type"], neurons["nt"])]
    neurons["group"] = [
        "cx_core" if t in CX_CORE else ("visual" if t in VISUAL else "cx_extra")
        for t in neurons["type"]
    ]

    # --- connectivity ------------------------------------------------------
    # Filter by type, not by an inlined bodyId list -- a few thousand IDs makes
    # the Cypher large enough that the server rejects it.  Traced-only is
    # re-applied in pandas below.
    conns = fetch_custom(
        f"""
        MATCH (a:Neuron)-[w:ConnectsTo]->(b:Neuron)
        WHERE a.type IN [{tlist}] AND b.type IN [{tlist}] AND w.weight >= 3
        RETURN a.bodyId AS pre_id, b.bodyId AS post_id, w.weight AS weight
        """,
        client=client,
    )
    keep = set(neurons["bodyId"])
    conns = conns[conns["pre_id"].isin(keep) & conns["post_id"].isin(keep)].reset_index(drop=True)
    print(f"connections (weight>=3, traced-traced): {len(conns)}")

    # --- save the graph now ------------------------------------------------
    # Retinotopy below is a nice-to-have and much more expensive; don't let it
    # cost us the graph if it times out.
    neurons.to_csv(out_dir / "neurons.csv", index=False)
    conns.to_csv(out_dir / "connections.csv", index=False)

    # --- visual retinotopy -------------------------------------------------
    # LC cells carry no columnar instance in v1.2.1, so receptive-field position
    # is recovered from the centroid of each cell's presynapses.  The lobula is
    # retinotopic, so centroid position stands in for RF position.  Restricted
    # to the small-object / looming detectors actually used by the tracker.
    RF_TYPES = ["LC11", "LC18", "LPLC2"]
    centroids = pd.DataFrame(columns=["bodyId", "x", "y", "z"])
    try:
        rf = ",".join(f"'{t}'" for t in RF_TYPES)
        centroids = fetch_custom(
            f"""
            MATCH (n:Neuron)-[:Contains]->(:SynapseSet)-[:Contains]->(s:Synapse)
            WHERE n.type IN [{rf}] AND n.status STARTS WITH 'Traced' AND s.type = 'pre'
            RETURN n.bodyId AS bodyId,
                   avg(s.location.x) AS x,
                   avg(s.location.y) AS y,
                   avg(s.location.z) AS z
            """,
            client=client,
        )
        print(f"visual centroids: {len(centroids)}")
    except Exception as exc:                                  # noqa: BLE001
        print(f"retinotopy fetch failed ({type(exc).__name__}) -- "
              f"tracker will fall back to a uniform RF grid")

    centroids.to_csv(out_dir / "visual_centroids.csv", index=False)
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "server": SERVER,
                "n_neurons": int(len(neurons)),
                "n_connections": int(len(conns)),
                "min_weight": 3,
                "cx_core": CX_CORE,
                "cx_extra": CX_EXTRA,
                "visual": VISUAL,
                "inhibitory_prefixes": list(INHIBITORY_PREFIXES),
                "note": "signs are from published cell-type identity; "
                        "hemibrain:v1.2.1 has no per-neuron predictedNt",
            },
            indent=2,
        )
    )
    print(f"wrote {out_dir}")

    by_type = neurons.groupby("type").size().sort_values(ascending=False)
    print("\ntop types:")
    print(by_type.head(20).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
