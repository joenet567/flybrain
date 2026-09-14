"""Load the cached neuPrint subgraph into signed weight matrices.

Offline: reads `data/` written by fetch_connectome.py.  Nothing here touches
the network.

Convention throughout: W[post, pre] -- row = receiving neuron -- so a state
update is `W @ r`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
DEFAULT_DATASET = "hemibrain"

TWO_PI = 2.0 * np.pi


def phase_of(glom, side: str, col) -> float:
    """Anatomical phase in radians from PB glomerulus (preferred) or FB column.

    **The two halves of the protocerebral bridge tile heading with opposite
    handedness** -- they are mirror images, so walking L1->L9 goes round the
    circle one way and R1->R9 goes round it the other.  The right side is
    therefore negated.

    This is not cosmetic.  With both sides numbered the same way, EPG->PEN->EPG
    comes out as -29.7 deg on the left and -27.7 deg on the right -- both PEN
    populations shifting the bump the *same* way, so there is no rotation
    mechanism at all and an angular-velocity input does nothing.  Mirroring the
    right side gives -12.4 deg and +12.1 deg: opposite, and symmetric to within
    0.3 deg.  That opposition is exactly how the fly rotates its heading bump.

    Fan-shaped body columns are numbered across the whole structure rather than
    per side, so they are not mirrored.
    """
    if glom is not None and np.isfinite(glom):
        k = (int(glom) - 1) % 8
        if side == "R":
            k = (8 - k) % 8
        return float(k * TWO_PI / 8)
    if col is not None and np.isfinite(col):
        return float(((int(col) - 1) % 8) * TWO_PI / 8)
    return float("nan")


@dataclass
class Connectome:
    ids: np.ndarray          # (N,) bodyId
    types: np.ndarray        # (N,) cell type
    sides: np.ndarray        # (N,) 'L' / 'R' / ''
    phases: np.ndarray       # (N,) anatomical phase, radians; NaN where unknown
    groups: np.ndarray       # (N,) cx_core / cx_extra / visual
    signs: np.ndarray        # (N,) +1 excitatory, -1 inhibitory (presynaptic)
    W: np.ndarray            # (N,N) signed, synapse-count weights
    rf: dict                 # bodyId -> (az, el) receptive field, visual cells

    # -- lookups ------------------------------------------------------------
    def idx(self, *types: str) -> np.ndarray:
        """Indices of all neurons whose type is any of `types`."""
        return np.flatnonzero(np.isin(self.types, types))

    def idx_prefix(self, *prefixes: str) -> np.ndarray:
        mask = np.zeros(len(self.types), bool)
        for p in prefixes:
            mask |= np.char.startswith(self.types.astype(str), p)
        return np.flatnonzero(mask)

    def idx_side(self, side: str, *types: str) -> np.ndarray:
        sel = self.idx(*types)
        return sel[self.sides[sel] == side]

    def group_idx(self, group: str) -> np.ndarray:
        return np.flatnonzero(self.groups == group)

    @property
    def n(self) -> int:
        return len(self.ids)

    def sub(self, idx: np.ndarray) -> "Connectome":
        """A self-contained Connectome over a subset of neurons."""
        idx = np.asarray(idx)
        return Connectome(
            ids=self.ids[idx], types=self.types[idx], sides=self.sides[idx],
            phases=self.phases[idx], groups=self.groups[idx], signs=self.signs[idx],
            W=self.W[np.ix_(idx, idx)],
            rf={k: v for k, v in self.rf.items() if k in set(self.ids[idx])},
        )

    def describe(self) -> str:
        out = [f"{self.n} neurons, {int((self.W != 0).sum())} edges"]
        s = pd.Series(self.types).value_counts()
        out.append("  " + ", ".join(f"{t}:{c}" for t, c in s.head(12).items()))
        return "\n".join(out)


def _receptive_fields(centroids: pd.DataFrame, types: dict | None = None) -> dict:
    """Map lobula synapse centroids onto an azimuth/elevation receptive field.

    The lobula is retinotopic, so a cell's synapse centroid stands in for where
    it looks.  Centroids are projected onto their two principal axes, then
    mapped to [-1,1] **by rank** rather than by raw extent.

    Rank rather than min-max because the raw centroid cloud is lopsided -- the
    the cells cluster within each lobula layer -- so scaling by extent
    leaves most cells bunched on one side and the population decode comes out
    compressed and biased.  What we actually know about the lobula is that it
    tiles the visual field roughly evenly, so spreading the cells uniformly in
    rank order is the better model of retinotopy.  Ordering is preserved, which
    is what the tracker relies on.

    Fitted **per cell type**.  Pooled across types the leading principal axis
    separates the types themselves -- they occupy different lobula layers -- so
    it encodes layer, not azimuth, and each type ends up bunched into its own
    corner.  Each LC type tiles the visual field on its own, so each gets its
    own fit.
    """
    if centroids.empty:
        return {}
    xyz_all = centroids[["x", "y", "z"]].to_numpy(float)
    ok = np.isfinite(xyz_all).all(axis=1)
    xyz_all, ids_all = xyz_all[ok], centroids["bodyId"].to_numpy()[ok]
    if len(xyz_all) < 3:
        return {}

    if types:
        labels = np.array([types.get(int(b), "?") for b in ids_all])
    else:
        labels = np.zeros(len(ids_all), dtype=int).astype(str)

    out: dict = {}
    for lab in np.unique(labels):
        m = labels == lab
        xyz, ids = xyz_all[m], ids_all[m]
        if len(xyz) < 3:
            continue
        c = xyz - xyz.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        proj = c @ vt[:2].T                               # 2 principal axes
        k_n = len(proj)
        norm = np.empty_like(proj)
        for k in range(2):
            order = np.argsort(proj[:, k], kind="stable")
            ranks = np.empty(k_n)
            ranks[order] = np.arange(k_n)
            norm[:, k] = 2.0 * (ranks + 0.5) / k_n - 1.0  # uniform on [-1, 1]
        out.update({int(b): (float(a), float(e)) for b, (a, e) in zip(ids, norm)})
    return out


def load(weight_scale: float | None = None, row_normalize: bool = True,
         dataset: str = DEFAULT_DATASET) -> Connectome:
    """Load the cached graph for one dataset.

    dataset: subdirectory of data/ -- "hemibrain" (default) or "male-cns".

    male-cns is the whole CNS and carries measured neurotransmitter
    predictions, so its E/I signs come from data rather than from published
    cell-type identity, and it has roughly twice the visual projection neurons
    -- which makes it the better substrate for *tracking* (2.96 deg mean lag vs
    3.92 deg).  hemibrain is nonetheless the default because end to end it
    reaches better (95% of targets within 8 mm vs 80%, 38/40 vs 32/40): its
    steering readout is sign-correct over the whole circle where male-cns
    manages 0.96, and the shortfall propagates through the alignment gate into
    reaches that never extend.

    The central complex is the *same size* in both -- it is a midline structure
    and was already complete in hemibrain (EPG 46, Delta7 42, PEN 20/22 in each).

    weight_scale: synapse counts are divided by this so downstream gains are
    O(1).  Default is the mean nonzero edge weight, which puts a typical
    connection at 1.0.

    row_normalize: scale each postsynaptic neuron's input weights to sum to 1
    in absolute value.  A connectome gives relative synaptic strength, not
    absolute -- a cell with 400 incoming edges is not driven 400x harder than
    one with 1 -- and real neurons regulate total input.  Without this the
    recurrent term swamps every external input and the network saturates.
    Relative weights and E/I ratio within each row are untouched.
    """
    root = DATA / dataset
    if not root.exists():
        raise FileNotFoundError(
            "\n".join([
                f"No connectome data for '{dataset}' at {root}.",
                "It is not shipped with the repo -- it is derived, and",
                "fetch_connectome.py reproduces it exactly. Fetch it once",
                "(free neuPrint token: https://neuprint.janelia.org/account):",
                "    set NEUPRINT_TOKEN=...",
                f"    python fetch_connectome.py --dataset {dataset}",
                f"    python train.py {dataset}        # fits the reach readout",
            ]))
    neurons = pd.read_csv(root / "neurons.csv")
    conns = pd.read_csv(root / "connections.csv")
    try:
        cent = pd.read_csv(root / "visual_centroids.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        cent = pd.DataFrame(columns=["bodyId", "x", "y", "z"])

    ids = neurons["bodyId"].to_numpy()
    pos = {int(b): i for i, b in enumerate(ids)}
    n = len(ids)

    signs = neurons["sign"].to_numpy(float)
    W = np.zeros((n, n), dtype=np.float32)
    pre = conns["pre_id"].map(pos).to_numpy()
    post = conns["post_id"].map(pos).to_numpy()
    w = conns["weight"].to_numpy(float)
    if weight_scale is None:
        weight_scale = float(w.mean()) if len(w) else 1.0
    # signed by the PREsynaptic cell's transmitter (Dale's law)
    np.add.at(W, (post, pre), (w * signs[pre] / weight_scale).astype(np.float32))

    if row_normalize:
        scale = np.abs(W).sum(axis=1, keepdims=True)
        scale[scale == 0] = 1.0
        W /= scale

    # Phase is recomputed here rather than read from the cache, so the handedness
    # convention lives in one place and changing it needs no re-fetch.
    sides_arr = neurons["side"].fillna("").to_numpy(str)
    phases = np.array([
        phase_of(g, s, c)
        for g, s, c in zip(neurons.get("glom"), sides_arr, neurons.get("col"))
    ])

    return Connectome(
        ids=ids,
        types=neurons["type"].to_numpy(str),
        sides=sides_arr,
        phases=phases,
        groups=neurons["group"].to_numpy(str),
        signs=signs,
        W=W,
        rf=_receptive_fields(
            cent, dict(zip(neurons["bodyId"].astype(int), neurons["type"]))
        ),
    )


if __name__ == "__main__":
    import sys
    ds = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET
    c = load(dataset=ds)
    print(f"[{ds}]")
    print(c.describe())
    print("\ncore populations:")
    for t in ["EPG", "Delta7", "PEN_a(PEN1)", "PFL3", "PFL2", "FC2B"]:
        i = c.idx(t)
        ph = c.phases[i]
        print(f"  {t:14s} n={len(i):3d}  phase {np.degrees(np.nanmin(ph)):.0f}"
              f"..{np.degrees(np.nanmax(ph)):.0f} deg")
    print(f"\nreceptive fields mapped: {len(c.rf)}")
