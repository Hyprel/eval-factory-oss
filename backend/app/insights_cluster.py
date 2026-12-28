"""Group vectors by meaning and lay them out on a 2D map. Pure numpy: no database, no model, no network.

The method, in the order it runs:

  1. Groups. Spherical k-means (cosine similarity) over the unit vectors. The number of groups is the one with
     the best silhouette in a small range, so the page shows a handful of groups, not fifty.
  2. Sub-groups. Each group that is big enough is split the same way, and the split is kept only when it is
     clearly better than leaving the group whole.
  3. Fit. Every item gets its similarity to the centre of its sub-group. Items far below what is typical for
     the whole map are a "loose fit"; items further out still "fit no group". The two cut-offs are stored with
     the map, so an item that arrives later is judged by the same rule.
  4. Layout. The centres are placed with classical multidimensional scaling, so groups that mean similar things
     sit near each other, then pushed apart until no two overlap. Items are drawn around their own centre along
     the two directions in which that sub-group varies most.

A "leaf" is the smallest unit: a sub-group, or a whole group when it was not split. Everything a later item
needs to be placed without re-clustering (centre, 2D anchor, radius, local axes) is kept per leaf.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .enums import Fit

MIN_GROUP = 3          # a group smaller than this is dissolved into its nearest neighbour
MAX_GROUPS = 12
MAX_SUBS = 6
MIN_SPLIT = 12         # a group needs this many items before it is split into sub-groups
SPLIT_GAIN = 0.12      # silhouette a split must reach to be kept
MIN_SUB_SHARE = 0.05   # a sub-group holds at least this share of its group
DODGE = 1.0            # spacing between dots of one leaf, as a share of radius / sqrt(items)
JITTER = 0.09          # share of a leaf's radius; keeps identical texts from sitting on one pixel
SEED = 7


@dataclass
class Leaf:
    group: int               # 1-based, 1 is the biggest group
    sub: int                 # 1-based inside its group; 0 when the group has no sub-groups
    centroid: np.ndarray     # (d,) unit vector
    size: int = 0
    anchor: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    radius: float = 0.1
    basis: np.ndarray = field(default_factory=lambda: np.zeros((2, 1), dtype=np.float32))   # (2, d) local axes
    scale: float = 1.0       # typical length of an item's offset along the local axes


@dataclass
class Built:
    leaves: list[Leaf]
    leaf_of: np.ndarray      # (n,) index into leaves
    sim: np.ndarray          # (n,) similarity to the leaf centre
    fit: list[Fit]
    xy: np.ndarray           # (n, 2)
    loose_below: float
    none_below: float

    @property
    def group_count(self) -> int:
        return len({leaf.group for leaf in self.leaves})


def normalize(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim == 1:
        v = v[None, :]
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _seed_centres(v: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ for cosine distance: each new centre is drawn far from the ones already picked."""
    n = len(v)
    centres = [v[int(rng.integers(n))]]
    dist = np.clip(1.0 - v @ centres[0], 0.0, None)
    for _ in range(1, k):
        weights = dist**2
        total = float(weights.sum())
        pick = int(rng.choice(n, p=weights / total)) if total > 1e-12 else int(rng.integers(n))
        centres.append(v[pick])
        dist = np.minimum(dist, np.clip(1.0 - v @ centres[-1], 0.0, None))
    return np.stack(centres)


def kmeans(v: np.ndarray, k: int, rng: np.random.Generator, *, restarts: int = 4, iterations: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means. Returns (label per row, unit centres)."""
    n = len(v)
    k = max(1, min(k, n))
    if k == 1:
        return np.zeros(n, dtype=np.int64), normalize(v.mean(axis=0))
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for _ in range(restarts):
        centres = _seed_centres(v, k, rng)
        for _ in range(iterations):
            sims = v @ centres.T
            labels = sims.argmax(axis=1)
            fresh = np.zeros_like(centres)
            np.add.at(fresh, labels, v)
            empty = np.bincount(labels, minlength=k) == 0
            if empty.any():   # hand an empty centre to the items that fit worst
                fresh[empty] = v[np.argsort(sims.max(axis=1))[: int(empty.sum())]]
            fresh = normalize(fresh)
            moved = float(np.abs(fresh - centres).max())
            centres = fresh
            if moved < 1e-5:
                break
        sims = v @ centres.T
        score = float(sims.max(axis=1).sum())
        if best is None or score > best[0] + 1e-9:
            best = (score, sims.argmax(axis=1), centres)
    assert best is not None
    return best[1], best[2]


def silhouette(v: np.ndarray, labels: np.ndarray, centres: np.ndarray) -> float:
    """Centre-based silhouette: how much closer items are to their own centre than to the next one. -1..1."""
    if len(centres) < 2:
        return 0.0
    sims = v @ centres.T
    rows = np.arange(len(v))
    own = 1.0 - sims[rows, labels]
    sims[rows, labels] = -np.inf
    other = 1.0 - sims.max(axis=1)
    return float(np.mean((other - own) / np.maximum(np.maximum(own, other), 1e-9)))


def _best_split(v: np.ndarray, candidates: list[int], rng: np.random.Generator, min_size: int = MIN_GROUP) -> tuple[float, np.ndarray, np.ndarray]:
    """Try each number of clusters and keep the one with the best silhouette, ignoring clusters too small to keep."""
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for k in candidates:
        labels, centres = kmeans(v, k, rng)
        labels, centres = _drop_small(v, labels, centres, min_size)
        if len(centres) < 2:
            continue
        score = silhouette(v, labels, centres)
        if best is None or score > best[0] + 1e-6:
            best = (score, labels, centres)
    if best is None:
        return 0.0, np.zeros(len(v), dtype=np.int64), normalize(v.mean(axis=0))
    return best


def _drop_small(v: np.ndarray, labels: np.ndarray, centres: np.ndarray, min_size: int = MIN_GROUP) -> tuple[np.ndarray, np.ndarray]:
    """Dissolve clusters below the minimum size; their items move to the nearest cluster that stays."""
    counts = np.bincount(labels, minlength=len(centres))
    keep = np.flatnonzero(counts >= min_size)
    if len(keep) == len(centres):
        return labels, centres
    if len(keep) == 0:
        return np.zeros(len(v), dtype=np.int64), normalize(v.mean(axis=0))
    centres = centres[keep]
    labels = (v @ centres.T).argmax(axis=1)
    centres = np.stack([normalize(v[labels == j].mean(axis=0))[0] if (labels == j).any() else centres[j] for j in range(len(centres))])
    return labels, centres


def _group_candidates(n: int) -> list[int]:
    top = min(MAX_GROUPS, n // max(MIN_GROUP, 4))
    return list(range(2, top + 1))


def fit_cutoffs(sims: np.ndarray) -> tuple[float, float]:
    """Similarity below which an item is a loose fit, and below which it fits no group.

    Tukey's fences on the similarities of the whole map: 1.5 and 3 inter-quartile ranges under the lower
    quartile. The spread has a floor so a map of near-identical texts does not flag half of itself.
    """
    if len(sims) == 0:
        return 0.0, 0.0
    q1, q3 = (float(x) for x in np.percentile(sims, [25, 75]))
    spread = max(q3 - q1, 0.03)
    loose = q1 - 1.5 * spread
    none = q1 - 3.0 * spread
    return loose, min(none, loose - 0.02)


def fit_label(sim: float, loose_below: float, none_below: float) -> Fit:
    return Fit.NONE if sim < none_below else Fit.LOOSE if sim < loose_below else Fit.FIT


def _classical_mds(dist: np.ndarray) -> np.ndarray:
    n = len(dist)
    if n == 1:
        return np.zeros((1, 2))
    centring = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centring @ (dist**2) @ centring
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:2]
    coords = vectors[:, order] * np.sqrt(np.clip(values[order], 0.0, None))
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((n, 1))])
    # eigenvectors have no preferred sign; fix one so the same data always gives the same picture
    for axis in range(2):
        column = coords[:, axis]
        if column[np.argmax(np.abs(column))] < 0:
            coords[:, axis] = -column
    return coords


def _pack(start: np.ndarray, radius: np.ndarray, gap: float, weight: np.ndarray) -> np.ndarray:
    """Move circles apart until none overlap, staying close to where they started and drifting to the middle."""
    count = len(start)
    if count == 1:
        return np.zeros((1, 2))
    pos = start.copy()
    need = radius[:, None] + radius[None, :] + gap
    np.fill_diagonal(need, 0.0)
    nudge = _spread(count)
    for step in range(360):
        delta = pos[:, None, :] - pos[None, :, :]
        length = np.sqrt((delta**2).sum(axis=2))
        np.fill_diagonal(length, 1.0)
        overlap = np.clip(need - length, 0.0, None)
        # two circles on the same spot have no direction to move apart in: give them a fixed one
        unit = np.where(length[:, :, None] > 1e-9, delta / np.maximum(length, 1e-9)[:, :, None], nudge[:, None, :] - nudge[None, :, :])
        pos = pos + (unit * overlap[:, :, None] * 0.5).sum(axis=1)
        if step < 300:   # the last passes only remove overlap
            middle = (pos * weight[:, None]).sum(axis=0)
            pos = pos + (start - pos) * 0.01 - (pos - middle) * 0.03
    return pos - (pos * weight[:, None]).sum(axis=0)


def _arrange(centres: np.ndarray, radius: np.ndarray, gap: float) -> np.ndarray:
    """2D positions for circles whose centres are unit vectors: similar ones near each other, none overlapping."""
    if len(centres) == 1:
        return np.zeros((1, 2))
    dist = np.sqrt(np.clip(2.0 - 2.0 * (centres @ centres.T), 0.0, None))
    pos = _classical_mds(dist.astype(np.float64))
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    area = radius**2
    return _pack(pos / extent * float(radius.sum()) * 0.9, radius, gap, area / area.sum())


def _place_centres(centres: np.ndarray, sizes: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D anchors and radii for the leaves.

    Two passes, so a group is always one patch of the map: the sub-groups of each group are packed into a
    cluster of touching circles, then the groups are packed as bigger circles around them.
    """
    radius = np.sqrt(np.maximum(sizes, 1.0))
    anchors = np.zeros((len(centres), 2))
    numbers = sorted(set(groups.tolist()))
    group_centres, group_radius = [], []
    for g in numbers:
        inside = np.flatnonzero(groups == g)
        local = _arrange(centres[inside], radius[inside], gap=-0.1 * float(radius[inside].min()))   # sub-groups touch
        anchors[inside] = local
        group_radius.append(float((np.sqrt((local**2).sum(axis=1)) + radius[inside]).max()))
        group_centres.append(normalize((centres[inside] * sizes[inside, None]).sum(axis=0))[0])
    reach = np.array(group_radius)
    spots = _arrange(np.stack(group_centres).astype(np.float64), reach, gap=0.3 * float(reach.mean()))
    for g, spot in zip(numbers, spots):
        anchors[groups == g] += spot
    return anchors, radius


def _spread(count: int) -> np.ndarray:
    angles = np.arange(count) * 2.399963229728653   # the golden angle
    return np.stack([np.cos(angles), np.sin(angles)], axis=1) * 1e-3


def _jitter(key: int | str) -> np.ndarray:
    """A small, repeatable offset inside the unit disc, so the same item always lands on the same spot."""
    digest = hashlib.blake2b(str(key).encode(), digest_size=8).digest()
    a = int.from_bytes(digest[:4], "big") / 2**32
    b = int.from_bytes(digest[4:], "big") / 2**32
    r, theta = math.sqrt(a), 2 * math.pi * b
    return np.array([r * math.cos(theta), r * math.sin(theta)])


def _soft_clip(offsets: np.ndarray) -> np.ndarray:
    """Offsets inside the unit disc stay as they are; further out they are squeezed towards 1.45."""
    length = np.sqrt((offsets**2).sum(axis=-1, keepdims=True))
    squeezed = np.where(length > 1.0, 1.0 + 0.45 * np.tanh((length - 1.0) / 0.9), length)
    return offsets * squeezed / np.maximum(length, 1e-9)


def place(leaf: Leaf, vector: np.ndarray, key: int | str) -> tuple[float, float]:
    """Where one item sits on the map: its leaf's anchor, plus its offset along the leaf's local axes."""
    offset = (leaf.basis @ (vector - leaf.centroid)) / max(leaf.scale, 1e-9)
    offset = _soft_clip(offset[None, :])[0] * 0.82 + _jitter(key) * JITTER
    xy = leaf.anchor + leaf.radius * offset
    return float(xy[0]), float(xy[1])


def _dodge(points: np.ndarray, spacing: float, iterations: int = 60) -> np.ndarray:
    """Nudge dots that sit on top of each other until they are about `spacing` apart.

    Many callers say the same thing word for word; without this a hundred of them would look like one dot.
    After it they form a patch whose area shows how many there are.
    """
    count = len(points)
    if count < 2 or count > 1500 or spacing <= 0:
        return points
    pos = points.astype(np.float64).copy()
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta**2).sum(axis=2))
        np.fill_diagonal(dist, spacing)
        overlap = np.clip(spacing - dist, 0.0, None)
        if float(overlap.max()) < spacing * 0.08:
            break
        step = (delta / np.maximum(dist, 1e-9)[:, :, None] * overlap[:, :, None]).sum(axis=1) * 0.35
        length = np.sqrt((step**2).sum(axis=1, keepdims=True))
        pos += step * np.minimum(1.0, spacing / np.maximum(length, 1e-12))   # never more than one spacing per pass
    return pos.astype(points.dtype)


def _local_axes(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """The two directions in which a leaf's items differ most, and the typical length of an offset along them."""
    dim = residuals.shape[1]
    if len(residuals) < 3 or float(np.abs(residuals).max()) < 1e-6:
        basis = np.zeros((2, dim), dtype=np.float32)
        return basis, 1.0
    _, _, vt = np.linalg.svd(residuals.astype(np.float64), full_matrices=False)
    basis = np.zeros((2, dim))
    basis[: min(2, len(vt))] = vt[:2]
    for axis in range(2):   # fixed sign, as in the centre layout
        row = basis[axis]
        if row[np.argmax(np.abs(row))] < 0:
            basis[axis] = -row
    lengths = np.sqrt(((residuals @ basis.T) ** 2).sum(axis=1))
    scale = float(np.percentile(lengths, 90))
    return basis.astype(np.float32), scale if scale > 1e-6 else 1.0


def nearest_leaf(leaves: list[Leaf], vector: np.ndarray) -> tuple[int, float]:
    sims = np.stack([leaf.centroid for leaf in leaves]) @ vector
    best = int(sims.argmax())
    return best, float(sims[best])


def build(vectors: np.ndarray, keys: Sequence[int | str] | None = None, *, seed: int = SEED, groups: int | None = None) -> Built:
    """Cluster `vectors` (n, d) into groups and sub-groups and lay them out. `keys` (item ids) fix the jitter.
    `groups` asks for that many groups instead of the number with the best silhouette (small ones still dissolve)."""
    v = normalize(vectors)
    n = len(v)
    keys = list(keys) if keys is not None else list(range(n))
    rng = np.random.default_rng(seed)

    if n < 2 * MIN_GROUP or not _group_candidates(n):
        labels, centres = np.zeros(n, dtype=np.int64), normalize(v.mean(axis=0))
    else:
        _, labels, centres = _best_split(v, [groups] if groups else _group_candidates(n), rng)
    order = np.argsort(-np.bincount(labels, minlength=len(centres)), kind="stable")   # biggest group first

    leaves: list[Leaf] = []
    leaf_of = np.zeros(n, dtype=np.int64)
    for number, g in enumerate(order, start=1):
        members = np.flatnonzero(labels == g)
        sub_labels, sub_centres = np.zeros(len(members), dtype=np.int64), centres[g : g + 1]
        if len(members) >= MIN_SPLIT:
            top = min(MAX_SUBS, len(members) // max(MIN_GROUP, 4))
            smallest = max(MIN_GROUP, math.ceil(len(members) * MIN_SUB_SHARE))   # no sub-group of three inside a group of two hundred
            score, cand_labels, cand_centres = _best_split(v[members], list(range(2, top + 1)), rng, smallest)
            if len(cand_centres) >= 2 and score >= SPLIT_GAIN:
                sub_labels, sub_centres = cand_labels, cand_centres
        sub_order = np.argsort(-np.bincount(sub_labels, minlength=len(sub_centres)), kind="stable")
        for sub_number, s in enumerate(sub_order, start=1):
            inside = members[sub_labels == s]
            leaf_of[inside] = len(leaves)
            leaves.append(Leaf(group=number, sub=sub_number if len(sub_centres) > 1 else 0, centroid=sub_centres[s].astype(np.float32), size=len(inside)))

    centre_matrix = np.stack([leaf.centroid for leaf in leaves])
    sim = (v * centre_matrix[leaf_of]).sum(axis=1)
    loose_below, none_below = fit_cutoffs(sim)
    fit = [fit_label(float(s), loose_below, none_below) for s in sim]

    # layout, scaled so the whole map fits a box about two units wide
    anchors, radii = _place_centres(centre_matrix.astype(np.float64), np.array([leaf.size for leaf in leaves], dtype=np.float64), np.array([leaf.group for leaf in leaves]))
    low = (anchors - radii[:, None] * 1.5).min(axis=0)
    high = (anchors + radii[:, None] * 1.5).max(axis=0)
    middle, span = (low + high) / 2, float((high - low).max()) or 1.0
    xy = np.zeros((n, 2), dtype=np.float32)
    for index, leaf in enumerate(leaves):
        inside = np.flatnonzero(leaf_of == index)
        leaf.anchor = ((anchors[index] - middle) / span * 2.0).astype(np.float32)
        leaf.radius = float(radii[index] / span * 2.0)
        leaf.basis, leaf.scale = _local_axes(v[inside] - leaf.centroid)
        for i in inside:
            xy[i] = place(leaf, v[i], keys[i])
        xy[inside] = _dodge(xy[inside], DODGE * leaf.radius / math.sqrt(len(inside)))
    return Built(leaves=leaves, leaf_of=leaf_of, sim=sim.astype(np.float32), fit=fit, xy=xy, loose_below=loose_below, none_below=none_below)


def colour_slots(built: Built, slots: int = 8) -> dict[int, int]:
    """Which of the page's colours each group wears: {group number: slot}.

    The first `slots` groups take the colours in order. A later group shares the colour of the group that
    sits furthest from it on the map, so two groups of one colour are never neighbours.
    """
    spots: dict[int, np.ndarray] = {}
    for g in sorted({leaf.group for leaf in built.leaves}):
        inside = [leaf for leaf in built.leaves if leaf.group == g]
        weight = np.array([leaf.size for leaf in inside], dtype=np.float64)
        spots[g] = (np.stack([leaf.anchor for leaf in inside]) * weight[:, None]).sum(axis=0) / max(weight.sum(), 1.0)
    out: dict[int, int] = {}
    for g in spots:
        if len(out) < slots:
            out[g] = len(out)
            continue
        nearest = {slot: min(float(np.linalg.norm(spots[g] - spots[o])) for o, s in out.items() if s == slot) for slot in range(slots)}
        out[g] = max(nearest, key=lambda slot: (nearest[slot], -slot))
    return out

_STOP = frozenset(
    """a about above after again all also am an and any are aren as at be because been before being below between both but by
    can cannot could did didn do does doesn doing don down during each few for from further had hadn has hasn have haven having
    he her here hers herself him himself his how i if in into is isn it its itself just let ll me more most my myself no nor
    not now of off on once only or other our ours ourselves out over own re s same she should shouldn so some such t than that
    the their theirs them themselves then there these they this those through to too under until up ve very was wasn we were
    weren what when where which while who whom why will with won would wouldn you your yours yourself yourselves
    hi hello hey please thanks thank okay ok yes yeah sure well like want wanted need needed needs would could get got getting
    help know think going go really actually right calling called call see tell make made im ive id dont cant wanna gonna
    something anything someone there's one today yesterday tomorrow also still much many way lot bit kind sort thing things""".split()
)


def _tokens(text: str) -> list[str]:
    out, word = [], []
    for ch in text.lower():
        if ch.isalpha():
            word.append(ch)
        elif word:
            out.append("".join(word))
            word = []
    if word:
        out.append("".join(word))
    return [w for w in out if len(w) > 2 and w not in _STOP]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def keywords(groups: list[list[str]], top: int = 3) -> list[list[str]]:
    """For each group of texts, the words that are common inside it and rare in the other groups (class-based TF-IDF).

    A word counts once per text. In a group of four or more, a word seen in a single text is never a keyword,
    so one caller's name cannot label a group; such a group may end up with fewer than `top` words.
    """
    counts: list[dict[str, int]] = []
    shown: dict[str, dict[str, int]] = {}
    for texts in groups:
        tally: dict[str, int] = {}
        for text in texts:
            for word in set(_tokens(text)):
                stem = _stem(word)
                tally[stem] = tally.get(stem, 0) + 1
                forms = shown.setdefault(stem, {})
                forms[word] = forms.get(word, 0) + 1
        counts.append(tally)
    total_groups = max(len(groups), 1)
    in_groups: dict[str, int] = {}
    for tally in counts:
        for stem in tally:
            in_groups[stem] = in_groups.get(stem, 0) + 1
    out = []
    for texts, tally in zip(groups, counts):
        size = max(len(texts), 1)
        floor = max(2, math.ceil(size * 0.15)) if size >= 4 else 1
        scored = [((count / size) * math.log(1.0 + total_groups / in_groups[stem]), stem) for stem, count in tally.items() if count >= floor]
        best = [stem for _, stem in sorted(scored, key=lambda item: (-item[0], item[1]))[:top]]
        out.append([max(shown[stem].items(), key=lambda kv: (kv[1], -len(kv[0]), kv[0]))[0] for stem in best])
    return out
