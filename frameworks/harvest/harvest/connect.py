"""Structure from unlabelled text: groups of similar items, what to label first, and
labels spread from the few answers given. Needs scikit-learn (`pip install .[factory]`).

Nothing here is told how many groups exist. Items that belong to no group stay out
(group -1) instead of being forced into the nearest one.
"""

from __future__ import annotations

import re
from collections import Counter

try:
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_union
    from sklearn.preprocessing import normalize
    from sklearn.semi_supervised import LabelSpreading
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise SystemExit(f"harvest factory needs scikit-learn 1.3+: pip install 'harvest-sessions[factory]' ({exc})")

SAMPLE = 100_000  # every pair is compared; larger sets are grouped on a sample and the rest assigned
NEIGHBOURS = 32  # of each item, among which its group is looked for
NEAR = 0.7  # cosine to a group's centre below which a new item belongs to no known group

ERROR_LINE = re.compile(
    r"error|fail|denied|blocked|unexpected|not found|no such|cannot|can.t|invalid|missing|refused|"
    r"timed? ?out|exception|not connected|unknown|must|required", re.I)
STATUS_LINE = re.compile(r"^(?:Exit code:? -?\d+|Process exited with code -?\d+)$")


def signature(error: str) -> str:
    """An error message without the parts that differ between two occurrences of one cause."""
    text = re.sub(r"</?tool_use_error>", "", error)
    lines = [s for line in text.splitlines() if (s := line.strip()) and not STATUS_LINE.match(s)]
    picked = [s for s in lines if ERROR_LINE.search(s)][:3] or lines[:2] + lines[2:][-1:]
    text = " ".join(dict.fromkeys(s[:300] for s in picked))
    text = re.sub(r"\b[0-9a-f]{8}-[0-9a-f-]{27}\b|\b(?=[a-f]*\d)[0-9a-f]{7,40}\b", "ID", text)
    text = re.sub(r"(?:[A-Za-z]:)?(?:[\\/]+[\w.@~+\-]+){2,}[\\/]*", "PATH", text)
    return re.sub(r"\s+", " ", re.sub(r"\d+", "N", text)).strip() or "(failed without a message)"


class Space:
    """A text collection as unit vectors, so a dot product is a similarity."""

    def __init__(self, texts: list[str]):
        words = dict(sublinear_tf=True, ngram_range=(1, 2), token_pattern=r"\w{2,}|[`'\"|&;]+")
        chars = dict(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5))
        self.features = make_union(TfidfVectorizer(**words), TfidfVectorizer(**chars, max_features=60_000))
        matrix = self.features.fit_transform(texts)
        dims = min(128, min(matrix.shape) - 1)
        self.svd = TruncatedSVD(dims, random_state=0) if dims >= 2 else None
        self.vectors = self._project(matrix, fit=True)

    def _project(self, matrix, fit=False):
        if self.svd is None:
            return normalize(matrix).toarray()
        return normalize(self.svd.fit_transform(matrix) if fit else self.svd.transform(matrix))

    def embed(self, texts: list[str]):
        return self._project(self.features.transform(texts))


def dense_groups(vectors, size: int):
    """HDBSCAN over unit vectors: the group of each, or -1. Its own search uses one core and visits every pair in turn.
    Here all cores find each item's nearest neighbours, and only those links are followed."""
    points = np.asarray(vectors, np.float32)
    n = len(points)
    k, step = min(NEIGHBOURS, n - 1), max(1, 2**26 // n)
    near, alike = np.empty((n, k), np.int32), np.empty((n, k), np.float32)
    for a in range(0, n, step):
        row = points[a:a + step] @ points.T
        row[np.arange(len(row)), np.arange(a, a + len(row))] = -2  # not its own neighbour
        near[a:a + step] = np.argpartition(-row, k - 1, axis=1)[:, :k]
        alike[a:a + step] = np.take_along_axis(row, near[a:a + step], 1)
    # A zero would mean "no link" in a sparse matrix.
    apart = np.sqrt(np.maximum(2 - 2 * alike, 1e-12)).astype(np.float64)
    links = sparse.csr_matrix((apart.ravel(), (np.repeat(np.arange(n), k), near.ravel())), (n, n))
    links = links.maximum(links.T).tolil()
    # Islands are joined by links as long as any can be, which never hold a group together.
    _, island = connected_components(links, directed=False)
    first = np.unique(island, return_index=True)[1]
    for i in first[1:]:
        links[first[0], i] = links[i, first[0]] = 2.0
    # With distances given, an item is not counted as its own nearest neighbour, so 1 here is 2 over vectors.
    return HDBSCAN(min_cluster_size=size, min_samples=1, metric="precomputed", copy=True).fit_predict(links.tocsr())


class Groups:
    """Groups over texts; `of[i]` is the group of texts[i], or -1."""

    def __init__(self, texts: list[str], min_size: int = 5):
        counts = Counter(texts)
        self.unique = list(counts)
        weight = np.array([counts[t] for t in self.unique])
        if len(self.unique) >= 3:
            self.space = Space(self.unique)
            vectors = self.space.vectors
            labels = self._cluster(vectors, min_size)
        else:
            self.space, vectors, labels = None, None, np.full(len(self.unique), -1)
        # One message repeated many times is a group of its own, though it is one point.
        for i in np.flatnonzero((labels < 0) & (weight >= min_size)):
            labels[i] = labels.max() + 1
        # Groups that are frequent only as distinct one-offs still count by occurrences.
        for g in range(labels.max() + 1):
            if weight[labels == g].sum() < min_size:
                labels[labels == g] = -1
        _, dense = np.unique(labels[labels >= 0], return_inverse=True)
        labels[labels >= 0] = dense
        self.count = int(labels.max()) + 1 if len(labels) else 0
        self.lookup = dict(zip(self.unique, labels.tolist()))
        self.of = [self.lookup[t] for t in texts]
        if self.space is not None and self.count:
            self.centres = normalize(np.vstack([vectors[labels == g].mean(0) for g in range(self.count)]))

    @staticmethod
    def _cluster(vectors, min_size: int):
        n = len(vectors)
        size = max(2, min(min_size, n // 2))
        if n <= SAMPLE:
            return dense_groups(vectors, size)
        chosen = np.random.default_rng(0).choice(n, SAMPLE, replace=False)
        sampled = dense_groups(vectors[chosen], size)
        if sampled.max() < 0:
            return np.full(n, -1)
        centres = normalize(np.vstack([vectors[chosen][sampled == g].mean(0) for g in range(sampled.max() + 1)]))
        near = vectors @ centres.T
        labels = np.where(near.max(1) >= NEAR, near.argmax(1), -1)
        labels[chosen] = sampled
        return labels

    def assign(self, texts: list[str]) -> list[int]:
        """The group of each unseen text: an exact match, else a close enough centre, else -1."""
        out = [self.lookup.get(t) for t in texts]
        todo = [i for i, g in enumerate(out) if g is None]
        if todo and self.space is not None and self.count:
            near = self.space.embed([texts[i] for i in todo]) @ self.centres.T
            for i, row in zip(todo, near):
                out[i] = int(row.argmax()) if row.max() >= NEAR else -1
        return [-1 if g is None else g for g in out]


def typical(space: Space, n: int, skip: set[int] = frozenset()) -> list[int]:
    """The `n` most useful items to label: one typical item from each of `n` regions."""
    pool = np.array([i for i in range(len(space.vectors)) if i not in skip])
    if len(pool) <= n:
        return pool.tolist()
    vectors = space.vectors[pool]
    distance = KMeans(n, n_init=1, random_state=0).fit(vectors).transform(vectors)
    region = distance.argmin(1)
    size = np.bincount(region, minlength=n)
    order = sorted((r for r in range(n) if size[r]), key=lambda r: -size[r])  # largest regions first
    return [int(pool[np.where(region == r, distance[:, r], np.inf).argmin()]) for r in order]


def spread(space: Space, known: dict[int, str]) -> tuple[list[str], list[float]]:
    """A label and a confidence for every item, carried from `known` along similarity."""
    names = sorted(set(known.values()))
    if len(names) < 2:
        raise ValueError("spreading labels needs answers for at least two different labels")
    code = {name: i for i, name in enumerate(names)}
    y = np.full(len(space.vectors), -1)
    for i, name in known.items():
        y[i] = code[name]
    model = LabelSpreading(kernel="knn", n_neighbors=min(10, len(y) - 1), alpha=0.3, max_iter=50)
    model.fit(space.vectors, y)
    probs = np.nan_to_num(model.label_distributions_)
    # Labelled neighbours say how much an item can be trusted; an item reached by nobody scores 0.
    top = probs.argmax(1)
    confidence = probs[np.arange(len(y)), top]
    for i, name in known.items():
        top[i], confidence[i] = code[name], 1.0
    return [names[i] for i in top], confidence.round(4).tolist()


def nearest(texts: list[str], query: str, k: int) -> list[tuple[float, int]]:
    """(similarity, index) of the texts most like the query."""
    space = Space(texts)
    near = space.vectors @ space.embed([query])[0]
    return [(round(float(near[i]), 3), int(i)) for i in np.argsort(-near)[:k] if near[i] > 0.05]
