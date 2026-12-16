"""Acquisition strategies: rank pool images and pick the next k to reveal.

Contract, shared by every strategy including round 0 (L0 selection):

  strategy(pool, k, rng, ctx) -> [{"image_id": int, "score": float | None}, ...]
      pool  sorted ids of unlabelled images (never their annotations)
      k     number of images to select, 1 <= k <= len(pool)
      rng   numpy Generator for this round only
      ctx   {"round": int, "pool_predictions": Path | None, "p_predictions": Path | None,
            "params": dict}; pool_predictions holds M's permissive detection records on `pool`
            from the previous round (None at round 0); p_predictions holds the few-shot
            detector P's static predictions (al.p_cache, D47; records may cover images outside
            `pool`); params are the strategy's settings from its config block (al.initial or
            al.acquisition, without strategy/size)
  Returns exactly k distinct pool ids in selection order (best first).
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from odal.evaluate import match_boxes


def predictions(ctx: dict, name: str) -> Path:
    """The records a model-based strategy reads: M's (params source: m, the default) or P's."""
    source = ctx["params"].get("source", "m")
    if source not in ("m", "p"):
        raise RuntimeError(f"{name}: source must be m or p, got {source!r}")
    path = ctx["pool_predictions" if source == "m" else "p_predictions"]
    if path is None:
        raise RuntimeError(
            f"{name} needs {'M' if source == 'm' else 'P'}'s predictions: none at round 0"
            " (M) or without al.p_cache (P)"
        )
    return path


def random(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    return [{"image_id": pool[i], "score": None} for i in rng.choice(len(pool), k, replace=False)]


def replay(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """Re-issue another AL run's selection for this round (D42): same L_r, different training.

    params["run"] is that run's directory. select() checks the ids against this run's pool, so a
    replay fails as soon as the labelled histories differ. rng and predictions are unused.
    """
    path = Path(ctx["params"]["run"]) / "rounds" / f"r{ctx['round']:02d}" / "selected.json"
    chosen = json.loads(path.read_text())["selected"]
    if len(chosen) != k:
        raise RuntimeError(f"{path} selected {len(chosen)} images; this round needs {k}")
    return chosen


def cus(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """Certainty-uncertainty sampling (docs/certainty_uncertainty_acquisition.md, v0.2; D43, D49).

    Over detections with score >= params["conf"] (one class per box: of records with identical
    boxes, as RT-DETR can emit, only the top-scoring one is kept), with p = detection score:
      S_cert(i, c) = min over image i's class-c boxes of p      (per class; absent class: no score)
      S_unc(i)     = mean over image i's boxes of h(p),  h(p) = -p log2 p - (1-p) log2 (1-p)
      S_unc(i, c)  = mean over image i's class-c boxes of h(p)
    floor(params["alpha"] * k) images are filled round-robin over the predicted classes (ascending
    category id), each taking its highest S_cert image not yet selected; the rest take the highest
    S_unc (params["uncertainty"]: "image", v0.1, the default) or are filled round-robin over the
    classes by S_unc(i, c) ("class", v0.2). A part short of candidates passes its share to the
    other, and seeded random images from the remaining pool (including images without retained
    detections) fill any gap. Ties are broken by image id. Each pick records its reason
    (certainty, uncertainty or fill), class and scores.
    """
    p = ctx["params"]
    level = p.get("uncertainty", "image")
    if level not in ("image", "class"):
        raise RuntimeError(f"cus: uncertainty must be image or class, got {level!r}")
    in_pool = set(pool)
    boxes: dict[int, dict[tuple, dict]] = defaultdict(dict)
    for r in json.loads(predictions(ctx, "cus").read_text()):
        if r["image_id"] in in_pool and r["score"] >= p["conf"]:
            key = tuple(r["bbox"])
            kept = boxes[r["image_id"]].get(key)
            if kept is None or (-r["score"], r["category_id"]) < (
                -kept["score"],
                kept["category_id"],
            ):
                boxes[r["image_id"]][key] = r
    cert: dict[int, dict[int, float]] = defaultdict(dict)  # class -> image -> S_cert
    h_cls: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    unc, n_dets = {}, {}
    for image_id, kept in boxes.items():
        scores = np.array([r["score"] for r in kept.values()])
        q = 1 - scores
        h = -scores * np.log2(scores, where=scores > 0, out=np.zeros_like(scores)) - q * np.log2(
            q, where=q > 0, out=np.zeros_like(q)
        )
        unc[image_id], n_dets[image_id] = float(h.mean()), len(scores)
        for r, h_r in zip(kept.values(), h):
            c = cert[r["category_id"]]
            c[image_id] = min(c.get(image_id, 1.0), r["score"])
            h_cls[r["category_id"]][image_id].append(h_r)
    unc_cls = {c: {i: float(np.mean(v)) for i, v in s.items()} for c, s in h_cls.items()}
    by_unc = sorted(unc, key=lambda i: (-unc[i], i))
    chosen: dict[int, dict] = {}

    def pick(image_id: int, reason: str, cls: int | None = None) -> None:
        score = {
            "certainty": cert[cls][image_id] if cls is not None else None,
            "uncertainty": unc_cls[cls][image_id] if cls is not None else unc.get(image_id),
            "fill": None,
        }[reason]
        chosen[image_id] = {
            "image_id": image_id,
            "score": score,
            "reason": reason,
            "class": cls,
            "s_unc": unc.get(image_id),
            "n_dets": n_dets.get(image_id, 0),
        }

    def round_robin(by_class: dict, budget: int, reason: str) -> None:
        heads = {c: iter(sorted(s, key=lambda i: (-s[i], i))) for c, s in sorted(by_class.items())}
        while heads and len(chosen) < budget:
            for c in list(heads):
                image_id = next((i for i in heads[c] if i not in chosen), None)
                if image_id is None:
                    del heads[c]
                elif len(chosen) < budget:
                    pick(image_id, reason, c)

    def certainty(budget: int) -> None:
        round_robin(cert, budget, "certainty")

    def uncertainty(budget: int) -> None:
        if level == "class":
            round_robin(unc_cls, budget, "uncertainty")
            return
        for image_id in by_unc:
            if len(chosen) >= budget:
                break
            if image_id not in chosen:
                pick(image_id, "uncertainty")

    certainty(int(p["alpha"] * k))
    uncertainty(k)
    certainty(k)  # uncertainty candidates ran out: certainty takes the rest
    rest = [i for i in pool if i not in chosen]
    for i in rng.permutation(len(rest))[: k - len(chosen)]:
        pick(rest[i], "fill")
    return list(chosen.values())


def daal(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """Dual Ambiguity AL (Phan et al., MEDES 2025, Eqs. 1-7), as in the paper (D34, D35).

    Per image, over its M_i detections with score >= params["conf"], o_j = detection score and
    p1 >= p2 = the box's two highest class scores:
      S_epis = mean_j(1 - (p1 - p2))
      S_alea = beta * (1 - mean_j o_j) + (1 - beta) * (2 / (1 + exp(-k * var_j o_j)) - 1)
      S      = alpha * S_epis + (1 - alpha) * S_alea
    An image without such detections gets S = 1 (maximal; the paper leaves M_i = 0 undefined).
    Top-k by S, ties broken by image id; rng is unused. Records without class_scores (P's) allow
    only alpha = 0, stated in the config: S = S_alea (s_epis is then not computed).
    """
    p = ctx["params"]
    path = predictions(ctx, "daal")
    dets = defaultdict(list)
    for r in json.loads(path.read_text()):
        if r["score"] >= p["conf"]:
            if p["alpha"] and "class_scores" not in r:
                raise RuntimeError(f"daal with alpha > 0 needs class_scores in {path}")
            dets[r["image_id"]].append(r)
    scored = []
    for image_id in pool:
        rows = dets[image_id]
        if not rows:
            scored.append({"image_id": image_id, "score": 1.0, "s_epis": None, "s_alea": None})
            continue
        o = np.array([r["score"] for r in rows])
        s_epis = None
        if p["alpha"]:
            top2 = np.sort([r["class_scores"] for r in rows], axis=1)[:, -2:]
            s_epis = float(np.mean(1 - (top2[:, 1] - top2[:, 0])))
        s_disp = 2 / (1 + np.exp(-p["k"] * np.var(o))) - 1
        s_alea = float(p["beta"] * (1 - o.mean()) + (1 - p["beta"]) * s_disp)
        score = (p["alpha"] * s_epis if p["alpha"] else 0.0) + (1 - p["alpha"]) * s_alea
        scored.append({"image_id": image_id, "score": score, "s_epis": s_epis, "s_alea": s_alea})
    scored.sort(key=lambda c: (-c["score"], c["image_id"]))
    return [{**c, "n_dets": len(dets[c["image_id"]])} for c in scored[:k]]


def split(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """Share each round's k images between P and M (docs/P_Integration_Plan.md section 3).

    params["p_share"] maps round -> share of the round's images chosen by the strategy in
    params["p"]; a round uses the latest key at or below it. floor(share * k) images come from
    the P part, then the M part (params["m"]) picks the rest from the remaining pool. Each part
    is a strategy block ({strategy, ...settings}); each pick records its part.
    """
    p = ctx["params"]
    share = p["p_share"][max(r for r in p["p_share"] if r <= ctx["round"])]
    n_p = int(share * k)
    chosen: list[dict] = []
    for part, n in (("p", n_p), ("m", k - n_p)):
        if n:
            picks = select_block(p[part], rest_of(pool, chosen), n, rng, ctx)
            chosen += [c | {"part": part} for c in picks]
    return chosen


def unmatched_p(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """Images where P sees objects M does not (docs/P_Integration_Plan.md, step 6; D49).

    Score = number of P's boxes with score >= P's val F1-optimal threshold (its cache's
    metrics_val.json) left unmatched by M's boxes with score >= M's (the previous round's
    metrics_val.json), matched one-to-one at IoU 0.5 ignoring class (odal.evaluate.match_boxes).
    Top k with score > 0, ties broken by image id; if fewer, the strategy block params["then"]
    picks the rest from the remaining pool (picks marked fallback), never random filling.
    """
    if ctx["pool_predictions"] is None or ctx["p_predictions"] is None:
        raise RuntimeError("unmatched_p needs M's pool predictions (round >= 1) and al.p_cache")
    in_pool = set(pool)
    boxes = {}
    for src in ("pool_predictions", "p_predictions"):
        path = ctx[src]
        thr = json.loads((path.parent / "metrics_val.json").read_text())["conf_threshold"]
        boxes[src] = defaultdict(list)
        for r in json.loads(path.read_text()):
            if r["image_id"] in in_pool and r["score"] >= thr:
                boxes[src][r["image_id"]].append(r)
    scored = []
    for i in pool:
        m_i, p_i = boxes["pool_predictions"][i], boxes["p_predictions"][i]
        n = len(p_i) - len(match_boxes(m_i, p_i))
        if n:
            scored.append(
                {
                    "image_id": i,
                    "score": n,
                    "reason": "unmatched_p",
                    "n_p": len(p_i),
                    "n_m": len(m_i),
                }
            )
    scored.sort(key=lambda c: (-c["score"], c["image_id"]))
    chosen = scored[:k]
    if len(chosen) < k:
        then = ctx["params"]["then"]
        picks = select_block(then, rest_of(pool, chosen), k - len(chosen), rng, ctx)
        chosen += [c | {"fallback": True} for c in picks]
    return chosen


def typiclust(pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """TypiClust (Hacohen et al., ICML 2022) for L0 (D52), as in the authors' code.

    k-means of the pool's L2-normalised image embeddings into k clusters; then k times, take the
    cluster with the fewest picks so far (ties: the larger, then the lower index) among clusters
    of at least 5 images, and pick its most typical unpicked image: typicality = 1 / mean
    Euclidean distance to its min(20, size - 1) nearest neighbours in the cluster.
    params["features"] is a feature cache from odal-features (D51) covering the pool. Labelled
    images are not considered, so the strategy is for round 0 only. score = typicality.
    """
    if ctx["round"] != 0:
        raise RuntimeError("typiclust selects L0 only (D52): it does not see labelled images")
    cache = Path(ctx["params"]["features"])
    if not (cache / "provenance.json").exists():
        raise RuntimeError(f"typiclust: {cache} is not a complete feature cache")
    row = {i: n for n, i in enumerate(json.loads((cache / "image_ids.json").read_text()))}
    if missing := [i for i in pool if i not in row]:
        raise RuntimeError(f"typiclust: {len(missing)} pool images have no features in {cache}")
    X = np.load(cache / "features.npy")[[row[i] for i in pool]].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    labels = KMeans(k, n_init=10, random_state=int(rng.integers(2**31))).fit_predict(X)
    sizes = np.bincount(labels, minlength=k)
    picks = np.zeros(k, int)
    typical = {}
    for c in np.where(sizes >= 5)[0]:
        members = np.where(labels == c)[0]
        n = min(20, len(members) - 1) + 1  # +1: each point is its own nearest neighbour
        d, _ = NearestNeighbors(n_neighbors=n).fit(X[members]).kneighbors(X[members])
        typ = 1 / (d[:, 1:].mean(1) + 1e-8)
        typical[c] = [(float(typ[j]), int(members[j])) for j in np.lexsort((members, -typ))]
    chosen = []
    while len(chosen) < k:
        c = min(typical, key=lambda c: (picks[c], -sizes[c], c))
        t, j = typical[c].pop(0)
        chosen.append(
            {"image_id": pool[j], "score": t, "cluster": int(c), "cluster_size": int(sizes[c])}
        )
        picks[c] += 1
        if not typical[c]:
            del typical[c]
    return chosen


STRATEGIES = {
    "random": random,
    "daal": daal,
    "replay": replay,
    "cus": cus,
    "split": split,
    "unmatched_p": unmatched_p,
    "typiclust": typiclust,
}


def rest_of(pool: list[int], chosen: list[dict]) -> list[int]:
    """The pool without the images already chosen, in pool order."""
    taken = {c["image_id"] for c in chosen}
    return [i for i in pool if i not in taken]


def select_block(
    block: dict, pool: list[int], k: int, rng: np.random.Generator, ctx: dict
) -> list[dict]:
    """Run a nested strategy block ({strategy, ...settings}, as in split and unmatched_p's then)."""
    params = {key: v for key, v in block.items() if key != "strategy"}
    return select(block["strategy"], pool, k, rng, {**ctx, "params": params})


def select(name: str, pool: list[int], k: int, rng: np.random.Generator, ctx: dict) -> list[dict]:
    """Run strategy `name` and check its output against the contract."""
    chosen = STRATEGIES[name](pool, k, rng, ctx)
    ids = [int(c["image_id"]) for c in chosen]
    if len(ids) != k or len(set(ids)) != k or not set(ids) <= set(pool):
        raise RuntimeError(f"Strategy {name!r} must return {k} distinct pool ids, got {ids[:10]}")
    return [{**c, "image_id": i} for c, i in zip(chosen, ids)]
