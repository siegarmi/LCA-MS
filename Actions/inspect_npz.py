"""Open and inspect the sample-result .npz files (one file per scenario).

Layout assumed (as written by LCA.save_sample_results):
    meta                 JSON string: {"methods": [...], "products": [{"name", "categories", "protein", ...}, ...]}
    samples_k            (n_samples, n_categories, n_impacts) for product k
    baseline_exchanges_k / baseline_terms_k   baseline contributions of product k (optional)

Usage
-----
    from inspect_npz import list_products, find_product, inspect_product

    list_products("results_baseline.npz")                    # all products
    list_products("results_baseline.npz", "tofu")            # name contains 'tofu' (case-insensitive)
    find_product("results_baseline.npz", r"number 17,", regex=True)
    res = inspect_product("results_baseline.npz", "tofu")    # first match, prints summary
    res = inspect_product("results_baseline.npz", 17)        # by index k
    res["samples"]    # DataFrame: one row per sample, columns = impacts (category 'Overall' by default)
    res["summary"]    # DataFrame: baseline-free statistics per impact (median, p5, p95, rel_spread, cv)
"""
import json
import re

import numpy as np
import pandas as pd


def _load_meta(npz):
    raw = npz["meta"]
    raw = raw.item() if getattr(raw, "shape", None) == () else raw.tolist()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw) if isinstance(raw, str) else raw


def _method_labels(methods):
    return [" | ".join(map(str, m)) if isinstance(m, (list, tuple)) else str(m) for m in methods]


def _products(meta):
    """meta["products"] may be a list or a dict keyed by k; return [(k, info), ...] sorted by k."""
    prods = meta["products"]
    items = prods.items() if isinstance(prods, dict) else enumerate(prods)
    out = [(int(k), info) for k, info in items]
    return sorted(out, key=lambda t: t[0])


def _number(name):
    m = re.search(r", number (\d+),", name)
    return int(m.group(1)) if m else None


def list_products(path, query=None, regex=False):
    """DataFrame of products (index k = array suffix). `query` filters by name (substring or regex)."""
    with np.load(path, allow_pickle=False) as z:
        meta = _load_meta(z)
    rows = [{"k": k, "number": _number(p["name"]), "id": p.get("id"), "name": p["name"],
             "protein": p.get("protein")} for k, p in _products(meta)]
    df = pd.DataFrame(rows)
    if query is not None:
        mask = df["name"].str.contains(query, case=False, regex=regex)
        df = df[mask]
    return df.reset_index(drop=True)


def find_product(path, query, regex=False):
    """Alias of list_products with a required query."""
    return list_products(path, query, regex)


def inspect_product(path, product, category="Overall", show=True):
    """
    Inspect one product. `product` is the index k (int) or a name query (first match is used;
    a note is printed if several match). Returns a dict with meta, samples, summary, baseline.
    """
    with np.load(path, allow_pickle=False) as z:
        meta = _load_meta(z)
        if isinstance(product, (int, np.integer)):
            k = int(product)
        else:
            hits = list_products(path, product)
            if hits.empty:
                raise KeyError(f"No product name contains {product!r}")
            if len(hits) > 1 and show:
                print(f"{len(hits)} matches, using k={hits.k[0]}; others: {hits.k[1:].tolist()[:10]}")
            k = int(hits.k[0])
        info = dict(_products(meta))[k]
        samples = z[f"samples_{k}"]
        baseline = next((z[key] for key in (f"baseline_exchanges_{k}", f"baseline_terms_{k}") if key in z.files), None)

    cats = list(info["categories"])
    imps = _method_labels(meta["methods"])
    if category not in cats:
        raise KeyError(f"Category {category!r} not in {cats}")
    c = cats.index(category)
    df = pd.DataFrame(samples[:, c, :], columns=imps)

    q = df.quantile([0.05, 0.5, 0.95])
    med = q.loc[0.5]
    summary = pd.DataFrame({
        "median": med, "p5": q.loc[0.05], "p95": q.loc[0.95],
        "rel_spread": (q.loc[0.95] - q.loc[0.05]) / med.abs(),
        "cv": df.std(ddof=1) / df.mean().abs(),
    })

    if show:
        print(f"k={k}  {info['name']}")
        print(f"protein: {info.get('protein')}   samples: {samples.shape[0]}   array shape: {samples.shape}")
        print(f"categories: {cats}")
        print(f"baseline array: {'none' if baseline is None else baseline.shape}")
        with pd.option_context("display.width", 200, "display.max_colwidth", 60):
            print(f"\nSummary ({category}):")
            print(summary.round(4))
    return {"k": k, "meta": info, "methods": imps, "categories": cats,
            "samples": df, "summary": summary, "baseline": baseline, "raw_samples": samples}
