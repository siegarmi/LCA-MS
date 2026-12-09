"""
Screening of uncertainty frames (output of FormulationUncertainty.run()) for suspicious behaviour.

    from uncertainty_diagnostics import flag_weird_products
    summary = flag_weird_products(uncertainty_frames)        # list / dict of frames, or one concat
    summary[summary["status"] == "WEIRD"]

Per product it computes a few metrics over the *free* ingredients (those whose min-max range is
wider than `min_range_pp` percentage points; fixed or fully determined ingredients are ignored)
and turns them into flags:

  HARD flags (status WEIRD)
    narrow_sampling : most free ingredients have a sample interval (P5-P95) much narrower than
                      their min-max range                                   (coverage < narrow_cov)
    stuck_at_bounds : most free ingredients have their sample mean within edge_tol of min or max
    chains_disagree : max R-hat above rhat_max (sampler has not converged)
    sampler_fallback: hit-and-run never moved, projection sampler was used
  SOFT flags (status REVIEW)
    stage1_outside  : stage-1 optimum lies outside the sample interval for most free ingredients
                      (the single-point optimum is an arbitrary corner)
    range_solves    : many min/max solves failed (ranges are only inner estimates)
    relaxed_nutrients: a nutrient could not be matched within its EU tolerance (label and
                      ingredient data inconsistent)
    few_samples     : far fewer feasible samples than requested

Works on frames from older versions of the module too: coverage is recomputed from the columns, and
R-hat / sampler information is used only if present (df["R-hat"], df.attrs).
NOTE: df.attrs is lost by pd.concat, so pass the list of per-product frames if you want the
attrs-based checks (relaxed nutrients, sampler fallback, sample count).
"""
import numpy as np
import pandas as pd

DEFAULTS = dict(
    min_range_pp=0.5,     # ingredient counts as "free" if (max - min) > this many percentage points
    min_free=3,           # fewer free ingredients than this: narrow/edge checks are skipped
    narrow_cov=0.15,      # sample interval narrower than 15 % of the min-max range = narrow
    narrow_frac=0.5,      # ... for more than this share of free ingredients -> flag
    edge_tol=0.05,        # sample mean within 5 % of the range from min or max = "at a bound"
    edge_frac=0.5,        # ... for more than this share of free ingredients -> flag
    rhat_max=1.1,         # convergence threshold
    stage1_out_frac=0.5,  # stage-1 outside P5-P95 for more than this share -> soft flag
    range_fail_frac=0.2,  # share of ingredients with failed min/max solves -> soft flag
    min_sample_frac=0.5,  # fewer than this share of requested samples -> soft flag
)

SUGGESTIONS = {
    "chains_disagree": "not converged: rerun with larger burn_in / thin (e.g. 4x) or more chains",
    "narrow_sampling": "if R-hat is fine the narrowness is genuine concentration - report min/max and "
                       "extreme_recipes(); otherwise sampler is stuck (see chains_disagree)",
    "stuck_at_bounds": "check start point and mixing; many ingredients pinned at min/max usually means "
                       "an under-explored or very thin feasible set",
    "sampler_fallback": "hit-and-run could not move: look at the constraints of this product",
    "stage1_outside": "stage-1 point is not representative: use baseline / sample median instead",
    "range_solves": "SLSQP stalled on some min/max solves: ranges are inner estimates",
    "relaxed_nutrients": "label and ingredient data inconsistent: check the ingredient nutrient values",
    "few_samples": "many projections infeasible: check constraints / bounds",
}
HARD = ["narrow_sampling", "stuck_at_bounds", "chains_disagree", "sampler_fallback"]
SOFT = ["stage1_outside", "range_solves", "relaxed_nutrients", "few_samples"]


def diagnose_frame(df: pd.DataFrame, n_samples_requested=None, **kw) -> dict:
    """Metrics, flags and a status for ONE product's uncertainty frame."""
    cfg = {**DEFAULTS, **kw}
    pid = df["Product ID"].iloc[0] if "Product ID" in df.columns else None
    rng = (df["Max [%]"] - df["Min [%]"]).to_numpy(float)
    free = rng > cfg["min_range_pp"]
    n_free = int(free.sum())

    def col(name):
        return df[name].to_numpy(float)

    r = np.where(free, rng, np.nan)
    coverage = (col("Sample P95 [%]") - col("Sample P5 [%]")) / r
    pos = (col("Sample mean [%]") - col("Min [%]")) / r                   # 0 = at min, 1 = at max
    at_bound = (pos < cfg["edge_tol"]) | (pos > 1 - cfg["edge_tol"])
    s1 = col("Stage-1 optimum [%]")
    s1_out = (s1 < col("Sample P5 [%]") - 1e-6) | (s1 > col("Sample P95 [%]") + 1e-6)
    b_pos = (col("Baseline [%]") - col("Min [%]")) / r
    b_at_bound = (b_pos < cfg["edge_tol"]) | (b_pos > 1 - cfg["edge_tol"])

    def share(mask):
        return float(np.nanmean(mask[free])) if n_free >= 1 else np.nan

    m = {
        "product_id": pid, "n_ingredients": len(df), "n_free": n_free,
        "median_coverage": float(np.nanmedian(coverage)) if n_free else np.nan,
        "frac_narrow": share(coverage < cfg["narrow_cov"]),
        "frac_mean_at_bound": share(at_bound),
        "frac_stage1_outside": share(s1_out),
        "frac_baseline_at_bound": share(b_at_bound),
    }
    # convergence / sampler info (optional)
    attrs = df.attrs or {}
    rhat = col("R-hat") if "R-hat" in df.columns else None
    if rhat is not None and np.any(np.isfinite(rhat)):
        m["max_rhat"] = float(np.nanmax(rhat))
        m["n_rhat_bad"] = int(np.sum(rhat > cfg["rhat_max"]))
    else:
        m["max_rhat"] = attrs.get("max_rhat", np.nan)
        m["n_rhat_bad"] = np.nan
    diag = attrs.get("sampler_diag", {}) or {}
    m["extended_after_rhat"] = diag.get("extended_after_rhat", np.nan)
    m["n_samples_used"] = attrs.get("n_samples_used", np.nan)
    m["relaxed_nutrients"] = ",".join(attrs.get("relaxed_nutrients", []) or [])
    m["frac_range_fail"] = (float(1 - df["Range solves ok"].astype(bool).mean())
                            if "Range solves ok" in df.columns else np.nan)

    enough = n_free >= cfg["min_free"]
    flags = {
        "narrow_sampling": bool(enough and m["frac_narrow"] > cfg["narrow_frac"]),
        "stuck_at_bounds": bool(enough and m["frac_mean_at_bound"] > cfg["edge_frac"]),
        "chains_disagree": bool(np.isfinite(m["max_rhat"]) and m["max_rhat"] > cfg["rhat_max"]),
        "sampler_fallback": "fallback" in diag,
        "stage1_outside": bool(enough and m["frac_stage1_outside"] > cfg["stage1_out_frac"]),
        "range_solves": bool(np.isfinite(m["frac_range_fail"]) and m["frac_range_fail"] > cfg["range_fail_frac"]),
        "relaxed_nutrients": bool(m["relaxed_nutrients"]),
        "few_samples": bool(n_samples_requested and np.isfinite(m["n_samples_used"])
                            and m["n_samples_used"] < cfg["min_sample_frac"] * n_samples_requested),
    }
    hard = [k for k in HARD if flags[k]]
    soft = [k for k in SOFT if flags[k]]
    m.update({f"flag_{k}": v for k, v in flags.items()})
    m["n_flags"] = len(hard) + len(soft)
    m["status"] = "WEIRD" if hard else ("REVIEW" if soft else "OK")
    m["flags"] = ", ".join(hard + soft)
    m["suggestion"] = " | ".join(SUGGESTIONS[k] for k in hard + soft)
    return m


def _split_frames(frames):
    if isinstance(frames, pd.DataFrame):                      # one concatenated frame
        return [g.reset_index(drop=True) for _, g in frames.groupby("Product ID", sort=False)]
    if isinstance(frames, dict):
        return list(frames.values())
    return list(frames)


def flag_weird_products(frames, n_samples_requested=None, verbose=True, **kw) -> pd.DataFrame:
    """
    Screen many uncertainty frames. `frames`: list/dict of the DataFrames returned by
    FormulationUncertainty.run(), or one concatenated frame (attrs are lost by pd.concat, so the
    attrs-based checks are then skipped). Returns one row per product, WEIRD first.
    Thresholds can be overridden as keyword arguments (see DEFAULTS).
    """
    rows = [diagnose_frame(df, n_samples_requested, **kw) for df in _split_frames(frames)]
    summary = pd.DataFrame(rows).set_index("product_id")
    order = {"WEIRD": 0, "REVIEW": 1, "OK": 2}
    summary = summary.sort_values(by=["status", "n_flags"], key=lambda s: s.map(order) if s.name == "status" else -s)
    if verbose:
        counts = summary["status"].value_counts().to_dict()
        print(f"{len(summary)} products: " + ", ".join(f"{counts.get(k, 0)} {k}" for k in order))
        shown = summary[summary["status"] != "OK"][["status", "flags", "median_coverage", "max_rhat"]]
        if len(shown):
            print(shown.head(25).to_string(float_format=lambda v: f"{v:.2f}"))
    return summary


# ======================================================================================
# Stability check: is a narrow / odd sample spread a stalled chain or genuine?
# ======================================================================================
STABILITY_DEFAULTS = dict(
    long_factor=4,        # long run uses long_factor x burn-in and 2 x thinning
    width_ratio=1.3,      # median (P95-P5 width of long run) / (width of base run) above this = under-mixed
    ratio_frac=0.3,       # ... or more than this share of ingredients widen by > 1.5x
    shift_frac=0.05,      # ... or the sample mean moves by more than 5 % of the range (median)
    min_range_pp=0.5, min_free=3,
)


def _dispersed_start(u):
    """A feasible start far from the usual one: the midpoint between the centroid of a few extreme
    recipes (min / max of the largest ingredients) and the most distant of them. None if not found."""
    try:
        u.stage1()
        band = u._band_constraint(u.bands)
        big = np.argsort(-(u.M @ u.x_opt))[:3]                   # largest merged ingredients
        pts = [u.x_opt]
        for k in big:
            m = u.M[k]
            for sgn in (1.0, -1.0):
                x = u._solve(lambda x, m=m, s=sgn: s * 100 * (m @ x), lambda x, m=m, s=sgn: s * 100 * m, [band], u.x_opt)
                if x is not None:
                    pts.append(x)
        c = np.mean(pts, axis=0)
        far = max(pts, key=lambda p: np.abs(u.M @ (p - c)).sum())
        for cand in (c + 0.5 * (far - c), c):
            if u._is_feasible(cand, [band]):
                return cand
    except Exception:
        pass
    return None


def stability_check(make_unc, base_df=None, seed=12345, **kw):
    """
    Re-run ONE product with a longer chain, a different seed and a different starting point
    and compare with the base run.
    If the sample intervals reproduce, a narrow spread is a real property of the feasible set
    (concentration); if they widen or the means move, the base chain had not mixed.

    make_unc(**kwargs) -> a fresh, not yet run FormulationUncertainty for this product;
                          kwargs (burn_in, thin, seed, n_samples) must be forwarded to it.
    base_df            : the frame already computed for this product (re-computed if None).
    Returns a dict with a verdict ("STABLE" / "UNDER-MIXED"), metrics, the per-ingredient
    comparison ("details") and the long-run frame ("long_df", usually the better estimate).
    """
    cfg = {**STABILITY_DEFAULTS, **kw}
    u0 = make_unc()
    dim = u0.N.shape[1]
    burn = u0.burn_in if u0.burn_in is not None else 20 * dim
    thin = u0.thin if u0.thin is not None else max(5, dim)
    if base_df is None:
        base_df = u0.run()
    u1 = make_unc(burn_in=cfg["long_factor"] * burn, thin=2 * thin, seed=seed)
    u1.start_point = _dispersed_start(u1)       # different start: also catches a chain stuck near its start
    long_df = u1.run()

    b, l = base_df.set_index("Ingredient"), long_df.set_index("Ingredient")
    l = l.loc[b.index]
    lo = np.minimum(b["Min [%]"], l["Min [%]"]); hi = np.maximum(b["Max [%]"], l["Max [%]"])
    rng = (hi - lo).to_numpy(float)
    free = rng > cfg["min_range_pp"]
    wb = (b["Sample P95 [%]"] - b["Sample P5 [%]"]).to_numpy(float)
    wl = (l["Sample P95 [%]"] - l["Sample P5 [%]"]).to_numpy(float)
    ratio = np.where(free, wl / np.maximum(wb, 1e-6), np.nan)
    shift = np.where(free, np.abs(l["Sample mean [%]"].to_numpy(float) - b["Sample mean [%]"].to_numpy(float)) / np.where(free, rng, 1), np.nan)
    m = {"n_free": int(free.sum()),
         "median_width_ratio": float(np.nanmedian(ratio)) if free.any() else np.nan,
         "frac_widened_1.5x": float(np.nanmean(ratio > 1.5)) if free.any() else np.nan,
         "median_mean_shift": float(np.nanmedian(shift)) if free.any() else np.nan,
         "median_coverage_base": float(np.nanmedian(wb[free] / rng[free])) if free.any() else np.nan,
         "median_coverage_long": float(np.nanmedian(wl[free] / rng[free])) if free.any() else np.nan}
    bad = (m["n_free"] >= cfg["min_free"] and
           (m["median_width_ratio"] > cfg["width_ratio"] or m["frac_widened_1.5x"] > cfg["ratio_frac"]
            or m["median_mean_shift"] > cfg["shift_frac"]))
    m["verdict"] = "UNDER-MIXED" if bad else "STABLE"
    details = pd.DataFrame({"base P5": b["Sample P5 [%]"], "base P95": b["Sample P95 [%]"],
                            "long P5": l["Sample P5 [%]"], "long P95": l["Sample P95 [%]"],
                            "width ratio": ratio, "mean shift / range": shift,
                            "Min": lo, "Max": hi})
    return {**m, "details": details, "long_df": long_df}


def recheck_weird(ids, make_unc, base_frames=None, verbose=True, **kw):
    """
    Run stability_check for every product id in `ids` (e.g. the WEIRD ones from flag_weird_products).
    make_unc(product_id, **kwargs) -> fresh FormulationUncertainty for that product.
    base_frames: optional {product_id: frame} so the base run is not repeated.
    Returns (table, long_frames): table has one row per product (verdict + metrics),
    long_frames maps product id -> the long-run frame.
    """
    rows, long_frames = [], {}
    for pid in ids:
        base = (base_frames or {}).get(pid)
        r = stability_check(lambda **k: make_unc(pid, **k), base_df=base, **kw)
        long_frames[pid] = r.pop("long_df"); r.pop("details")
        rows.append({"product_id": pid, **r})
        if verbose:
            print(f"{pid}: {r['verdict']}  (width ratio {r['median_width_ratio']:.2f}, "
                  f"mean shift {r['median_mean_shift']:.3f})")
    return pd.DataFrame(rows).set_index("product_id"), long_frames
