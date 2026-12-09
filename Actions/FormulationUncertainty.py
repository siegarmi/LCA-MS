"""
Identifiability / uncertainty analysis for formulation estimation.

Wraps an already configured `Optimization` instance (constraints, bounds, objective_names,
initial_guess and the per-ingredient nutrient lists are taken from it unchanged) and runs:

  1. Stage 1   : best achievable nutritional fit (your current least-squares optimum)
  2. Sampling  : spread of recipes inside the legal label-tolerance band
  3. Ranges    : min / max of every (merged) ingredient inside that band
  4. Detection : ingredients whose range is wide are flagged as non-identifiable
  5. Baseline  : fit first (tight band around the stage-1 residuals), then distance to the
                 sample centre of the non-identifiable ingredients

OPTIONS (constructor arguments)
-------------------------------
sampler = "hit_and_run" (default) | "projection"
    hit_and_run : MCMC (slice-sampling hit-and-run) over the feasible set. Moves only along
                  directions that keep your equality constraints (total, fixed amounts), stays
                  inside bounds and nutrient bands analytically, and rejects points that break
                  any other constraint (e.g. your ordering gate). With prior="uniform" the
                  samples are uniform over the feasible set, so their mean is its centre.
    projection  : previous method (random Dirichlet target, project onto feasible set). Fast but
                  biased: every sample lands in about the same "most equal shares" corner.

prior = "uniform" (default) | "rank_decay" | callable
    uniform     : no preference between feasible recipes.
    rank_decay  : soft geometric decay with list position, target share ~ rank_ratio**position,
                  scaled to the total, with standard deviation prior_rel_sd * target + prior_abs_sd.
                  The decay ratio is NOT taken from literature - validate it (or fit it) on
                  products with known recipes before relying on it.
    callable    : f(merged_amounts_in_fractions) -> log prior density (up to a constant).
    (applies to sampler="hit_and_run" only)

pair_move_prob = 0.5 (default)
    Share of hit-and-run moves that shift mass between two ingredients (see __init__).

baseline_prior = "mean" (default) | "median" : which sample statistic the baseline step pulls
    the non-identifiable ingredients toward.

tolerance_fn      : f(nutrient, label_value) -> allowed deviation [g/100 g]; default EU table.
width_abs/width_rel, baseline_band_frac, n_samples, burn_in, thin, seed: see __init__.

Fit allowances: per nutrient, |sum_i x_i * a_i - label| <= band, where band is the EU tolerance
for the declared value (European Commission 2012b, see `eu_tolerance`). If the stage-1 optimum
already misses a nutrient by more than its tolerance (label and ingredient data inconsistent),
that nutrient's band is widened to the stage-1 residual so the feasible set is never empty;
these nutrients are reported in df.attrs["relaxed_nutrients"].

Amounts are fractions (sum ~ 1) as in Optimization.py; the output tables are in % (g / 100 g).

Caveats
- SLSQP is a local solver and your ordering constraint (sigmoid gate) is not convex, so
  min/max ranges are inner estimates: the true feasible range can only be wider.
- Hit-and-run is MCMC: samples are correlated. Check df.attrs["sampler_diag"] and increase
  burn_in / thin if the acceptance rate is very low.
"""
import warnings

import numpy as np
import pandas as pd
from math import isnan
from scipy.linalg import null_space
from scipy.optimize import minimize
import warnings

NUTRIENTS = ["carbs", "fat", "protein", "fiber", "sugar", "saturated_fat", "salt"]
PCT = 100.0  # work in percent inside the solvers so objective values are not tiny
CONSTRAINT_TOL = 1e-5  # same tolerance as the feasibility check used for SLSQP results


def eu_tolerance(nutrient: str, value: float) -> float:
    """
    Allowed deviation (g / 100 g) of a declared Big7 value.
    European Commission (2012b) guidance, as in the table you provided:

      carbs, sugar, protein, fiber : <10 g -> +-2 g   | 10-40 g -> +-20 % | >40 g -> +-8 g
      fat                          : <10 g -> +-1.5 g | 10-40 g -> +-20 % | >40 g -> +-8 g
      saturated fat                : <4 g  -> +-2 g   | >=4 g   -> +-20 %
      salt                         : <1.25 g -> +-0.375 g | >=1.25 g -> +-20 %
    """
    v = abs(float(value))
    if nutrient in ("carbs", "sugar", "protein", "fiber"):
        return 2.0 if v < 10 else (0.2 * v if v <= 40 else 8.0)
    if nutrient == "fat":
        return 1.5 if v < 10 else (0.2 * v if v <= 40 else 8.0)
    if nutrient == "saturated_fat":
        return 2.0 if v < 4 else 0.2 * v
    if nutrient == "salt":
        return 0.375 if v < 1.25 else 0.2 * v
    raise ValueError(f"No tolerance rule for nutrient '{nutrient}'")


class FormulationUncertainty:
    def __init__(self, optimization, product, n_samples=100,
                 sampler="hit_and_run", prior="uniform",
                 rank_ratio=0.7, prior_rel_sd=0.5, prior_abs_sd=0.01,
                 burn_in=None, thin=None, pair_move_prob=0.5, baseline_prior="mean",
                 tolerance_fn=eu_tolerance,
                 width_abs=0.01, width_rel=0.25,
                 baseline_band_frac=0.2, seed=0):
        """
        n_samples          : number of samples kept.
        sampler, prior     : see module docstring.
        rank_ratio         : geometric decay per list position for prior="rank_decay".
        prior_rel_sd       : relative standard deviation of the rank prior around its target.
        prior_abs_sd       : absolute standard deviation floor of the rank prior [fraction].
        burn_in, thin      : hit-and-run moves discarded at the start / between kept samples.
                             Default: 20 * d and max(5, d), d = number of free dimensions.
        pair_move_prob     : probability that a hit-and-run move is a pairwise mass exchange
                             (ingredient i up, ingredient j down, projected so the equality
                             constraints still hold) instead of a random direction. 0 = old behaviour.
        baseline_prior     : "mean" or "median" of the samples.
        tolerance_fn       : f(nutrient_name, label_value) -> allowed deviation in g/100 g.
        width_abs/width_rel: an ingredient is flagged non-identifiable if
                             (max - min) > max(width_abs, width_rel * sample mean)   [fractions]
        baseline_band_frac : in the baseline step every nutrient may deviate from the label by
                             at most this fraction of its tolerance (or by its stage-1
                             residual if that is larger). 0 = strictly lexicographic (fragile).
        """
        if sampler not in ("hit_and_run", "projection"):
            raise ValueError("sampler must be 'hit_and_run' or 'projection'")
        if baseline_prior not in ("mean", "median"):
            raise ValueError("baseline_prior must be 'mean' or 'median'")
        if not (prior in ("uniform", "rank_decay") or callable(prior)):
            raise ValueError("prior must be 'uniform', 'rank_decay' or a callable")
        if sampler == "projection" and not (isinstance(prior, str) and prior == "uniform"):
            warnings.warn("A prior other than 'uniform' only applies to sampler='hit_and_run'; ignored.")

        self.opt = optimization
        self.product = product
        self.n_samples = n_samples
        self.sampler = sampler
        self.prior = prior
        self.rank_ratio = rank_ratio
        self.prior_rel_sd = prior_rel_sd
        self.prior_abs_sd = prior_abs_sd
        self.burn_in = burn_in
        self.thin = thin
        self.pair_move_prob = pair_move_prob
        self.baseline_prior = baseline_prior
        self.width_abs = width_abs
        self.width_rel = width_rel
        self.baseline_band_frac = baseline_band_frac
        self.rng = np.random.default_rng(seed)
        self.prior_target = None
        self.sampler_diag = {}

        self.objective, _, _ = optimization.define_objective_function(product)
        self.names = list(optimization.objective_names)
        self.n = len(self.names)
        self.unique_names = list(dict.fromkeys(self.names))
        # aggregation matrix: merged ingredient amounts = M @ x (same merging as merge_results)
        self.M = np.zeros((len(self.unique_names), self.n))
        for j, name in enumerate(self.names):
            self.M[self.unique_names.index(name), j] = 1.0

        # nutrient model: residual_n(x) = R[n] @ x - y[n]  (only nutrients with a label value)
        self.nutrients, rows, ys = [], [], []
        for name in NUTRIENTS:
            v = getattr(product, name)
            if v is None or isnan(float(v)):
                continue
            self.nutrients.append(name)
            rows.append(np.array(getattr(optimization, name), dtype=float))
            ys.append(float(v))
        if not self.nutrients:
            raise ValueError(f"Product {product.id} has no nutrient label values.")
        self.R, self.y = np.vstack(rows), np.array(ys)
        self.tol = np.array([tolerance_fn(n, v) for n, v in zip(self.nutrients, self.y)])

        self.x0 = np.array(optimization.initial_guess, dtype=float)
        self.bounds = list(optimization.bounds)
        self.lo_b = np.array([b[0] for b in self.bounds], dtype=float)
        self.hi_b = np.array([b[1] for b in self.bounds], dtype=float)
        self.solver_options = {"ftol": 1e-6, "maxiter": 500, "disp": False}
        self.N = self._equality_null_space()

    # ------------------------------------------------------------------ helpers
    def _equality_null_space(self):
        """Basis of directions that keep all equality constraints satisfied (they are linear)."""
        rows = []
        for c in self.opt.constraints:
            if c["type"] != "eq":
                continue
            g0 = np.atleast_1d(c["fun"](self.x0))
            for k in range(len(g0)):
                row = np.zeros(self.n)
                for j in range(self.n):
                    xp = self.x0.copy()
                    xp[j] += 1e-6
                    row[j] = (np.atleast_1d(c["fun"](xp))[k] - g0[k]) / 1e-6
                rows.append(row)
        if not rows:
            return np.eye(self.n)
        return null_space(np.vstack(rows))

    def _band_constraint(self, bands):
        """SLSQP constraint: |R x - y| <= bands for every nutrient (two linear inequalities each)."""
        R, y = self.R, self.y
        scale = np.concatenate([bands, bands])
        J = np.vstack([-R, R]) / scale[:, None]

        def fun(x):
            r = R @ x - y
            return np.concatenate([bands - r, bands + r]) / scale

        return {"type": "ineq", "fun": fun, "jac": lambda x: J}

    def _is_feasible(self, x, extra, tol=CONSTRAINT_TOL):
        if np.any(x < self.lo_b - tol) or np.any(x > self.hi_b + tol):
            return False
        for c in list(self.opt.constraints) + extra:
            v = np.atleast_1d(c["fun"](x))
            if c["type"] == "eq" and np.any(np.abs(v) > tol):
                return False
            if c["type"] == "ineq" and np.any(v < -tol):
                return False
        return True

    def _solve(self, fun, jac, extra, x_start):
        """Run SLSQP with the original constraints plus `extra`; return x only if truly feasible."""
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)
                res = minimize(fun, x_start, jac=jac, method="SLSQP", bounds=self.bounds,
                            constraints=list(self.opt.constraints) + extra,
                            options=self.solver_options)
        except Exception:
            return None
        return res.x if self._is_feasible(res.x, extra) else None

    # ------------------------------------------------------------------ stage 1
    def stage1(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)
            res = minimize(self.objective, self.x0, method="SLSQP", bounds=self.bounds,
                        constraints=self.opt.constraints, options=self.solver_options)
        if not self._is_feasible(res.x, []):
            raise RuntimeError(f"Stage 1 infeasible for product {self.product.id}: {res.message}")
        self.x_opt = res.x
        self.f_opt = float(self.objective(res.x))

        r_opt = np.abs(self.R @ self.x_opt - self.y)
        # legal band, widened where the best fit already misses the tolerance
        self.bands = np.maximum(self.tol, r_opt + 1e-6)
        # tight band for the baseline step (fit has priority over the prior)
        self.bands_base = np.maximum(self.baseline_band_frac * self.tol, r_opt + 1e-6)
        self.relaxed = [n for n, r, t in zip(self.nutrients, r_opt, self.tol) if r > t]

    # ------------------------------------------------------------------ sampling: projection
    def _sample_projection(self, n_draws):
        """Old sampler: nearest feasible point to a random Dirichlet target (biased, see docstring)."""
        band = self._band_constraint(self.bands)
        total = float(self.x_opt.sum())
        out = []
        for _ in range(n_draws):
            target = self.rng.dirichlet(np.ones(self.n)) * total
            x = self._solve(lambda x, t=target: np.sum((PCT * (x - t)) ** 2),
                            lambda x, t=target: 2 * PCT ** 2 * (x - t),
                            [band], self.x_opt)
            if x is not None:
                out.append(x)
        return out

    # ------------------------------------------------------------------ sampling: hit-and-run
    def _log_prior_fn(self):
        if isinstance(self.prior, str) and self.prior == "uniform":
            return None
        if callable(self.prior):
            return lambda x: float(self.prior(self.M @ x))
        k = np.arange(len(self.unique_names))
        T = self.rank_ratio ** k
        T = T / T.sum() * float(self.x_opt.sum())
        sd = self.prior_rel_sd * T + self.prior_abs_sd
        self.prior_target = T
        return lambda x: -0.5 * float(np.sum(((self.M @ x - T) / sd) ** 2))

    def _start_point(self):
        """Interior-ish starting point: centroid of the stage-1 optimum and a few projections.
        Set `self.start_point` (a feasible recipe) beforehand to start the chain somewhere else."""
        if getattr(self, "start_point", None) is not None:
            return np.array(self.start_point, dtype=float)
        pts = [self.x_opt] + self._sample_projection(15)
        c = np.mean(pts, axis=0)
        band = self._band_constraint(self.bands)
        return c if self._is_feasible(c, [band]) else self.x_opt.copy()

    def _chord(self, x, d):
        """Interval [lo, hi] of t with x + t d inside the bounds and nutrient bands (all linear)."""
        Rd, r = self.R @ d, self.R @ x - self.y
        A = np.concatenate([d, -d, Rd, -Rd])
        B = np.concatenate([self.hi_b - x, x - self.lo_b, self.bands - r, self.bands + r])
        B = np.maximum(B, 0.0)
        pos, neg = A > 1e-12, A < -1e-12
        hi = np.min(B[pos] / A[pos]) if pos.any() else 0.0
        lo = np.max(B[neg] / A[neg]) if neg.any() else 0.0
        return min(lo, 0.0), max(hi, 0.0)

    def _sample_hit_and_run(self):
        rng, N = self.rng, self.N
        dim = N.shape[1]
        ineq = [c for c in self.opt.constraints if c["type"] == "ineq"]
        logf = self._log_prior_fn()
        burn = self.burn_in if self.burn_in is not None else 20 * dim
        thin = self.thin if self.thin is not None else max(5, dim)

        def ok(x):
            for c in ineq:
                if np.any(np.atleast_1d(c["fun"](x)) < -CONSTRAINT_TOL):
                    return False
            return True

        P = N @ N.T                       # projector onto the directions that keep all equalities
        x = self._start_point()
        fx = logf(x) if logf else 0.0
        kept, moved, steps = [], 0, 0
        total_steps = burn + self.n_samples * thin
        for step in range(total_steps):
            if self.pair_move_prob > 0 and rng.random() < self.pair_move_prob:
                i, j = rng.choice(self.n, size=2, replace=False)      # pairwise mass exchange
                d = P[:, i] - P[:, j]
            else:
                d = N @ rng.normal(size=dim)                          # random direction
            nrm = np.linalg.norm(d)
            steps += 1
            if nrm < 1e-12:                                           # e.g. pair of fixed ingredients
                a, b = 0.0, 0.0
            else:
                d = d / nrm
                a, b = self._chord(x, d)
            if b - a > 1e-12:
                logy = fx - rng.exponential() if logf else -np.inf
                for _ in range(60):                      # slice sampling with shrinkage
                    t = rng.uniform(a, b)
                    xn = x + t * d
                    if ok(xn):
                        fn = logf(xn) if logf else 0.0
                        if fn > logy:
                            x, fx = xn, fn
                            moved += 1
                            break
                    if t < 0:
                        a = t
                    else:
                        b = t
            if step >= burn and (step - burn) % thin == thin - 1:
                kept.append(x.copy())
        self.sampler_diag = {"sampler": "hit_and_run", "free_dimensions": dim, "burn_in": burn,
                             "thin": thin, "pair_move_prob": self.pair_move_prob,
                             "move_acceptance": moved / max(steps, 1)}
        return kept

    def sample(self):
        if self.N.shape[1] == 0 or self.n < 2:
            # nothing can vary (single ingredient, or every amount fixed): the recipe is determined
            self.sampler_diag = {"sampler": "none", "note": "no free dimensions"}
            out = [self.x_opt.copy() for _ in range(self.n_samples)]
            self.chains = np.array([out])
        elif self.sampler == "projection":
            out = self._sample_projection(self.n_samples)
            self.sampler_diag = {"sampler": "projection"}
        else:
            out = self._sample_hit_and_run()
            if self.sampler_diag["move_acceptance"] == 0.0:
                warnings.warn(f"Hit-and-run never moved for product {self.product.id}; "
                              "falling back to the projection sampler.")
                out = self._sample_projection(self.n_samples)
                self.sampler_diag["fallback"] = "projection"
        if not out:
            out = [self.x_opt]
        self.samples = np.array(out)
        self.samples_merged = self.samples @ self.M.T

    # ------------------------------------------------------------------ ranges
    def ranges(self):
        """
        Min / max per merged ingredient. SLSQP is local and can stall, so each bound is solved
        from several starts (stage-1 optimum plus the most extreme feasible samples), and the
        result always includes every feasible point already found (stage-1 optimum, samples).
        Needs `sample()` to have run first.
        """
        band = self._band_constraint(self.bands)
        lo, hi, ok = [], [], []
        for k in range(len(self.unique_names)):
            m = self.M[k]
            vals = self.samples @ m                   # merged amount in every feasible sample
            order = np.argsort(vals)
            base = float(m @ self.x_opt)
            cand_lo, cand_hi = [base, float(vals.min())], [base, float(vals.max())]
            ok_lo = ok_hi = False
            for xs in [self.x_opt] + [self.samples[i] for i in order[:2]]:
                x = self._solve(lambda x, m=m: PCT * (m @ x), lambda x, m=m: PCT * m, [band], xs)
                if x is not None:
                    cand_lo.append(float(m @ x)); ok_lo = True
            for xs in [self.x_opt] + [self.samples[i] for i in order[::-1][:2]]:
                x = self._solve(lambda x, m=m: -PCT * (m @ x), lambda x, m=m: -PCT * m, [band], xs)
                if x is not None:
                    cand_hi.append(float(m @ x)); ok_hi = True
            ok.append(ok_lo and ok_hi)
            lo.append(min(cand_lo))
            hi.append(max(cand_hi))
        self.lo, self.hi, self.range_ok = np.array(lo), np.array(hi), np.array(ok)

    # ------------------------------------------------------------------ detection
    def classify(self):
        self.sample_mean = self.samples_merged.mean(axis=0)
        self.sample_median = np.median(self.samples_merged, axis=0)
        width = self.hi - self.lo
        self.non_identifiable = width > np.maximum(self.width_abs, self.width_rel * np.abs(self.sample_mean))

    # ------------------------------------------------------------------ baseline
    def baseline(self):
        prior = self.sample_mean if self.baseline_prior == "mean" else self.sample_median
        var = self.samples_merged.var(axis=0)
        w = np.where(self.non_identifiable, 1.0 / (var + 0.005 ** 2), 0.0)
        if np.any(w > 0):
            w = w / w[w > 0].mean()
        band = self._band_constraint(self.bands_base)

        def fun(x):
            d = self.M @ x - prior
            return np.sum(w * (PCT * d) ** 2)

        def jac(x):
            d = self.M @ x - prior
            return 2 * PCT ** 2 * (self.M.T @ (w * d))

        x = self._solve(fun, jac, [band], self.x_opt) if np.any(w > 0) else None
        self.x_base = x if x is not None else self.x_opt
        self.baseline_from_prior = x is not None

    # ------------------------------------------------------------------ reporting
    def nutrient_table(self) -> pd.DataFrame:
        """Label, tolerance and residuals per nutrient (g / 100 g)."""
        return pd.DataFrame({
            "Nutrient": self.nutrients,
            "Label": self.y,
            "Tolerance": self.tol,
            "Band used for ranges": self.bands,
            "Residual stage-1": self.R @ self.x_opt - self.y,
            "Residual baseline": self.R @ self.x_base - self.y,
        })

    # ------------------------------------------------------------------ export for the product model
    def baseline_as_list(self):
        """Baseline recipe as [(name, fraction), ...] -- same format as product.ingredients_quantified."""
        return [(n, float(v)) for n, v in zip(self.unique_names, self.M @ self.x_base)]

    def samples_as_lists(self):
        """All sampled recipes as a list of [(name, fraction), ...] lists (merged ingredient names)."""
        return [[(n, float(v)) for n, v in zip(self.unique_names, row)] for row in self.samples_merged]

    # ------------------------------------------------------------------ driver
    def run(self) -> pd.DataFrame:
        self.stage1()
        self.sample()
        self.ranges()
        self.classify()
        self.baseline()
        # the baseline is feasible too, so the reported range must contain it
        xb = self.M @ self.x_base
        self.lo, self.hi = np.minimum(self.lo, xb), np.maximum(self.hi, xb)
        p5, p95 = np.percentile(self.samples_merged, [5, 95], axis=0)
        cols = {
            "Product ID": self.product.id,
            "Ingredient": self.unique_names,
            "Baseline [%]": PCT * (self.M @ self.x_base),
            "Stage-1 optimum [%]": PCT * (self.M @ self.x_opt),
            "Min [%]": PCT * self.lo,
            "Max [%]": PCT * self.hi,
            "Sample mean [%]": PCT * self.sample_mean,
            "Sample median [%]": PCT * self.sample_median,
            "Sample P5 [%]": PCT * p5,
            "Sample P95 [%]": PCT * p95,
            "Non-identifiable": self.non_identifiable,
            "Range solves ok": self.range_ok,
        }
        if self.prior_target is not None:
            cols["Rank prior target [%]"] = PCT * self.prior_target
        df = pd.DataFrame(cols)
        df.attrs.update({"f_opt": self.f_opt, "f_baseline": float(self.objective(self.x_base)),
                         "n_samples_used": len(self.samples),
                         "relaxed_nutrients": self.relaxed,
                         "sampler_diag": self.sampler_diag,
                         "nutrient_table": self.nutrient_table()})
        return df