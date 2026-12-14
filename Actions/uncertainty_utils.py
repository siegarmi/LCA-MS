import numpy as np

def _zero_exchange(exc, amount=0.0):
    exc.update({"amount": amount, "uncertainty type": 0, "loc": amount, "scale": np.nan,
                "shape": np.nan, "minimum": np.nan, "maximum": np.nan, "negative": False})

def scale_exchange(exc, f):
    """Multiply an exchange by f and keep amount and all distribution parameters consistent."""
    t = exc.get("uncertainty type", 0)
    t = 0 if t is None or (isinstance(t, float) and np.isnan(t)) else int(t)
    if f == 0:
        _zero_exchange(exc); return
    exc["amount"] = exc["amount"] * f
    if t in (0, 1):
        exc["loc"] = exc["amount"]
    elif t == 2:                                   # lognormal: loc = ln|amount|, sign in 'negative'
        exc["loc"] = exc["loc"] + np.log(abs(f))   # scale (sigma of ln) is unchanged
        exc["negative"] = exc["amount"] < 0
    elif t == 3:                                   # normal: loc = mean, scale = sd
        exc["loc"] = exc["loc"] * f
        exc["scale"] = exc["scale"] * abs(f)
    elif t == 4:                                   # uniform: min/max only, no loc
        exc["minimum"], exc["maximum"] = sorted((exc["minimum"] * f, exc["maximum"] * f))
    elif t == 5:                                   # triangular: loc = mode
        exc["loc"] = exc["loc"] * f
        exc["minimum"], exc["maximum"] = sorted((exc["minimum"] * f, exc["maximum"] * f))
    elif t in (8, 9):                              # weibull / gamma: loc = offset, scale scales, shape fixed
        if f < 0:
            raise ValueError("Weibull/gamma cannot be scaled by a negative factor")
        exc["loc"] = exc["loc"] * f
        exc["scale"] = exc["scale"] * f
    else:
        raise NotImplementedError(f"uncertainty type {t} not supported")

def set_exchange_amount(exc, new):
    """Set a new amount (not a pure scaling) and adapt the distribution parameters."""
    old = exc.get("amount")
    t = exc.get("uncertainty type", 0)
    t = 0 if t is None or (isinstance(t, float) and np.isnan(t)) else int(t)
    if new == 0:
        _zero_exchange(exc); return
    if t in (0, 1):
        exc["amount"] = new; exc["loc"] = new
    elif t == 2:
        exc["amount"] = new; exc["loc"] = np.log(abs(new)); exc["negative"] = new < 0
    elif old in (0, None) or (isinstance(old, float) and np.isnan(old)):
        _zero_exchange(exc, new)                   # no reference to scale from: fall back to a fixed value
    else:
        scale_exchange(exc, new / old)             # normal, uniform, triangular, gamma, weibull