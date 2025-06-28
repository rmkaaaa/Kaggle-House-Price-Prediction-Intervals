import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

DATA = Path("data")
SEED = 42




def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")


ALPHA = .10


def features(df):
    date = pd.to_datetime(df.sale_date)
    x = df.select_dtypes("number").drop(columns=["id", "sale_price"], errors="ignore")
    x["month"] = date.dt.year * 12 + date.dt.month
    x["age"] = date.dt.year - df.year_built
    x["assessment"] = df.land_val + df.imp_val
    return x


def split(df):
    rest, valid = train_test_split(df, test_size=.2, random_state=SEED)
    train, cal = train_test_split(rest, test_size=.25, random_state=SEED)
    return train, cal, valid


def radius(errors):
    n = len(errors)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    if k > n:
        raise ValueError("Calibration set too small")
    return np.partition(errors, k - 1)[k - 1]


def loss(y, lo, hi):
    misses = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return hi - lo + 2 / ALPHA * misses


def score(y, lo, hi):
    return dict(coverage=np.mean((lo <= y) & (y <= hi)),
                width=np.mean(hi - lo), winkler=loss(y, lo, hi).mean())


def model(train, q=None):
    params = {} if q is None else dict(loss="quantile", quantile=q)
    reg = HistGradientBoostingRegressor(max_iter=155, max_leaf_nodes=31,
                                        random_state=SEED, early_stopping=False, **params)
    return reg.fit(features(train), np.log(train.sale_price))


def intervals(train, cal, future):
    x, z = features(cal), features(future)
    low, high = train.sale_price.quantile([.05, .95])
    yield "constant", np.full(len(z), low), np.full(len(z), high)
    point = model(train)
    a, b = point.predict(x), point.predict(z)
    r = radius(np.abs(cal.sale_price.to_numpy() - np.exp(a)))
    yield "absolute", np.maximum(0, np.exp(b) - r), np.exp(b) + r
    r = radius(np.abs(np.log(cal.sale_price.to_numpy()) - a))
    yield "relative", np.exp(b - r), np.exp(b + r)
    models = [model(train, q) for q in (.05, .95)]
    lo, hi = np.sort([m.predict(z) for m in models], axis=0)
    yield "quantiles", np.exp(lo), np.exp(hi)
    left, right = np.sort([m.predict(x) for m in models], axis=0)
    y = np.log(cal.sale_price.to_numpy())
    delta = max(0, radius(np.maximum(left - y, y - right)))
    yield "calibrated", np.exp(lo - delta), np.exp(hi + delta)


def submit(test, lo, hi):
    sample = read("sample_submission")
    finite(np.stack([lo, hi]))
    if not sample.id.equals(test.id) or (lo > hi).any() or (lo < 0).any():
        raise ValueError("Invalid intervals")
    sample.assign(pi_lower=lo, pi_upper=hi).to_csv("submission.csv", index=False)


def main():
    df, test = read("dataset"), read("test")
    unique(df.id)
    unique(test.id)
    train, cal, valid = split(df)
    results = {k: score(valid.sale_price, a, b) for k, a, b in intervals(train, cal, valid)}
    scores = pd.DataFrame(results).T
    scores.to_csv("scores.csv")
    print(scores, flush=True)
    best = scores.winkler.idxmin()
    pool = pd.concat([train, valid])
    for name, lo, hi in intervals(pool, cal, test):
        if name == best:
            submit(test, lo, hi)
            break


if __name__ == "__main__":
    main()
