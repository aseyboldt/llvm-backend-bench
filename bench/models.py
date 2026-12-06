"""The benchmark models: for each, the PyMC model (a module of the PyMC model
catalogue), the Stan program (in stan/), and how to get the Stan program's data and
parameter values from the PyMC model.

Both versions of a model use the same data. `stan_values` maps PyMC's constrained
parameter values to the Stan program's parameters; by default they share names and
shapes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Any
from zipfile import ZipFile

import numpy as np

from bench.paths import CATALOGUE_DATA


@dataclass(frozen=True)
class BenchModel:
    #: module of the PyMC model catalogue with `build_model()`
    module: str
    #: file in stan/
    stan_file: str
    #: the Stan data, from the (frozen) PyMC model
    stan_data: Callable[[Any], dict]
    #: "posteriordb" or "catalogue": where the model comes from
    source: str
    #: PyMC constrained values (by name) -> Stan parameter values (by name)
    stan_values: Callable[[dict], dict] = lambda values: values


# ------------------------------------------------------------------ data helpers


def posteriordb_data(name: str) -> Callable[[Any], dict]:
    """The posteriordb data set `name`, as the catalogue bundles it."""

    def load(_model):
        with ZipFile(CATALOGUE_DATA / f"posteriordb_{name}.json.zip") as z:
            with z.open(f"{name}.json") as f:
                return json.load(f)

    return load


def model_data(model, name: str) -> np.ndarray:
    """A data container or observed variable of a (frozen) PyMC model."""
    var = model[name]
    var = model.rvs_to_values.get(var, var)
    return np.asarray(var.get_value() if hasattr(var, "get_value") else var.data)


def npz(name: str):
    return np.load(CATALOGUE_DATA / name, allow_pickle=True)


def stochastic_volatility_data(_model) -> dict:
    change = npz("SP500.npz")["change"].astype(float)
    return {"T": int(change.size), "change": change.tolist()}


def rugby_data(model) -> dict:
    home = model_data(model, "home_team") + 1
    away = model_data(model, "away_team") + 1
    return {
        "N": int(home.size),
        "T": int(max(home.max(), away.max())),
        "home_team": home.tolist(),
        "away_team": away.tolist(),
        "home_score": model_data(model, "home_points").astype(int).tolist(),
        "away_score": model_data(model, "away_points").astype(int).tolist(),
    }


def pmf_data(_model) -> dict:
    # the catalogue model's own preprocessing of MovieLens 100k
    dense = npz("ml_100k_ratings.npz")["dense_data"]
    missing = np.isnan(dense)
    filled = dense.copy()
    filled[missing] = filled[~missing].mean()
    alpha_u = 1 / filled.var(axis=1).mean()
    alpha_v = 1 / filled.var(axis=0).mean()
    users, movies = np.nonzero(~missing)
    return {
        "N": int(users.size),
        "n_users": dense.shape[0],
        "n_movies": dense.shape[1],
        "D": 10,
        "user": (users + 1).tolist(),
        "movie": (movies + 1).tolist(),
        "rating": dense[~missing].tolist(),
        "sigma_u": float(1 / np.sqrt(alpha_u)),
        "sigma_v": float(1 / np.sqrt(alpha_v)),
        "sigma": float(np.sqrt(1 / 2)),
    }


def births_data(_model) -> dict:
    d = npz("births_usa_1969.npz")
    t = d["normalized_time"].astype(float)
    return {
        "N": int(t.size),
        "t": t.tolist(),
        "day_of_week": d["day_of_week_idx"].astype(int).tolist(),
        "y": d["normalized_log_births_relative100"].astype(float).tolist(),
        "time_std": float(np.asarray(d["time_std"]).item()),
        "m_trend": 20,
        "c_trend": 1.5,
        "m_year": 20,
    }


def gmm_data(_model) -> dict:
    x = np.load(CATALOGUE_DATA / "marginalized_gmm_data.npz")["x"].astype(float)
    return {"N": int(x.size), "K": 3, "x": x.tolist()}


def bym2_data(_model) -> dict:
    d = npz("nyc_bym.npz")
    node1, node2 = np.nonzero(np.tril(d["W_nyc"]) == 1)
    return {
        "N": int(d["y"].size),
        "N_edges": int(node1.size),
        "node1": (node1 + 1).tolist(),
        "node2": (node2 + 1).tolist(),
        "y": d["y"].astype(int).tolist(),
        "log_E": d["log_E"].tolist(),
        "fragment_index": d["fragment_index"].tolist(),
        "scaling_factor": float(d["scaling_factor"]),
    }


def survival_data(_model) -> dict:
    # the catalogue model's employee x month layout, keeping the months at risk
    d = npz("time_to_attrition.npz")
    month = d["month"].astype(float)
    intervals = np.arange(12)
    n = month.size
    last = np.floor((month - 0.01) / 1).astype(int)
    quit_ = np.zeros((n, intervals.size))
    quit_[np.arange(n), last] = d["left"]
    exposure = np.greater_equal.outer(month, intervals) * 1.0
    exposure[np.arange(n), last] = month - intervals[last]
    predictors = [
        "sentiment",
        "intention",
        "Male",
        "Low",
        "Medium",
        "Finance",
        "Health",
        "Law",
        "Public_Government",
        "Sales_Marketing",
    ]
    X = np.column_stack([d[k].astype(float) for k in predictors])
    employee, interval = np.nonzero(exposure > 0)
    assert quit_[exposure == 0].sum() == 0
    return {
        "N": int(employee.size),
        "P": X.shape[1],
        "n_intervals": intervals.size,
        "n_employees": n,
        "employee": (employee + 1).tolist(),
        "interval": (interval + 1).tolist(),
        "exposure": exposure[employee, interval].tolist(),
        "quit": quit_[employee, interval].astype(int).tolist(),
        "X": X.tolist(),
    }


def sde_data(model) -> dict:
    return {"N": 200, "dt": 0.1, "z": model_data(model, "zh").tolist()}


def negbin_data(model) -> dict:
    counts = model_data(model, "nsneeze")
    return {
        "N": int(counts.size),
        "nomeds": model_data(model, "nomeds").tolist(),
        "alcohol": model_data(model, "alcohol").tolist(),
        "nsneeze": counts.astype(int).tolist(),
    }


IRT_DEMOS = ["urban", "education", "gender", "region", "employment", "nationality"]
IRT_CONT = ["age", "income"]


def irt_survey_data(model) -> dict:
    # the catalogue model draws its data inline: the same draws, in the same order
    N, G, K, L, C, P = 1000, 5, 5, 3, 2, 2
    rng = np.random.default_rng(0)
    codes = {d: rng.integers(0, L, size=N) for d in IRT_DEMOS}
    z = 0.5 * rng.normal(size=(N, C))
    feats = np.power(z[:, :, None], np.arange(1, P + 1)).reshape(N, C * P)
    y = rng.integers(0, K, size=(N, G))
    assert (y == model_data(model, "y")).all()
    return {
        "N": N,
        "G": G,
        "K": K,
        "L": L,
        "C": C,
        "P": P,
        "code": [(codes[d] + 1).tolist() for d in IRT_DEMOS],
        "feats": feats.tolist(),
        "y": (y + 1).tolist(),
    }


def irt_survey_values(v: dict) -> dict:
    """The PyMC model's 33 named tables, as the Stan program's arrays of tables."""
    pairs = [f"{a}_x_{b}" for a, b in combinations(IRT_DEMOS, 2)]
    by_level = [f"{c}_x_{d}" for c in IRT_CONT for d in IRT_DEMOS]
    return {
        "sd_main": np.array([v[f"sd_{d}"] for d in IRT_DEMOS]),
        "a_main": np.stack([v[f"a_{d}"] for d in IRT_DEMOS]),
        "sd_pair": np.array([v[f"sd_{t}"] for t in pairs]),
        "a_pair": np.stack([v[f"a_{t}"] for t in pairs]),
        "sd_by_level": np.array([v[f"sd_{t}"] for t in by_level]),
        "a_by_level": np.stack([v[f"a_{t}"] for t in by_level]),
        "b_cont": v["b_cont"],
        "sd_cont": np.concatenate([v[f"sd_{c}"] for c in IRT_CONT]),
        "f_loadings": np.ravel(v["f_loadings"]),
        "f_sd": v["f_sd"],
        "f_scores": np.ravel(v["f_scores"]),
        "phi_diffs": v["phi_diffs"],
        "alpha": v["alpha"],
    }


# ------------------------------------------------------------------ the models

PDB = "posteriordb"
CAT = "catalogue"

MODELS: dict[str, BenchModel] = {
    # posteriordb: PyMC ports from the catalogue, Stan programs from posteriordb
    "arK": BenchModel("posteriordb_arK_arK", "arK.stan", posteriordb_data("arK"), PDB),
    "diamonds": BenchModel(
        "posteriordb_diamonds_diamonds", "diamonds.stan", posteriordb_data("diamonds"), PDB
    ),
    "eight_schools_nc": BenchModel(
        "posteriordb_eight_schools_noncentered_eight_schools",
        "eight_schools_noncentered.stan",
        posteriordb_data("eight_schools"),
        PDB,
    ),
    "election88": BenchModel(
        "posteriordb_election88_full_election88",
        "election88_full.stan",
        posteriordb_data("election88"),
        PDB,
    ),
    "garch11": BenchModel(
        "posteriordb_garch11_garch", "garch11.stan", posteriordb_data("garch"), PDB
    ),
    "gp_pois_regr": BenchModel(
        "posteriordb_gp_pois_regr_gp_pois_regr",
        "gp_pois_regr.stan",
        posteriordb_data("gp_pois_regr"),
        PDB,
        stan_values=lambda v: {"rho": v["rho"], "alpha": v["alpha"], "f_tilde": v["f_rotated_"]},
    ),
    "hmm_example": BenchModel(
        "posteriordb_hmm_example_hmm_example",
        "hmm_example.stan",
        posteriordb_data("hmm_example"),
        PDB,
    ),
    "horseshoe_prostate": BenchModel(
        "posteriordb_logistic_regression_rhs_prostate",
        "logistic_regression_rhs.stan",
        posteriordb_data("prostate"),
        PDB,
    ),
    "irt_2pl": BenchModel(
        "posteriordb_irt_2pl_irt_2pl", "irt_2pl.stan", posteriordb_data("irt_2pl"), PDB
    ),
    "radon": BenchModel(
        "posteriordb_radon_variable_intercept_slope_noncentered_radon_all",
        "radon_vis_nc.stan",
        posteriordb_data("radon_all"),
        PDB,
    ),
    # PyMC model catalogue: Stan programs written for this benchmark
    "births_hsgp": BenchModel("gp_births_hsgp", "births_hsgp.stan", births_data, CAT),
    "bym2_nyc": BenchModel("nyc_bym_traffic", "bym2_nyc.stan", bym2_data, CAT),
    "gmm_marginalized": BenchModel(
        "marginalized_gaussian_mixture_model", "gmm.stan", gmm_data, CAT
    ),
    "irt_survey_zerosum": BenchModel(
        "irt_survey_zerosum_categorical",
        "irt_survey_zerosum.stan",
        irt_survey_data,
        CAT,
        stan_values=irt_survey_values,
    ),
    "negbin_glm": BenchModel(
        "GLM_negative_binomial_regression", "negbin_glm.stan", negbin_data, CAT
    ),
    "pmf_movielens": BenchModel("probabilistic_matrix_factorization", "pmf.stan", pmf_data, CAT),
    "rugby": BenchModel("rugby_analytics", "rugby.stan", rugby_data, CAT),
    "sde_euler_maruyama": BenchModel(
        "euler_maruyama_linear_sde", "euler_maruyama_sde.stan", sde_data, CAT
    ),
    "stochastic_volatility": BenchModel(
        "stochastic_volatility", "stochastic_volatility.stan", stochastic_volatility_data, CAT
    ),
    "survival_piecewise": BenchModel(
        "frailty_coxph", "piecewise_exp_survival.stan", survival_data, CAT
    ),
}
