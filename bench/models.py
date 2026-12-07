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
    #: PyMC constrained values -> log |det d(PyMC parameters) / d(Stan parameters)|,
    #: where the two programs parametrize a distribution differently: added to PyMC's
    #: log density for the port check, which then compares densities over Stan's
    #: parameters
    log_jacobian: Callable[[dict], float] | None = None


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


def hier_2pl_values(v: dict) -> dict:
    rho = float(v["rho"])
    return v | {
        "xi1": v["xi"][:, 0],
        "xi2": v["xi"][:, 1],
        "L_Omega": np.array([[1.0, 0.0], [rho, np.sqrt(1 - rho**2)]]),
    }


def occupancy_values(v: dict) -> dict:
    return v | {"uv1": v["uv"][:, 0], "uv2": v["uv"][:, 1]}


# PyMC's LKJCholeskyCov is a distribution of a covariance's Cholesky factor; the Stan
# programs put the LKJ prior on a correlation Cholesky factor and the scale prior on a
# vector of scales, the factor being diag(scales) * L_corr. In each row i (from 0), the
# map from (scale, the row's free correlation elements) to the factor's row is polar
# coordinates: its Jacobian determinant is scale^i / L_corr[i, i].


def lkj_cov_values(v: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The correlation Cholesky factor and the scales of PyMC's LKJCholeskyCov `name`."""
    return np.linalg.cholesky(v[f"{name}_corr"]), np.asarray(v[f"{name}_stds"])


def lkj_cov_log_jacobian(v: dict, name: str) -> float:
    L_corr, sds = lkj_cov_values(v, name)
    i = np.arange(sds.size)
    return float(np.sum(i * np.log(sds) - np.log(np.diag(L_corr))))


VAR_COLUMNS = ["dl_gdp", "dl_cons", "dl_gfcf"]
VAR_LAGS = 2


def var_countries() -> list[str]:
    return list(dict.fromkeys(npz("bayesian_var_gdp.npz")["countries"]))


def var_data(_model) -> dict:
    d = npz("bayesian_var_gdp.npz")
    countries = d["countries"]
    values = np.column_stack([d[c].astype(float) for c in VAR_COLUMNS])
    y, lags, start, end = [], [], [], []
    for country in var_countries():
        v = values[countries == country]
        start.append(sum(map(len, y)) + 1)
        y.append(v[VAR_LAGS:])
        lags.append(np.hstack([v[VAR_LAGS - k : -k] for k in range(1, VAR_LAGS + 1)]))
        end.append(start[-1] + len(y[-1]) - 1)
    return {
        "C": len(start),
        "N": end[-1],
        "D": len(VAR_COLUMNS),
        "P": VAR_LAGS,
        "start": start,
        "end": end,
        "y": np.vstack(y).tolist(),
        "y_lags": np.vstack(lags).tolist(),
    }


def var_values(v: dict) -> dict:
    countries = var_countries()
    L_global, sd_global = lkj_cov_values(v, "omega_global")
    noise = [lkj_cov_values(v, f"noise_chol_{c}") for c in countries]
    return v | {
        "L_corr_global": L_global,
        "sd_global": sd_global,
        "z_scale_beta": np.array([v[f"z_scale_beta_{c}"] for c in countries]),
        "z_scale_alpha": np.array([v[f"z_scale_alpha_{c}"] for c in countries]),
        # (equation, lag, variable) -> (equation, lag-major (lag, variable))
        "lag_coefs": np.stack([v[f"lag_coefs_{c}"].reshape(3, -1) for c in countries]),
        "alpha": np.stack([v[f"alpha_{c}"] for c in countries]),
        "L_corr_noise": np.stack([L for L, _ in noise]),
        "sd_noise": np.stack([sd for _, sd in noise]),
    }


def var_log_jacobian(v: dict) -> float:
    names = ["omega_global", *(f"noise_chol_{c}" for c in var_countries())]
    return sum(lkj_cov_log_jacobian(v, n) for n in names)


def mauna_loa_data(_model) -> dict:
    d = npz("mauna_loa_co2.npz")
    return {"N": int(d["t"].size), "t": d["t"].tolist(), "y": d["y_n"].tolist()}


def hsgp_hierarchical_data(model) -> dict:
    x = model_data(model, "X").ravel()
    y = model_data(model, "y")
    return {
        "N": x.size,
        "G": y.shape[1],
        "x": x.tolist(),
        "y": y.tolist(),
        "M": 100,
        "c": 4.0,
    }


def social_network_data(_model) -> dict:
    d = npz("sr_koster_leckie.npz")  # 1-based
    return {
        "N_dyads": int(d["did"].size),
        "N_households": int(max(d["hidA"].max(), d["hidB"].max())),
        "dyad": d["did"].astype(int).tolist(),
        "household_A": d["hidA"].astype(int).tolist(),
        "household_B": d["hidB"].astype(int).tolist(),
        "gifts_AB": d["giftsAB"].astype(int).tolist(),
        "gifts_BA": d["giftsBA"].astype(int).tolist(),
    }


def social_network_values(v: dict) -> dict:
    L_T, sd_T = lkj_cov_values(v, "rho_T")
    L_GR, sd_GR = lkj_cov_values(v, "rho_GR")
    return v | {"L_corr_T": L_T, "sd_T": sd_T, "L_corr_GR": L_GR, "sd_GR": sd_GR}


def social_network_log_jacobian(v: dict) -> float:
    return lkj_cov_log_jacobian(v, "rho_T") + lkj_cov_log_jacobian(v, "rho_GR")


def lidar_data(_model) -> dict:
    d = npz("lidar.npz")
    return {
        "N": int(d["std_range"].size),
        "x": d["std_range"].tolist(),
        "y": d["std_logratio"].tolist(),
        "K": 20,
    }


CRACKER_BRANDS = ["sunshine", "keebler", "nabisco", "private"]


def cracker_data(_model) -> dict:
    d = npz("cracker_choice.npz")

    def by_brand(x):
        return np.column_stack(
            [d[f"{x}_{b}"].astype(float) for b in CRACKER_BRANDS]
        ).tolist()

    return {
        "N": int(d["observed"].size),
        "n_individuals": int(d["n_individuals"]),
        "person": (d["person_indx"] + 1).tolist(),
        "choice": (d["observed"] + 1).tolist(),
        "disp": by_brand("disp"),
        "feat": by_brand("feat"),
        "price": by_brand("price"),
    }


def nba_data(_model) -> dict:
    d = npz("item_response_nba.npz")
    return {
        "N": int(d["foul_called"].size),
        "N_disadvantaged": int(d["disadvantaged"].size),
        "N_committing": int(d["committing"].size),
        "disadvantaged": (d["disadvantaged_observed"] + 1).tolist(),
        "committing": (d["committing_observed"] + 1).tolist(),
        "foul_called": d["foul_called"].astype(int).tolist(),
    }


def cox_data(model) -> dict:
    # the catalogue model's 20 x 20 quadrats over the 280 x 180 plot, cell by cell
    # in the order of its product(x, y)
    x = np.linspace(0, 280, 280 // 20 + 1)[:-1] + 10
    y = np.linspace(0, 180, 180 // 20 + 1)[:-1] + 10
    centroids = [[float(a), float(b)] for a in x for b in y]
    counts = model_data(model, "counts").astype(int)
    assert counts.size == len(centroids)
    return {
        "N": counts.size,
        "centroid": centroids,
        "counts": counts.tolist(),
        "area": 4.0,
    }


def factor_analysis_data(model) -> dict:
    Y = model_data(model, "X")
    return {"N": Y.shape[1], "D": Y.shape[0], "K": 2, "Y": Y.tolist()}


def malaria_data(model) -> dict:
    X = model_data(model, "X")
    return {
        "N": X.shape[0],
        "X": X.tolist(),
        "elevation": model_data(model, "elevation").tolist(),
        "n": npz("malaria_gambia.npz")["n"].astype(int).tolist(),
        "pos": model_data(model, "likelihood").astype(int).tolist(),
        "m": [40, 40],
        "c": 2.5,
    }


# ------------------------------------------------------------------ the models

PDB = "posteriordb"
CAT = "catalogue"

MODELS: dict[str, BenchModel] = {
    # posteriordb: PyMC ports from the catalogue, Stan programs from posteriordb
    "arK": BenchModel("posteriordb_arK_arK", "arK.stan", posteriordb_data("arK"), PDB),
    "diamonds": BenchModel(
        "posteriordb_diamonds_diamonds",
        "diamonds.stan",
        posteriordb_data("diamonds"),
        PDB,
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
        stan_values=lambda v: {
            "rho": v["rho"],
            "alpha": v["alpha"],
            "f_tilde": v["f_rotated_"],
        },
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
    "covid19imperial": BenchModel(
        "posteriordb_covid19imperial_v3_ecdc0501",
        "covid19imperial_v3.stan",
        posteriordb_data("ecdc0501"),
        PDB,
    ),
    "lda_pride_prejudice": BenchModel(
        "posteriordb_ldaK5_prideprejudice_paragraph",
        "ldaK5.stan",
        posteriordb_data("prideprejudice_paragraph"),
        PDB,
    ),
    "nn_mnist100": BenchModel(
        "posteriordb_nn_rbm1bJ10_mnist_100",
        "nn_rbm1bJ10.stan",
        posteriordb_data("mnist_100"),
        PDB,
    ),
    "hier_2pl": BenchModel(
        "posteriordb_hier_2pl_sat",
        "hier_2pl.stan",
        posteriordb_data("sat"),
        PDB,
        stan_values=hier_2pl_values,
    ),
    "grsm_irt": BenchModel(
        "posteriordb_grsm_latent_reg_irt_science_irt",
        "grsm_latent_reg_irt.stan",
        posteriordb_data("science_irt"),
        PDB,
    ),
    "hierarchical_gp": BenchModel(
        "posteriordb_hierarchical_gp_state_wide_presidential_votes",
        "hierarchical_gp.stan",
        posteriordb_data("state_wide_presidential_votes"),
        PDB,
    ),
    "kronecker_gp": BenchModel(
        "posteriordb_kronecker_gp_synthetic_grid_RBF_kernels",
        "kronecker_gp.stan",
        posteriordb_data("synthetic_grid_RBF_kernels"),
        PDB,
    ),
    "prophet": BenchModel(
        "posteriordb_prophet_rstan_downloads",
        "prophet.stan",
        posteriordb_data("rstan_downloads"),
        PDB,
    ),
    "multi_occupancy": BenchModel(
        "posteriordb_multi_occupancy_butterfly",
        "multi_occupancy.stan",
        posteriordb_data("butterfly"),
        PDB,
        stan_values=occupancy_values,
    ),
    "accel_gp": BenchModel(
        "posteriordb_accel_gp_mcycle_gp",
        "accel_gp.stan",
        posteriordb_data("mcycle_gp"),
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
    "pmf_movielens": BenchModel(
        "probabilistic_matrix_factorization", "pmf.stan", pmf_data, CAT
    ),
    "rugby": BenchModel("rugby_analytics", "rugby.stan", rugby_data, CAT),
    "sde_euler_maruyama": BenchModel(
        "euler_maruyama_linear_sde", "euler_maruyama_sde.stan", sde_data, CAT
    ),
    "stochastic_volatility": BenchModel(
        "stochastic_volatility",
        "stochastic_volatility.stan",
        stochastic_volatility_data,
        CAT,
    ),
    "survival_piecewise": BenchModel(
        "frailty_coxph", "piecewise_exp_survival.stan", survival_data, CAT
    ),
    "gp_mauna_loa": BenchModel(
        "gp_mauna_loa_co2", "gp_mauna_loa.stan", mauna_loa_data, CAT
    ),
    "hsgp_hierarchical": BenchModel(
        "hsgp_hierarchical", "hsgp_hierarchical.stan", hsgp_hierarchical_data, CAT
    ),
    "var_hierarchical": BenchModel(
        "bayesian_var_hierarchical",
        "var_hierarchical.stan",
        var_data,
        CAT,
        stan_values=var_values,
        log_jacobian=var_log_jacobian,
    ),
    "social_network": BenchModel(
        "sr15_social_network_giving_receiving",
        "social_network.stan",
        social_network_data,
        CAT,
        stan_values=social_network_values,
        log_jacobian=social_network_log_jacobian,
    ),
    "dependent_density_regression": BenchModel(
        "dependent_density_regression",
        "dependent_density_regression.stan",
        lidar_data,
        CAT,
    ),
    "mixed_logit": BenchModel(
        "GLM_discrete_choice_mixed_logit", "mixed_logit.stan", cracker_data, CAT
    ),
    "item_response_nba": BenchModel(
        "item_response_nba", "item_response_nba.stan", nba_data, CAT
    ),
    "gp_log_gaussian_cox": BenchModel(
        "gp_log_gaussian_cox",
        "gp_log_gaussian_cox.stan",
        cox_data,
        CAT,
        stan_values=lambda v: v | {"z": v["log_intensity_rotated_"]},
    ),
    "factor_analysis": BenchModel(
        "factor_analysis_ppca", "factor_analysis.stan", factor_analysis_data, CAT
    ),
    "malaria_hsgp": BenchModel("malaria_hsgp", "malaria_hsgp.stan", malaria_data, CAT),
}
