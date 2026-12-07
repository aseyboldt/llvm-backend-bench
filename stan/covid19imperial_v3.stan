// posteriordb covid19imperial_v3, with the expected deaths as one product with a
// precomputed infection-to-death delay matrix per country (the original takes a dot
// product day by day), the observed deaths of all countries in one statement, the
// element-wise loops vectorized and generated quantities left out. The renewal equation
// for infections stays a loop over days: each day depends on the ones before.
data {
  int<lower=1> M; // number of countries
  int<lower=1> P; // number of covariates
  int<lower=1> N0; // number of days for which to impute infections
  array[M] int<lower=1> N; // days of observed data for country m. each entry must be <= N2
  int<lower=1> N2; // days of observed data + # of days to forecast
  array[N2, M] int cases; // reported cases
  array[N2, M] int deaths; // reported deaths -- the rows with i > N contain -1 and should be ignored
  matrix[N2, M] f; // h * s
  array[M] matrix[N2, P] X;
  array[M] int EpidemicStart;
  array[M] real pop;
  array[N2] real SI; // fixed pre-calculated SI using emprical data from Neil
}
transformed data {
  vector[N2] SI_rev = reverse(to_vector(SI)); // SI in reverse order
  // infections on day j -> deaths on day i > j, with probability f[i - j]
  array[M] matrix[N2, N2] death_delay;
  for (m in 1 : M) {
    death_delay[m] = rep_matrix(0, N2, N2);
    for (i in 2 : N2) {
      death_delay[m, i, 1 : (i - 1)] = reverse(f[1 : (i - 1), m])';
    }
  }
  // the observed deaths, all countries, and their cells in the N2 x M matrices
  int n_obs = sum(N) - sum(EpidemicStart) + M;
  array[n_obs] int deaths_obs;
  array[n_obs] int obs_cell;
  {
    int pos = 1;
    for (m in 1 : M) {
      for (i in EpidemicStart[m] : N[m]) {
        deaths_obs[pos] = deaths[i, m];
        obs_cell[pos] = (m - 1) * N2 + i;
        pos += 1;
      }
    }
  }
}
parameters {
  array[M] real<lower=0> mu; // intercept for Rt
  array[P] real<lower=0> alpha_hier; // sudo parameter for the hier term for alpha
  real<lower=0> kappa;
  array[M] real<lower=0> y;
  real<lower=0> phi;
  real<lower=0> tau;
  array[M] real<lower=0> ifr_noise;
}
transformed parameters {
  vector[P] alpha = to_vector(alpha_hier) - log(1.05) / 6.0;
  matrix[N2, M] prediction = rep_matrix(0, N2, M);
  matrix[N2, M] E_deaths;
  for (m in 1 : M) {
    vector[N2] Rt = mu[m] * exp(-X[m] * alpha);
    // infections so far, from day 2 on as in the original: (N0 - 1) * y on day N0
    real cumm_sum = (N0 - 1) * y[m];
    prediction[1 : N0, m] = rep_vector(y[m], N0); // learn the number of cases in the first N0 days
    for (i in (N0 + 1) : N2) {
      real convolution = dot_product(prediction[1 : (i - 1), m], tail(SI_rev, i - 1));
      cumm_sum += prediction[i - 1, m];
      prediction[i, m] = ((pop[m] - cumm_sum) / pop[m]) * Rt[i] * convolution;
    }
    E_deaths[ : , m] = ifr_noise[m] * (death_delay[m] * prediction[ : , m]);
    E_deaths[1, m] = 1e-15 * prediction[1, m];
  }
}
model {
  tau ~ exponential(0.03);
  y ~ exponential(1 / tau);
  phi ~ normal(0, 5);
  kappa ~ normal(0, 0.5);
  mu ~ normal(3.28, kappa); // citation: https://academic.oup.com/jtm/article/27/2/taaa021/5735319
  alpha_hier ~ gamma(.1667, 1);
  ifr_noise ~ normal(1, 0.1);
  deaths_obs ~ neg_binomial_2(to_vector(E_deaths)[obs_cell], phi);
}
