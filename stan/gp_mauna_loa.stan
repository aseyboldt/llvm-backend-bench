// pymc-examples Mauna Loa CO2 model: a marginal GP whose covariance adds a decaying
// yearly cycle (periodic x Matern 5/2), medium-term irregularities (rational
// quadratic), a long-term trend (squared exponential) and correlated noise (Matern 3/2
// plus white noise)
data {
  int<lower=1> N;
  array[N] real t;
  vector[N] y;
}
transformed data {
  matrix[N, N] dist_sq;
  for (i in 1 : N) {
    for (j in 1 : N) {
      dist_sq[i, j] = square(t[i] - t[j]);
    }
  }
}
parameters {
  // yearly cycle
  real<lower=0> eta_per;
  real<lower=0> ell_pdecay;
  real period;
  real<lower=0> ell_psmooth;
  // medium-term irregularities
  real<lower=0> eta_med;
  real<lower=0> ell_med;
  real<lower=0> alpha;
  // long-term trend
  real<lower=0> eta_trend;
  real<lower=0> ell_trend;
  // noise
  real<lower=0> eta_noise;
  real<lower=0> ell_noise;
  real<lower=0> sigma;
}
model {
  // PyMC's periodic kernel has 0.5 in the exponent where Stan's has 2, hence 2 * ell.
  // The PyMC model calls RatQuad(1, ell_med, alpha), whose arguments are (input_dim,
  // alpha, ls): ell_med is the rational quadratic's shape and alpha its length scale.
  matrix[N, N] K = gp_periodic_cov(t, eta_per, 2 * ell_psmooth, period)
                     .* gp_matern52_cov(t, 1.0, ell_pdecay)
                   + square(eta_med)
                     * exp(-ell_med * log1p(dist_sq / (2 * ell_med * square(alpha))))
                   + gp_exp_quad_cov(t, eta_trend, ell_trend)
                   + gp_matern32_cov(t, eta_noise, ell_noise);
  // white noise, plus the jitter PyMC adds to the diagonal
  matrix[N, N] L = cholesky_decompose(add_diag(K, square(sigma) + 1e-6));

  eta_per ~ cauchy(0, 2);
  ell_pdecay ~ gamma(10, 0.075);
  period ~ normal(1, 0.05);
  ell_psmooth ~ gamma(4, 3);
  eta_med ~ cauchy(0, 0.5);
  ell_med ~ gamma(2, 0.75);
  alpha ~ gamma(5, 2);
  eta_trend ~ cauchy(0, 2);
  ell_trend ~ gamma(4, 0.1);
  eta_noise ~ normal(0, 0.5);
  ell_noise ~ gamma(2, 4);
  sigma ~ normal(0, 0.25);

  y ~ multi_normal_cholesky(rep_vector(0, N), L);
}
