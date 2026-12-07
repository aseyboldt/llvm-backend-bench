// pymc-examples hierarchical HSGP (HSGP-Advanced): ten curves, each a shared mean
// process plus its own deviation process, all Hilbert-space approximations of Matern
// 5/2 GPs on one basis. The mean process combines a short-term and a trend kernel
// through the sum of their square-rooted spectral densities, as the PyMC model does;
// each deviation has a length scale offset from the short-term one.
functions {
  // the Matern 5/2 spectral density in one dimension, at frequencies omega
  vector matern52_spd(vector omega, real ell) {
    return 16.0 / 3 * pow(5, 2.5) * ell * pow(5 + square(ell * omega), -3);
  }
}
data {
  int<lower=1> N; // points per curve
  int<lower=1> G; // curves
  vector[N] x;
  matrix[N, G] y;
  int<lower=1> M; // basis functions
  real<lower=1> c; // boundary factor
}
transformed data {
  vector[N] x_centered = x - (max(x) + min(x)) / 2;
  real L = c * (max(x) - min(x)) / 2;
  // Laplacian eigenfunctions on [-L, L] (Dirichlet boundary) and their frequencies
  vector[M] omega = pi() * linspaced_vector(M, 1, M) / (2 * L);
  matrix[N, M] phi = sin((x_centered + L) * omega') / sqrt(L);
}
parameters {
  // mean process
  real<lower=0> eta_mu_short;
  real log_ell_mu_short;
  real<lower=0> eta_mu_trend;
  real<lower=0> ell_mu_trend;
  vector[M] f_mu_coeffs;
  // deviations
  sum_to_zero_vector[G] log_ell_delta_offset;
  real<lower=0> log_ell_delta_sd;
  real<lower=0> eta_delta;
  matrix[M, G] f_delta_coeffs;
  real<lower=0> sigma;
}
transformed parameters {
  real ell_mu_short = log1p_exp(log_ell_mu_short);
  vector[G] ell_delta = log1p_exp(log_ell_mu_short
                                  + log_ell_delta_sd * log_ell_delta_offset);
}
model {
  vector[M] sqrt_spd_mu = eta_mu_short * sqrt(matern52_spd(omega, ell_mu_short))
                          + eta_mu_trend * sqrt(matern52_spd(omega, ell_mu_trend));
  // matern52_spd for each curve's length scale, as a column
  matrix[M, G] sqrt_spd_delta = eta_delta
                                * sqrt(16.0 / 3 * pow(5, 2.5) * rep_matrix(ell_delta', M)
                                       .* pow(5 + square(omega * ell_delta'), -3));
  matrix[N, G] f = rep_matrix(phi * (sqrt_spd_mu .* f_mu_coeffs), G)
                   + phi * (sqrt_spd_delta .* f_delta_coeffs);

  eta_mu_short ~ gamma(2, 2);
  log_ell_mu_short ~ std_normal();
  eta_mu_trend ~ gamma(12.25, 3.5); // mean 3.5, sd 1
  ell_mu_trend ~ inv_gamma(21.358033987154855, 168.0607507099018);
  f_mu_coeffs ~ std_normal();
  log_ell_delta_offset ~ std_normal();
  log_ell_delta_sd ~ gamma(2, 2);
  eta_delta ~ gamma(2, 2);
  to_vector(f_delta_coeffs) ~ std_normal();
  sigma ~ exponential(1);

  to_vector(y) ~ normal(to_vector(f), sigma);
}
