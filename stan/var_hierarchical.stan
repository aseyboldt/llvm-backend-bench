// pymc-examples hierarchical VAR(2) of GDP, consumption and investment growth in eight
// countries: each country has its own intercepts and lag coefficients, partially pooled,
// and an innovation Cholesky factor that mixes a global and a country factor. Each
// country's likelihood is scored at once by whitening its residuals with the Cholesky
// factor.
data {
  int<lower=1> C; // countries
  int<lower=1> N; // observations, all countries
  int<lower=1> D; // equations
  int<lower=1> P; // lags
  array[C] int<lower=1> start; // each country's rows: start[c] ... end[c]
  array[C] int<lower=1> end;
  matrix[N, D] y;
  matrix[N, D * P] y_lags; // y at lag 1, ..., lag P
}
parameters {
  real<lower=0, upper=1> rho;
  real alpha_hat_location;
  real<lower=0> alpha_hat_scale;
  real beta_hat_location;
  real<lower=0> beta_hat_scale;
  cholesky_factor_corr[D] L_corr_global;
  vector<lower=0>[D] sd_global;

  vector<lower=0>[C] z_scale_beta;
  vector<lower=0>[C] z_scale_alpha;
  array[C] matrix[D, D * P] lag_coefs; // equation x (lag, variable)
  array[C] vector[D] alpha;
  array[C] cholesky_factor_corr[D] L_corr_noise;
  array[C] vector<lower=0>[D] sd_noise;
}
model {
  matrix[D, D] L_global = diag_pre_multiply(sd_global, L_corr_global);

  rho ~ beta(2, 2);
  alpha_hat_location ~ normal(0, 0.1);
  alpha_hat_scale ~ inv_gamma(3, 0.5);
  beta_hat_location ~ normal(0, 0.1);
  beta_hat_scale ~ inv_gamma(3, 0.5);
  L_corr_global ~ lkj_corr_cholesky(1);
  sd_global ~ exponential(1);
  z_scale_beta ~ inv_gamma(3, 0.5);
  z_scale_alpha ~ inv_gamma(3, 0.5);

  for (c in 1 : C) {
    int n = end[c] - start[c] + 1;
    matrix[D, D] L = rho * L_global
                     + (1 - rho) * diag_pre_multiply(sd_noise[c], L_corr_noise[c]);
    matrix[n, D] residual = y[start[c] : end[c]]
                            - rep_matrix(alpha[c]', n)
                            - y_lags[start[c] : end[c]] * lag_coefs[c]';

    to_vector(lag_coefs[c]) ~ normal(beta_hat_location, beta_hat_scale * z_scale_beta[c]);
    alpha[c] ~ normal(alpha_hat_location, alpha_hat_scale * z_scale_alpha[c]);
    L_corr_noise[c] ~ lkj_corr_cholesky(10);
    sd_noise[c] ~ exponential(1);

    // rows of the residual ~ multi_normal_cholesky(0, L), through the whitened residuals
    target += std_normal_lupdf(to_vector(mdivide_left_tri_low(L, residual')))
              - n * sum(log(diagonal(L)));
  }
}
