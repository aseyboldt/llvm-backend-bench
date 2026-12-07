// posteriordb accel_gp (motorcycle acceleration): Hilbert-space approximate GPs for the
// mean and the log scale, rewritten from the brms 2.10.0 output (whose sub-GP
// bookkeeping, unused exact-GP code, per-observation loop and generated quantities are
// left out)
functions {
  // square root of the squared exponential spectral density in D dimensions, at
  // squared frequencies omega_sq
  vector sqrt_spd_exp_quad(vector omega_sq, int D, real sdgp, real lscale) {
    return sdgp * sqrt((sqrt(2 * pi()) * lscale) ^ D) * exp(-0.25 * square(lscale) * omega_sq);
  }
  vector squared_norms(array[] vector x) {
    vector[size(x)] out;
    for (m in 1 : size(x)) {
      out[m] = dot_self(x[m]);
    }
    return out;
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
  // basis functions and square-rooted eigenvalues, mean GP
  int<lower=1> NBgp_1;
  int<lower=1> Dgp_1;
  matrix[N, NBgp_1] Xgp_1;
  array[NBgp_1] vector[Dgp_1] slambda_1;
  // the same for the log-scale GP
  int<lower=1> NBgp_sigma_1;
  int<lower=1> Dgp_sigma_1;
  matrix[N, NBgp_sigma_1] Xgp_sigma_1;
  array[NBgp_sigma_1] vector[Dgp_sigma_1] slambda_sigma_1;
}
transformed data {
  vector[NBgp_1] omega_sq_1 = squared_norms(slambda_1);
  vector[NBgp_sigma_1] omega_sq_sigma_1 = squared_norms(slambda_sigma_1);
}
parameters {
  real Intercept;
  real<lower=0> sdgp_1;
  real<lower=0> lscale_1;
  vector[NBgp_1] zgp_1;
  real Intercept_sigma;
  real<lower=0> sdgp_sigma_1;
  real<lower=0> lscale_sigma_1;
  vector[NBgp_sigma_1] zgp_sigma_1;
}
model {
  vector[N] mu = Intercept
                 + Xgp_1 * (sqrt_spd_exp_quad(omega_sq_1, Dgp_1, sdgp_1, lscale_1) .* zgp_1);
  vector[N] log_sigma = Intercept_sigma
                        + Xgp_sigma_1
                          * (sqrt_spd_exp_quad(omega_sq_sigma_1, Dgp_sigma_1, sdgp_sigma_1,
                                               lscale_sigma_1)
                             .* zgp_sigma_1);

  Intercept ~ student_t(3, -13, 36);
  sdgp_1 ~ student_t(3, 0, 36);
  lscale_1 ~ inv_gamma(1.124909, 0.0177);
  zgp_1 ~ std_normal();
  Intercept_sigma ~ student_t(3, 0, 10);
  sdgp_sigma_1 ~ student_t(3, 0, 36);
  lscale_sigma_1 ~ inv_gamma(1.124909, 0.0177);
  zgp_sigma_1 ~ std_normal();

  Y ~ normal(mu, exp(log_sigma));
}
