// posteriordb nn_rbm1bJ10, with the likelihood as one categorical_logit_glm (the
// original builds the N x K logit matrix and scores each observation in a loop). The
// first category's logit is fixed at 1, as in the original.
data {
  int<lower=0> N; // observations
  int<lower=0> M; // predictors
  matrix[N, M] x; // data matrix
  int<lower=2> K; // number of categories
  array[N] int<lower=1, upper=K> y; // categories
}
transformed data {
  int<lower=1> J = 10; // number of hidden units

  // prior parametrization in Lampinen and Vehtari (2001)
  real nu_alpha = 0.5;
  real s2_0_alpha = (0.05 / M ^ (1 / nu_alpha)) ^ 2;
  real nu_beta = 0.5;
  real s2_0_beta = (0.05 / J ^ (1 / nu_beta)) ^ 2;
}
parameters {
  real<lower=0> sigma2_alpha;
  real<lower=0> sigma2_beta;
  matrix[M, J] alpha;
  matrix[J, K - 1] beta;
  row_vector[J] alpha1;
  row_vector[K - 1] beta1;
}
model {
  matrix[N, J] hidden = tanh(rep_matrix(alpha1, N) + x * alpha);

  alpha1 ~ normal(0, 1);
  beta1 ~ normal(0, 1);
  sigma2_alpha ~ inv_gamma(nu_alpha / 2, nu_alpha * s2_0_alpha / 2);
  sigma2_beta ~ inv_gamma(nu_beta / 2, nu_beta * s2_0_beta / 2);

  to_vector(alpha) ~ normal(0, sqrt(sigma2_alpha));
  to_vector(beta) ~ normal(0, sqrt(sigma2_beta));
  y ~ categorical_logit_glm(hidden, append_row(1, beta1'),
                            append_col(rep_vector(0, J), beta));
}
