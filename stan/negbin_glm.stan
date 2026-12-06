// pymc-examples negative binomial regression (sneezes ~ medication * alcohol)
data {
  int<lower=1> N;
  vector[N] nomeds;
  vector[N] alcohol;
  array[N] int<lower=0> nsneeze;
}
transformed data {
  matrix[N, 3] X = append_col(append_col(nomeds, alcohol), nomeds .* alcohol);
}
parameters {
  real intercept;
  vector[3] slopes;
  real<lower=0> alpha;
}
model {
  intercept ~ normal(0, 5);
  slopes ~ std_normal();
  alpha ~ exponential(0.5);
  nsneeze ~ neg_binomial_2_log_glm(X, intercept, slopes, alpha);
}
