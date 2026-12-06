// posteriordb arK: AR(K) regression, with the lags as a design matrix built once
// (the original loops over every lag of every time point)
data {
  int<lower=0> K;
  int<lower=0> T;
  array[T] real y;
}
transformed data {
  vector[T - K] y_now = to_vector(y[(K + 1):T]);
  matrix[T - K, K] lags;
  for (k in 1:K) {
    lags[:, k] = to_vector(y[(K + 1 - k):(T - k)]);
  }
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  sigma ~ cauchy(0, 2.5);
  y_now ~ normal_id_glm(lags, alpha, beta, sigma);
}
