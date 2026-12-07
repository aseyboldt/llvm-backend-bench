// posteriordb hier_2pl, with the item parameter pairs declared as an array of vectors
// and their multivariate normal as one vectorized call (the original declares two
// vectors, copies them into pairs and calls multi_normal_cholesky_lpdf item by item),
// generated quantities left out
data {
  int<lower=1> I; // # items
  int<lower=1> J; // # persons
  int<lower=1> N; // # observations
  array[N] int<lower=1, upper=I> ii; // item for n
  array[N] int<lower=1, upper=J> jj; // person for n
  array[N] int<lower=0, upper=1> y; // correctness for n
}
parameters {
  vector[J] theta; // abilities
  array[I] vector[2] xi; // (log discrimination, difficulty) of each item
  vector[2] mu; // vector for alpha/beta means
  vector<lower=0>[2] tau; // vector for alpha/beta residual sds
  cholesky_factor_corr[2] L_Omega;
}
transformed parameters {
  vector[I] alpha = exp(to_vector(xi[ : , 1]));
  vector[I] beta = to_vector(xi[ : , 2]);
}
model {
  xi ~ multi_normal_cholesky(mu, diag_pre_multiply(tau, L_Omega));
  theta ~ normal(0, 1);
  L_Omega ~ lkj_corr_cholesky(4);
  mu[1] ~ normal(0, 1);
  tau[1] ~ exponential(.1);
  mu[2] ~ normal(0, 5);
  tau[2] ~ exponential(.1);
  y ~ bernoulli_logit(alpha[ii] .* (theta[jj] - beta[ii]));
}
