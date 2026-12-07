// pymc-examples dependent density regression of the LIDAR data: a mixture of K linear
// regressions whose weights depend on x through probit stick-breaking,
// w_k(x) = Phi(z_k) prod_{j<k} (1 - Phi(z_j)) with z = alpha + beta * x. As in the PyMC
// model the K weights aren't renormalized.
data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
  int<lower=1> K;
}
transformed data {
  // strictly upper triangular ones: (A * U)[, k] sums the columns of A before k
  matrix[K, K] U = rep_matrix(0, K, K);
  for (k in 2 : K) {
    U[1 : (k - 1), k] = rep_vector(1, k - 1);
  }
}
parameters {
  vector[K] alpha;
  vector[K] beta;
  vector[K] gamma;
  vector[K] delta;
  vector<lower=0>[K] sigma;
}
model {
  matrix[N, K] z = rep_matrix(alpha', N) + x * beta';
  matrix[N, K] mu = rep_matrix(gamma', N) + x * delta';
  // log weight plus log density of y under each component (dropping -log(sqrt(2 pi)))
  matrix[N, K] lp = log(Phi(z)) + log(Phi(-z)) * U
                    - 0.5 * square((rep_matrix(y, K) - mu) ./ rep_matrix(sigma', N))
                    - rep_matrix(log(sigma)', N);

  alpha ~ normal(0, 5);
  beta ~ normal(0, 5);
  gamma ~ normal(0, 3);
  delta ~ normal(0, 3);
  sigma ~ normal(0, 3);
  for (n in 1 : N) {
    target += log_sum_exp(lp[n]);
  }
}
