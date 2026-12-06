// posteriordb hmm_example, with the forward algorithm done by Stan's hmm_marginal
// (the original writes it out as a triple loop). The original starts the recursion at
// the first emission without an initial distribution; a uniform rho differs from that
// by the constant -log(K).
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] real y;
}
parameters {
  simplex[K] theta1;
  simplex[K] theta2;
  positive_ordered[K] mu;
}
model {
  matrix[K, K] Gamma = [theta1', theta2'];
  // log emission densities, one per state and time
  matrix[K, N] log_omega;
  for (k in 1:K) {
    log_omega[k] = -0.5 * square(to_row_vector(y) - mu[k]) - 0.5 * log(2 * pi());
  }
  mu[1] ~ normal(3, 1);
  mu[2] ~ normal(10, 1);
  target += hmm_marginal(log_omega, Gamma, rep_vector(1.0 / K, K));
}
