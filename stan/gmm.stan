// pymc-examples marginalized Gaussian mixture: K normal components with ordered
// means and Gamma precisions, the component labels summed out
data {
  int<lower=1> N;
  int<lower=1> K;
  vector[N] x;
}
parameters {
  simplex[K] w;
  ordered[K] mu;
  vector<lower=0>[K] tau;
}
model {
  vector[K] log_w = log(w);
  vector[K] sigma = inv_sqrt(tau);
  w ~ dirichlet(rep_vector(1, K));
  mu ~ std_normal();
  tau ~ gamma(1, 1);
  // log weight plus log density of each point under each component (up to a constant)
  matrix[N, K] lps = rep_matrix(log_w', N)
                     - 0.5 * square((rep_matrix(x, K) - rep_matrix(mu', N))
                                    ./ rep_matrix(sigma', N))
                     - rep_matrix(log(sigma)', N);
  for (n in 1:N) {
    target += log_sum_exp(lps[n]);
  }
}
