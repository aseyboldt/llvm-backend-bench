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
  for (n in 1:N) {
    vector[K] lps = log_w;
    for (k in 1:K) {
      lps[k] += normal_lpdf(x[n] | mu[k], sigma[k]);
    }
    target += log_sum_exp(lps);
  }
}
