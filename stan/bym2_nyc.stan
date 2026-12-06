// pymc-examples BYM2 model of NYC traffic accidents (Morris et al. 2019 style): an
// intrinsic CAR (pairwise differences, soft sum-to-zero) mixed with iid effects
data {
  int<lower=1> N;
  int<lower=1> N_edges;
  array[N_edges] int<lower=1, upper=N> node1;
  array[N_edges] int<lower=1, upper=N> node2;
  array[N] int<lower=0> y;
  vector[N] log_E;
  vector[N] fragment_index;
  real<lower=0> scaling_factor;
}
parameters {
  real beta0;
  real beta1;
  vector[N] theta;
  vector[N] phi;
  real<lower=0> sigma;
  real<lower=0, upper=1> rho;
}
model {
  vector[N] mixture = sqrt(1 - rho) * theta + sqrt(rho / scaling_factor) * phi;
  beta0 ~ std_normal();
  beta1 ~ std_normal();
  theta ~ std_normal();
  target += -0.5 * dot_self(phi[node1] - phi[node2]);
  sum(phi) ~ normal(0, 0.001 * N);
  sigma ~ std_normal();
  rho ~ beta(0.5, 0.5);
  y ~ poisson_log(log_E + beta0 + beta1 * fragment_index + sigma * mixture);
}
