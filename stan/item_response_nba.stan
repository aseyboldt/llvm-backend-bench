// pymc-examples NBA foul calls (last two minutes reports): a Rasch model where a foul
// is called with log odds theta[disadvantaged player] - b[committing player], both
// skills partially pooled and non-centered
data {
  int<lower=1> N;
  int<lower=1> N_disadvantaged;
  int<lower=1> N_committing;
  array[N] int<lower=1, upper=N_disadvantaged> disadvantaged;
  array[N] int<lower=1, upper=N_committing> committing;
  array[N] int<lower=0, upper=1> foul_called;
}
parameters {
  real mu_theta;
  real<lower=0> sigma_theta;
  real<lower=0> sigma_b;
  vector[N_disadvantaged] Delta_theta;
  vector[N_committing] Delta_b;
}
model {
  vector[N_disadvantaged] theta = mu_theta + sigma_theta * Delta_theta;
  vector[N_committing] b = sigma_b * Delta_b;

  mu_theta ~ normal(0, 100);
  sigma_theta ~ cauchy(0, 2.5);
  sigma_b ~ cauchy(0, 2.5);
  Delta_theta ~ std_normal();
  Delta_b ~ std_normal();
  foul_called ~ bernoulli_logit(theta[disadvantaged] - b[committing]);
}
