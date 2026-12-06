// pymc-examples stochastic volatility: latent Gaussian random walk on the log
// volatility, Student-t returns (PyMC's lam = exp(-2 v) is sigma = exp(v))
data {
  int<lower=2> T;
  vector[T] change;
}
parameters {
  real<lower=0> step_size;
  vector[T] volatility;
  real<lower=0> nu;
}
model {
  step_size ~ exponential(10);
  volatility[1] ~ normal(0, 100);
  volatility[2:T] ~ normal(volatility[1:(T - 1)], step_size);
  nu ~ exponential(0.1);
  change ~ student_t(nu, 0, exp(volatility));
}
