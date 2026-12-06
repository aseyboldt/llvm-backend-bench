// pymc-examples linear SDE dx = -l x dt + s^2 dW, discretized with Euler-Maruyama, the
// latent path observed with small Gaussian noise
data {
  int<lower=2> N;
  real<lower=0> dt;
  vector[N] z;
}
parameters {
  real<lower=0> l;
  real<lower=0.005, upper=0.5> s;
  vector[N] xh;
}
model {
  l ~ cauchy(0, 1);
  xh[1] ~ normal(0, 100);
  xh[2:N] ~ normal(xh[1:(N - 1)] * (1 - l * dt), sqrt(dt) * square(s));
  z ~ normal(xh, 5e-3);
}
