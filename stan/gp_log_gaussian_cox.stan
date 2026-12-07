// pymc-examples log-Gaussian Cox process of sea anemone locations: counts in a grid of
// cells are Poisson with a log intensity that is a latent GP (Matern 5/2 in two
// dimensions, constant mean) over the cell centres, non-centered
data {
  int<lower=1> N; // cells
  array[N] vector[2] centroid;
  array[N] int<lower=0> counts;
  real<lower=0> area; // of a cell
}
parameters {
  real mu;
  real<lower=25, upper=300> rho; // uniform prior
  real<lower=0> variance;
  vector[N] z;
}
model {
  // the 1e-6 jitter as in PyMC's latent GP
  matrix[N, N] L = cholesky_decompose(add_diag(gp_matern52_cov(centroid, sqrt(variance), rho),
                                               1e-6));
  mu ~ normal(0, 3);
  variance ~ inv_gamma(1, 1);
  z ~ std_normal();
  counts ~ poisson_log(log(area) + mu + L * z);
}
