// pymc-examples probabilistic matrix factorization (MovieLens 100k): Gaussian
// user and movie factors, Gaussian likelihood on the observed ratings only
data {
  int<lower=1> N;  // observed ratings
  int<lower=1> n_users;
  int<lower=1> n_movies;
  int<lower=1> D;  // latent factors
  array[N] int<lower=1, upper=n_users> user;
  array[N] int<lower=1, upper=n_movies> movie;
  vector[N] rating;
  real<lower=0> sigma_u;
  real<lower=0> sigma_v;
  real<lower=0> sigma;
}
parameters {
  matrix[n_users, D] U;
  matrix[n_movies, D] V;
}
model {
  to_vector(U) ~ normal(0, sigma_u);
  to_vector(V) ~ normal(0, sigma_v);
  rating ~ normal(rows_dot_product(U[user], V[movie]), sigma);
}
