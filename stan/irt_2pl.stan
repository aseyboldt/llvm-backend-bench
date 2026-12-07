// posteriordb irt_2pl, with the likelihood as one statement (the original has one per
// item)
data {
  int<lower=0> I;
  int<lower=0> J;
  array[I, J] int<lower=0, upper=1> y;
}
parameters {
  real<lower=0> sigma_theta;
  vector[J] theta;
  
  real<lower=0> sigma_a;
  vector<lower=0>[I] a;
  
  real mu_b;
  real<lower=0> sigma_b;
  vector[I] b;
}
model {
  sigma_theta ~ cauchy(0, 2);
  theta ~ normal(0, sigma_theta);
  
  sigma_a ~ cauchy(0, 2);
  a ~ lognormal(0, sigma_a);
  
  mu_b ~ normal(0, 5);
  sigma_b ~ cauchy(0, 2);
  b ~ normal(mu_b, sigma_b);
  
  // column i: item i's logits; column-major order matches y's row-major one
  to_array_1d(y) ~ bernoulli_logit(to_vector((rep_matrix(theta, I) - rep_matrix(b', J))
                                             .* rep_matrix(a', J)));
}


