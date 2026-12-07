// pymc-examples mixed logit of cracker brand choice (sunshine, keebler, nabisco,
// private label): utilities from display, feature and price, with brand intercepts and
// individual taste deviations. As in the PyMC model, the private label has no intercept
// and takes nabisco's individual deviation, which leaves alpha[4] and the fourth column
// of beta_individual to their priors.
data {
  int<lower=1> N;
  int<lower=1> n_individuals;
  array[N] int<lower=1, upper=n_individuals> person;
  array[N] int<lower=1, upper=4> choice;
  matrix[N, 4] disp;
  matrix[N, 4] feat;
  matrix[N, 4] price;
}
transformed data {
  array[4] int deviation = {1, 2, 3, 3}; // the column of beta_individual for each brand
}
parameters {
  real beta_feat;
  real beta_disp;
  real beta_price;
  vector[4] alpha;
  matrix[n_individuals, 4] beta_individual;
}
model {
  matrix[N, 4] utility = rep_matrix(append_row(alpha[1 : 3], 0)', N)
                         + beta_individual[person, deviation]
                         + beta_disp * disp + beta_feat * feat + beta_price * price;

  beta_feat ~ std_normal();
  beta_disp ~ std_normal();
  beta_price ~ std_normal();
  alpha ~ std_normal();
  to_vector(beta_individual) ~ normal(0, 0.1);
  for (n in 1 : N) {
    choice[n] ~ categorical_logit(utility[n]');
  }
}
