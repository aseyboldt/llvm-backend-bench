// pymc-examples rugby analytics: hierarchical Poisson model of Six Nations scores,
// team attack/defence effects centred by subtracting their mean
data {
  int<lower=1> N;  // matches
  int<lower=1> T;  // teams
  array[N] int<lower=1, upper=T> home_team;
  array[N] int<lower=1, upper=T> away_team;
  array[N] int<lower=0> home_score;
  array[N] int<lower=0> away_score;
}
parameters {
  real home;
  real<lower=0> sd_att;
  real<lower=0> sd_def;
  real intercept;
  vector[T] atts_star;
  vector[T] defs_star;
}
transformed parameters {
  vector[T] atts = atts_star - mean(atts_star);
  vector[T] defs = defs_star - mean(defs_star);
}
model {
  home ~ normal(0, 1);
  sd_att ~ normal(0, 2);
  sd_def ~ normal(0, 2);
  intercept ~ normal(3, 1);
  atts_star ~ normal(0, sd_att);
  defs_star ~ normal(0, sd_def);
  home_score ~ poisson_log(intercept + home + atts[home_team] + defs[away_team]);
  away_score ~ poisson_log(intercept + atts[away_team] + defs[home_team]);
}
