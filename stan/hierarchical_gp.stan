// posteriordb hierarchical_gp, with the likelihood vectorized (the original computes
// the mean observation by observation) and generated quantities left out
data {
  int<lower=1> N;
  int<lower=1> N_states;
  int<lower=1> N_regions;
  int<lower=1> N_years_obs;
  int<lower=1> N_years;
  array[N_states] int<lower=1> state_region_ind;
  array[N] int<lower=1, upper=50> state_ind;
  array[N] int<lower=1, upper=10> region_ind;
  array[N] int<lower=1> year_ind;
  //vector<lower=0>[N] turnout_weight;
  vector<lower=0, upper=1>[N] y;
}
transformed data {
  array[N_years] real years;
  vector[17] counts;
  
  for (t in 1 : N_years) {
    years[t] = t;
  }
  for (i in 1 : 17) {
    counts[i] = 2;
  }
  // positions of (year, region) and (year, state) in the column-major GP matrices
  array[N] int region_cell;
  array[N] int state_cell;
  for (n in 1 : N) {
    region_cell[n] = (region_ind[n] - 1) * N_years + year_ind[n];
    state_cell[n] = (state_ind[n] - 1) * N_years + year_ind[n];
  }
}
parameters {
  matrix[N_years, N_regions] GP_region_std;
  matrix[N_years, N_states] GP_state_std;
  vector[N_years_obs] year_std;
  vector[N_states] state_std;
  vector[N_regions] region_std;
  real<lower=0> tot_var;
  simplex[17] prop_var;
  real mu;
  
  real<lower=0> length_GP_region_long;
  real<lower=0> length_GP_state_long;
  real<lower=0> length_GP_region_short;
  real<lower=0> length_GP_state_short;
}
transformed parameters {
  matrix[N_years, N_regions] GP_region;
  matrix[N_years, N_states] GP_state;
  
  vector[N_years_obs] year_re;
  vector[N_states] state_re;
  vector[N_regions] region_re;
  vector[17] vars;
  
  real sigma_year;
  real sigma_region;
  vector[10] sigma_state;
  
  real sigma_error_state_2;
  
  real sigma_GP_region_long;
  real sigma_GP_state_long;
  real sigma_GP_region_short;
  real sigma_GP_state_short;
  
  vars = 17 * prop_var * tot_var;
  sigma_year = sqrt(vars[1]);
  sigma_region = sqrt(vars[2]);
  for (i in 1 : 10) {
    sigma_state[i] = sqrt(vars[i + 2]);
  }
  
  sigma_GP_region_long = sqrt(vars[13]);
  sigma_GP_state_long = sqrt(vars[14]);
  sigma_GP_region_short = sqrt(vars[15]);
  sigma_GP_state_short = sqrt(vars[16]);
  sigma_error_state_2 = sqrt(vars[17]);
  
  region_re = sigma_region * region_std;
  year_re = sigma_year * year_std;
  state_re = sigma_state[state_region_ind] .* state_std;
  
  {
    matrix[N_years, N_years] cov_region;
    matrix[N_years, N_years] cov_state;
    matrix[N_years, N_years] L_cov_region;
    matrix[N_years, N_years] L_cov_state;
    // replace cov_exp_quad with gp_exp_quad_cov. What is the difference?
    cov_region = gp_exp_quad_cov(years, sigma_GP_region_long,
                                 length_GP_region_long)
                 + gp_exp_quad_cov(years, sigma_GP_region_short,
                                   length_GP_region_short);
    cov_state = gp_exp_quad_cov(years, sigma_GP_state_long,
                                length_GP_state_long)
                + gp_exp_quad_cov(years, sigma_GP_state_short,
                                  length_GP_state_short);
    for (year in 1 : N_years) {
      cov_region[year, year] = cov_region[year, year] + 1e-6;
      cov_state[year, year] = cov_state[year, year] + 1e-6;
    }
    
    L_cov_region = cholesky_decompose(cov_region);
    L_cov_state = cholesky_decompose(cov_state);
    GP_region = L_cov_region * GP_region_std;
    GP_state = L_cov_state * GP_state_std;
  }
}
model {
  y ~ normal(mu + year_re[year_ind] + state_re[state_ind] + region_re[region_ind]
             + to_vector(GP_region)[region_cell] + to_vector(GP_state)[state_cell],
             sigma_error_state_2); //* turnout_weight);

  to_vector(GP_region_std) ~ normal(0, 1);
  to_vector(GP_state_std) ~ normal(0, 1);
  year_std ~ normal(0, 1);
  state_std ~ normal(0, 1);
  region_std ~ normal(0, 1);
  mu ~ normal(.5, .5);
  tot_var ~ gamma(3, 3);
  prop_var ~ dirichlet(counts);
  length_GP_region_long ~ weibull(30, 8);
  length_GP_state_long ~ weibull(30, 8);
  length_GP_region_short ~ weibull(30, 3);
  length_GP_state_short ~ weibull(30, 3);
}
