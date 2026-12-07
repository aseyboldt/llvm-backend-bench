// pymc-examples Statistical Rethinking lecture 15: gifts between households (Koster &
// Leckie) as Poisson counts in both directions of each dyad, with correlated dyad ties
// (reciprocity) and correlated giving and receiving tendencies of each household,
// both non-centered
data {
  int<lower=1> N_dyads;
  int<lower=1> N_households;
  array[N_dyads] int<lower=1, upper=N_dyads> dyad;
  array[N_dyads] int<lower=1, upper=N_households> household_A;
  array[N_dyads] int<lower=1, upper=N_households> household_B;
  array[N_dyads] int<lower=0> gifts_AB;
  array[N_dyads] int<lower=0> gifts_BA;
}
parameters {
  real alpha;
  // ties: A -> B and B -> A
  cholesky_factor_corr[2] L_corr_T;
  vector<lower=0>[2] sd_T;
  matrix[N_dyads, 2] z_T;
  // households: giving and receiving
  cholesky_factor_corr[2] L_corr_GR;
  vector<lower=0>[2] sd_GR;
  matrix[N_households, 2] z_GR;
}
model {
  matrix[N_dyads, 2] T = z_T * diag_pre_multiply(sd_T, L_corr_T)';
  matrix[N_households, 2] GR = z_GR * diag_pre_multiply(sd_GR, L_corr_GR)';

  alpha ~ std_normal();
  L_corr_T ~ lkj_corr_cholesky(2);
  sd_T ~ exponential(1);
  to_vector(z_T) ~ std_normal();
  L_corr_GR ~ lkj_corr_cholesky(2);
  sd_GR ~ exponential(1);
  to_vector(z_GR) ~ std_normal();

  gifts_AB ~ poisson_log(alpha + T[dyad, 1] + GR[household_A, 1] + GR[household_B, 2]);
  gifts_BA ~ poisson_log(alpha + T[dyad, 2] + GR[household_B, 1] + GR[household_A, 2]);
}
