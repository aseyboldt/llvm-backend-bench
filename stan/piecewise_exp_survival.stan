// pymc-examples time to attrition: piecewise-constant hazard (Cox-type) model fit as a
// Poisson regression on employee-months. Months an employee wasn't at risk contribute
// nothing, so only the at-risk cells are kept.
data {
  int<lower=1> N;  // at-risk employee-intervals
  int<lower=1> P;
  int<lower=1> n_intervals;
  int<lower=1> n_employees;
  array[N] int<lower=1, upper=n_employees> employee;
  array[N] int<lower=1, upper=n_intervals> interval;
  vector<lower=0>[N] exposure;
  array[N] int<lower=0, upper=1> quit;
  matrix[n_employees, P] X;
}
transformed data {
  vector[N] log_exposure = log(exposure);
}
parameters {
  vector<lower=0>[n_intervals] lambda0;
  vector[P] beta;
}
model {
  vector[n_employees] eta = X * beta;
  lambda0 ~ gamma(0.01, 0.01);
  beta ~ std_normal();
  quit ~ poisson_log(log_exposure + eta[employee] + log(lambda0[interval]));
}
