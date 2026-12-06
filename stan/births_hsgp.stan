// pymc-examples GP births (model 3): Hilbert-space approximate GPs for a slow trend
// (squared exponential) and a yearly periodic component, plus day-of-week effects.
// The bases are computed once from the data, as in Riutort-Mayol et al. (2022).
functions {
  // Dirichlet eigenfunctions on [-L, L]
  matrix phi_eq(vector x, real L, int m) {
    matrix[rows(x), m] phi;
    for (j in 1:m) {
      phi[:, j] = sin(j * pi() / (2 * L) * (x + L)) / sqrt(L);
    }
    return phi;
  }
  // sqrt of the spectral density of amplitude * ExpQuad(ls) at the eigenvalues
  vector sqrt_spd_eq(real amplitude, real ls, real L, int m) {
    vector[m] omega = linspaced_vector(m, 1, m) * pi() / (2 * L);
    return sqrt(amplitude * sqrt(2 * pi()) * ls * exp(-0.5 * square(ls * omega)));
  }
  // sqrt of the series coefficients of the periodic kernel, q_0 = I_0(a) e^-a,
  // q_j = 2 I_j(a) e^-a, a = 1 / (4 ls^2)
  vector sqrt_q_periodic(real ls, int m) {
    real a = inv(4 * square(ls));
    vector[m] log_q;
    for (j in 0:(m - 1)) {
      log_q[j + 1] = log_modified_bessel_first_kind(j, a) - a + (j > 0 ? log2() : 0);
    }
    return exp(0.5 * fmax(log_q, log(2.2250738585072014e-308)));  // floored like PyMC
  }
}
data {
  int<lower=1> N;
  vector[N] t;  // normalized time
  array[N] int<lower=0, upper=6> day_of_week;  // 0 = Monday
  vector[N] y;  // normalized log births relative to 100
  real<lower=0> time_std;
  int<lower=1> m_trend;
  real<lower=1> c_trend;
  int<lower=1> m_year;
}
transformed data {
  vector[N] ts = t - (max(t) + min(t)) / 2;
  real L = c_trend * (max(ts) - min(ts)) / 2;
  matrix[N, m_trend] phi_trend = phi_eq(ts, L, m_trend);
  real period = 365.25 / time_std;
  matrix[N, m_year] phi_cos;
  matrix[N, m_year - 1] phi_sin;
  for (j in 0:(m_year - 1)) {
    phi_cos[:, j + 1] = cos(j * 2 * pi() / period * ts);
    if (j > 0) phi_sin[:, j] = sin(j * 2 * pi() / period * ts);
  }
  array[N] int dow = day_of_week;
  for (n in 1:N) dow[n] += 1;
}
parameters {
  real<lower=0> amplitude_trend;
  real<lower=0> ls_trend;
  vector[m_trend] f_trend_hsgp_coeffs;
  real<lower=0> amplitude_year_periodic;
  real<lower=0> ls_year_periodic;
  vector[2 * m_year - 1] f_year_periodic_hsgp_coeffs_;
  vector[6] b_day_of_week_no_monday;
  real<lower=0> sigma;
}
model {
  vector[m_year] q = amplitude_year_periodic * sqrt_q_periodic(ls_year_periodic, m_year);
  vector[N] f_trend = phi_trend
                      * (sqrt_spd_eq(amplitude_trend, ls_trend, L, m_trend)
                         .* f_trend_hsgp_coeffs);
  vector[N] f_year = phi_cos * (q .* f_year_periodic_hsgp_coeffs_[1:m_year])
                     + phi_sin * (q[2:m_year] .* f_year_periodic_hsgp_coeffs_[(m_year + 1):]);
  vector[7] b_day_of_week = append_row(0, b_day_of_week_no_monday);

  amplitude_trend ~ normal(0, 1);
  ls_trend ~ lognormal(log(700 / time_std), 1);
  f_trend_hsgp_coeffs ~ std_normal();
  amplitude_year_periodic ~ normal(0, 1);
  ls_year_periodic ~ lognormal(log(7000 / time_std), 1);
  f_year_periodic_hsgp_coeffs_ ~ std_normal();
  b_day_of_week_no_monday ~ std_normal();
  sigma ~ normal(0, 0.5);
  y ~ normal(f_trend + f_year + b_day_of_week[dow], sigma);
}
