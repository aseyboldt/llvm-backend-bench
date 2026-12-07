// pymc-examples malaria prevalence in Gambian villages: binomial regression on
// standardized elevation plus a spatial Hilbert-space approximate GP (Matern 3/2,
// 40 x 40 basis functions) over longitude and latitude
functions {
  // the Matern 3/2 spectral density in two dimensions, at squared frequencies omega_sq
  vector matern32_spd_2d(vector omega_sq, real ell) {
    return 6 * pi() * pow(3, 1.5) * square(ell) * pow(3 + square(ell) * omega_sq, -2.5);
  }
}
data {
  int<lower=1> N;
  matrix[N, 2] X;
  vector[N] elevation;
  array[N] int<lower=0> n;
  array[N] int<lower=0> pos;
  array[2] int<lower=1> m; // basis functions per dimension
  real<lower=1> c; // boundary factor
}
transformed data {
  int M = m[1] * m[2];
  // Laplacian eigenfunctions on [-L, L]^2 (Dirichlet boundary) around the centred
  // inputs; basis function (a, b) is column a + (b - 1) * m[1]
  matrix[N, M] phi;
  vector[M] omega_sq;
  {
    array[2] matrix[N, max(m)] phi_d;
    array[2] vector[max(m)] omega_d;
    for (d in 1 : 2) {
      vector[N] x = X[ : , d] - (max(X[ : , d]) + min(X[ : , d])) / 2;
      real L = c * (max(x) - min(x)) / 2;
      omega_d[d][1 : m[d]] = pi() * linspaced_vector(m[d], 1, m[d]) / (2 * L);
      phi_d[d][ : , 1 : m[d]] = sin((x + L) * omega_d[d][1 : m[d]]') / sqrt(L);
    }
    for (b in 1 : m[2]) {
      for (a in 1 : m[1]) {
        int j = a + (b - 1) * m[1];
        phi[ : , j] = phi_d[1][ : , a] .* phi_d[2][ : , b];
        omega_sq[j] = square(omega_d[1][a]) + square(omega_d[2][b]);
      }
    }
  }
}
parameters {
  real<lower=0> ls;
  vector[M] s_hsgp_coeffs;
  real beta_0;
  real beta_1;
}
model {
  vector[N] s = phi * (sqrt(matern32_spd_2d(omega_sq, ls)) .* s_hsgp_coeffs);

  ls ~ gamma(16, 0.8); // mean 20, sd 5
  s_hsgp_coeffs ~ std_normal();
  beta_0 ~ std_normal();
  beta_1 ~ std_normal();
  pos ~ binomial_logit(n, beta_0 + beta_1 * elevation + s);
}
