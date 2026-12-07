// pymc-examples factor analysis, identified parametrization: the loadings are lower
// block-triangular with a positive, increasing diagonal (the cumulative sum of positive
// increments), the factors standard normal
data {
  int<lower=1> N; // rows
  int<lower=1> D; // observed columns
  int<lower=1, upper=D> K; // factors
  matrix[D, N] Y;
}
transformed data {
  int n_od = K * D - (K * (K - 1)) %/% 2 - K; // free loadings below the diagonal
  // their positions in the column-major D x K loading matrix, row by row, and the
  // diagonal's
  array[n_od] int below;
  array[K] int diag;
  {
    int pos = 1;
    for (i in 1 : D) {
      for (j in 1 : min(i - 1, K)) {
        below[pos] = (j - 1) * D + i;
        pos += 1;
      }
    }
    for (j in 1 : K) {
      diag[j] = (j - 1) * D + j;
    }
  }
}
parameters {
  vector<lower=0>[K] W_z; // increments of the loading matrix's diagonal
  vector[n_od] W_b; // the loadings below the diagonal, row by row
  matrix[K, N] F;
  real<lower=0> sigma;
}
model {
  vector[D * K] w = rep_vector(0, D * K);
  w[below] = W_b;
  w[diag] = rep_vector(1, K);
  matrix[D, K] W = diag_post_multiply(to_matrix(w, D, K), cumulative_sum(W_z));

  W_z ~ std_normal();
  W_b ~ std_normal();
  to_vector(F) ~ std_normal();
  sigma ~ std_normal();
  to_vector(Y) ~ normal(to_vector(W * F), sigma);
}
