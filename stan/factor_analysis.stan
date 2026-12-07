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
}
parameters {
  vector<lower=0>[K] W_z; // increments of the loading matrix's diagonal
  vector[n_od] W_b; // the loadings below the diagonal, row by row
  matrix[K, N] F;
  real<lower=0> sigma;
}
model {
  matrix[D, K] W = rep_matrix(0, D, K);
  {
    int pos = 1;
    for (i in 1 : D) {
      for (j in 1 : min(i - 1, K)) {
        W[i, j] = W_b[pos];
        pos += 1;
      }
    }
  }
  for (j in 1 : K) {
    W[j, j] = 1;
  }
  W = diag_post_multiply(W, cumulative_sum(W_z));

  W_z ~ std_normal();
  W_b ~ std_normal();
  to_vector(F) ~ std_normal();
  sigma ~ std_normal();
  to_vector(Y) ~ normal(to_vector(W * F), sigma);
}
