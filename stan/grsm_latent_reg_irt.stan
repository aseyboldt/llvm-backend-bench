// posteriordb grsm_latent_reg_irt, with the likelihood as one categorical_logit_glm
// (the original calls a rating scale function, a softmax of cumulative sums, response
// by response) and the item difficulties and thresholds as sum_to_zero_vectors (the
// original sets the last element to minus the sum of the others). The logit of
// category c is c * (alpha * theta - beta) minus the sum of the first c thresholds.
functions {
  matrix obtain_adjustments(matrix W) {
    real min_w;
    real max_w;
    int minmax_count;
    matrix[2, cols(W)] adj;
    adj[1, 1] = 0;
    adj[2, 1] = 1;
    if (cols(W) > 1) {
      for (k in 2 : cols(W)) {
        // remaining columns
        min_w = min(W[1 : rows(W), k]);
        max_w = max(W[1 : rows(W), k]);
        minmax_count = 0;
        for (j in 1 : rows(W)) {
          minmax_count = minmax_count + W[j, k] == min_w || W[j, k] == max_w;
        }
        if (minmax_count == rows(W)) {
          // if column takes only 2 values
          adj[1, k] = mean(W[1 : rows(W), k]);
          adj[2, k] = max_w - min_w;
        } else {
          // if column takes > 2 values
          adj[1, k] = mean(W[1 : rows(W), k]);
          adj[2, k] = sd(W[1 : rows(W), k]) * 2;
        }
      }
    }
    return adj;
  }
}
data {
  int<lower=1> I; // # items
  int<lower=1> J; // # persons
  int<lower=1> N; // # responses
  array[N] int<lower=1, upper=I> ii; // i for n
  array[N] int<lower=1, upper=J> jj; // j for n
  array[N] int<lower=0> y; // response for n; y in {0 ... m_i}
  int<lower=1> K; // # person covariates
  matrix[J, K] W; // person covariate matrix
}
transformed data {
  int m = max(y); // # steps
  matrix[2, K] adj = obtain_adjustments(W); // values for centering and scaling covariates
  matrix[J, K] W_adj; // centered and scaled covariates
  for (k in 1 : K) {
    W_adj[ : , k] = (W[ : , k] - adj[1, k]) / adj[2, k];
  }
  array[N] int category; // y as categories 1 ... m + 1
  for (n in 1 : N) {
    category[n] = y[n] + 1;
  }
  matrix[1, m + 1] steps = to_matrix(linspaced_row_vector(m + 1, 0, m));
}
parameters {
  vector<lower=0>[I] alpha;
  sum_to_zero_vector[I] beta;
  sum_to_zero_vector[m] kappa;
  vector[J] theta;
  vector[K] lambda_adj;
}
model {
  alpha ~ lognormal(1, 1);
  beta ~ normal(0, 3);
  kappa ~ normal(0, 3);
  theta ~ normal(W_adj * lambda_adj, 1.0);
  lambda_adj ~ student_t(3, 0, 1);
  category ~ categorical_logit_glm(to_matrix(theta[jj] .* alpha[ii] - beta[ii]),
                                   -append_row(0, cumulative_sum(kappa)), steps);
}
