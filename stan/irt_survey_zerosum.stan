// Explanatory IRT for a survey: per question, zero-sum demographic effects (6 main
// effects, their 15 pairwise interactions, and 12 effects of continuous inputs that
// vary by demographic level), a one-factor latent trait, and a stereotype-ordinal
// categorical likelihood. (pymc-model-catalogue irt_survey_zerosum_categorical)
data {
  int<lower=1> N;  // respondents
  int<lower=1> G;  // questions
  int<lower=2> K;  // scale points
  int<lower=2> L;  // levels per demographic
  int<lower=1> C;  // continuous inputs
  int<lower=1> P;  // powers of each continuous input
  array[6, N] int<lower=1, upper=L> code;  // demographic levels
  matrix[N, C * P] feats;  // input^1, input^2, ... per continuous input
  array[N, G] int<lower=1, upper=K> y;
}
transformed data {
  int n_pairs = 15;
  // level of each pairwise interaction, in the order of itertools.combinations
  array[n_pairs, N] int pair_code;
  {
    int t = 1;
    for (d1 in 1:5) {
      for (d2 in (d1 + 1):6) {
        for (n in 1:N) pair_code[t, n] = (code[d1, n] - 1) * L + code[d2, n];
        t += 1;
      }
    }
  }
}
parameters {
  vector<lower=0>[6] sd_main;
  array[6, G] sum_to_zero_vector[L] a_main;
  vector<lower=0>[n_pairs] sd_pair;
  array[n_pairs, G] sum_to_zero_vector[L * L] a_pair;
  vector<lower=0>[6 * C] sd_by_level;  // input c, demographic d at (c - 1) * 6 + d
  array[6 * C, P, G] sum_to_zero_vector[L] a_by_level;
  matrix[C * P, G] b_cont;
  matrix<lower=0>[C * P, G] sd_cont;
  vector[G - 1] f_loadings;
  real<lower=0> f_sd;
  vector[N] f_scores;
  array[G] simplex[K - 1] phi_diffs;
  array[G] sum_to_zero_vector[K] alpha;
}
model {
  matrix[N, G] mu = feats * (sd_cont .* b_cont)
                    + (f_sd * f_scores) * append_row(1, f_loadings)';
  for (g in 1:G) {
    for (d in 1:6) {
      mu[:, g] += sd_main[d] * a_main[d, g][code[d]];
    }
    for (t in 1:n_pairs) {
      mu[:, g] += sd_pair[t] * a_pair[t, g][pair_code[t]];
    }
    for (c in 1:C) {
      for (d in 1:6) {
        int t = (c - 1) * 6 + d;
        for (p in 1:P) {
          mu[:, g] += sd_by_level[t] * a_by_level[t, p, g][code[d]]
                      .* feats[:, (c - 1) * P + p];
        }
      }
    }
  }

  sd_main ~ normal(0, 0.3);
  sd_pair ~ normal(0, 0.3);
  sd_by_level ~ normal(0, 0.3);
  to_vector(sd_cont) ~ normal(0, 0.3);
  for (g in 1:G) {
    for (d in 1:6) a_main[d, g] ~ std_normal();
    for (t in 1:n_pairs) a_pair[t, g] ~ std_normal();
    for (t in 1:(6 * C)) for (p in 1:P) a_by_level[t, p, g] ~ std_normal();
    alpha[g] ~ normal(0, 2);
  }
  to_vector(b_cont) ~ std_normal();
  f_loadings ~ std_normal();
  f_sd ~ std_normal();
  f_scores ~ std_normal();
  // phi_diffs ~ dirichlet(1): uniform on the simplex

  for (g in 1:G) {
    // logits alpha + phi * mu: one stereotype-ordinal score per respondent
    y[:, g] ~ categorical_logit_glm(to_matrix(mu[:, g]), alpha[g],
                                    to_matrix(append_row(0, cumulative_sum(phi_diffs[g])), 1, K));
  }
}
