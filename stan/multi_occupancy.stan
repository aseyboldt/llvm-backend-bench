// posteriordb multi_occupancy, with the likelihood vectorized (the original loops over
// species and sites, with a branch on whether the species was seen at the site) and the
// species effects declared as pairs (the original declares two vectors and copies them
// into pairs), their bivariate normal one call.
// A site where species i was seen adds log(psi_i) + binomial_logit(X | K, theta_i); one
// where it wasn't adds the log probability of an unoccupied or undetected site.
functions {
  matrix cov_matrix_2d(vector sigma, real rho) {
    matrix[2, 2] Sigma;
    Sigma[1, 1] = square(sigma[1]);
    Sigma[2, 2] = square(sigma[2]);
    Sigma[1, 2] = sigma[1] * sigma[2] * rho;
    Sigma[2, 1] = Sigma[1, 2];
    return Sigma;
  }
}
data {
  int<lower=1> J; // sites within region
  int<lower=1> K; // visits to sites
  int<lower=1> n; // observed species
  array[n, J] int<lower=0, upper=K> X; // visits when species i was detected at site j
  int<lower=n> S; // superpopulation size
}
transformed data {
  // the sites where each observed species was seen, and how many it wasn't seen at
  int n_seen = 0;
  vector[n] n_unseen = rep_vector(0, n);
  for (i in 1 : n) {
    for (j in 1 : J) {
      if (X[i, j] > 0) {
        n_seen += 1;
      } else {
        n_unseen[i] += 1;
      }
    }
  }
  array[n_seen] int seen_species;
  array[n_seen] int seen_count;
  {
    int pos = 1;
    for (i in 1 : n) {
      for (j in 1 : J) {
        if (X[i, j] > 0) {
          seen_species[pos] = i;
          seen_count[pos] = X[i, j];
          pos += 1;
        }
      }
    }
  }
}
parameters {
  real alpha; //  site-level occupancy
  real beta; //  site-level detection
  real<lower=0, upper=1> Omega; // availability of species
  real<lower=-1, upper=1> rho_uv; // correlation of (occupancy, detection)
  vector<lower=0>[2] sigma_uv; // sd of (occupancy, detection)
  array[S] vector[2] uv; // species-level (occupancy, detection)
}
transformed parameters {
  vector[S] logit_psi = to_vector(uv[ : , 1]) + alpha; // log odds  of occurrence
  vector[S] logit_theta = to_vector(uv[ : , 2]) + beta; // log odds of detection
}
model {
  // log probability of a site where the species wasn't seen, per species:
  // log(1 - psi + psi * (1 - theta)^K)
  vector[S] lp_unobserved = log1m_inv_logit(logit_psi)
                            + log1p_exp(logit_psi + K * log1m_inv_logit(logit_theta));

  // priors
  alpha ~ cauchy(0, 2.5);
  beta ~ cauchy(0, 2.5);
  sigma_uv ~ cauchy(0, 2.5);
  (rho_uv + 1) / 2 ~ beta(2, 2);
  uv ~ multi_normal(rep_vector(0, 2), cov_matrix_2d(sigma_uv, rho_uv));
  Omega ~ beta(2, 2);

  // likelihood: the observed species are available
  target += n * log(Omega);
  target += sum(log_inv_logit(logit_psi[seen_species]))
            + binomial_logit_lpmf(seen_count | K, logit_theta[seen_species])
            + dot_product(n_unseen, lp_unobserved[1 : n]);
  // the species never observed: unavailable, or available and unseen at every site,
  // log(1 - Omega + Omega * exp(J * lp_unobserved))
  target += (S - n) * log1m(Omega)
            + sum(log1p_exp(logit(Omega) + J * lp_unobserved[(n + 1) : S]));
}
