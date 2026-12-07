// posteriordb ldaK5, with the likelihood vectorized: each word's mixture over the
// topics is summed on the probability scale, for all words at once (the original
// takes a log_sum_exp of the topic log probabilities word by word)
data {
  int<lower=2> V; // num words
  int<lower=1> M; // num docs
  int<lower=1> N; // total word instances
  array[N] int<lower=1, upper=V> w; // word n
  array[N] int<lower=1, upper=M> doc; // doc ID for word n
  vector<lower=0>[5] alpha; // topic prior
  vector<lower=0>[V] beta; // word prior
}
parameters {
  array[M] simplex[5] theta; // topic dist for doc m
  array[5] simplex[V] phi; // word dist for topic k
}
model {
  matrix[M, 5] doc_topic;
  matrix[V, 5] word_topic;
  for (m in 1 : M) {
    theta[m] ~ dirichlet(alpha);
    doc_topic[m] = theta[m]';
  }
  for (k in 1 : 5) {
    phi[k] ~ dirichlet(beta);
    word_topic[ : , k] = phi[k];
  }
  target += sum(log(rows_dot_product(doc_topic[doc], word_topic[w])));
}
