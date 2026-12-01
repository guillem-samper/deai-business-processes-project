# Part 7 explanation examples

Illustrative selected cases; raw LLM text requires fidelity review.

## adult.test:5953 (confident_error)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 99.8%. Among the largest contributions, relationship Own-child pushes toward at most $50K; marital status Never-married pushes toward at most $50K; occupation Other-service pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts an income of at most $50K with a high probability of 99.8%. The top contributors are those who have a child (categorical relationship Own-child) and are never married (marital status Never-married). These individuals are more likely to earn less than $50K compared to those in other categories.

## adult.test:10408 (confident_error)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 99.8%. Among the largest contributions, relationship Own-child pushes toward at most $50K; marital status Never-married pushes toward at most $50K; weekly working hours pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts an income of at most $50K with a high probability of 99.78%. The top contributors are those who have never been married (log odds contribution: -1.13) and work less than 7 hours per week (log odds contribution: -0.70). These factors suggest that individuals in these categories may earn their income below or at most $50K.

## adult.test:14297 (confident_correct)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 100.0%. Among the largest contributions, education level pushes toward at most $50K; occupation Priv-house-serv pushes toward at most $50K; weekly working hours pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts an income of at most $50K with a high probability of 99.99%. The top contributors are those who have completed higher education (education level), work in the Priv-house-serv occupation (occupation Priv-house-serv), and have worked less than 8 hours per week (weekly working hours). These factors contribute towards earning between $50K and $100K.

## adult.test:3605 (confident_error)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 100.0%. Among the largest contributions, capital gain pushes toward above $50K; native country South pushes toward at most $50K; weekly working hours pushes toward above $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts that an individual earning more than $50,000 per year has a high probability of being from South America (99.999%). The top contributor indicates that individuals in South America are more likely to earn above $50,000 compared to those in other regions.

## adult.test:4387 (confident_error)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 97.6%. Among the largest contributions, capital gain pushes toward above $50K; marital status Never-married pushes toward at most $50K; education level pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts that an individual earning more than $50,000 per year has a high probability of being classified as having a higher income category (e.g., "above $50K"). The top contributor indicates that individuals with a lower education level are more likely to earn less than $50,000 per year, while those with a higher education level have a higher likelihood of earning more than $50,000 per year.

## adult.test:6295 (confident_correct)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 100.0%. Among the largest contributions, capital gain pushes toward above $50K; education level pushes toward above $50K; marital status Married-civ-spouse pushes toward above $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts that an individual earning more than $50,000 per year has a high probability of being classified as above $50K. The top contributor in this direction is capital gains, with a log-odds contribution of 30.53. Additionally, education level contributes positively (1.62) and marital status contributes negatively (1.32).

## adult.test:11315 (near_boundary)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 50.0%. Among the largest contributions, marital status Married-civ-spouse pushes toward above $50K; capital gain pushes toward above $50K; sex Female pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts that an individual with a high income of over $50K has a higher likelihood of being married-civ-spouse (probability 0.5000) compared to those earning less than $50K (probability 0.5000). The top contributor in terms of income direction is towards above $50K, indicating that individuals with higher incomes are more likely to be married-civ-spouse. Additionally, there is a positive association between capital gains and income, suggesting that higher-income earners tend to have greater wealth accumulation. Lastly, there is a negative association between gender and income, implying that men generally earn less than women.

## adult.test:7079 (near_boundary)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 50.0%. Among the largest contributions, marital status Married-civ-spouse pushes toward above $50K; capital loss pushes toward above $50K; sex Male pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Local LLM output:** The model predicts an income of at most $50K with a probability of 0.500157. The top contributors are those who are married-civ-spouse (probability = 1.325) and have positive capital losses (probability = 1.137). These individuals are more likely to earn less than $50K but still within the range of incomes above $50K.
