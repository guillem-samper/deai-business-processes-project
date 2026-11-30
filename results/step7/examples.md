# Part 7 explanation examples

The deterministic reference is computed from the classifier evidence. Experimental LLM drafts may contain factual errors and are not verified explanations. Illustrative selected cases; percentages are rounded, not guarantees.

## adult.test:5953 (confident_error)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 99.8%. Among the largest contributions, being recorded as a child of the householder pushes toward at most $50K; the marital status category Never-married pushes toward at most $50K; the Other-service occupation category pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts income at most $50K with an estimated probability of 99.8%, reflecting factors such as being recorded as a child of the householder, marital status, and other service occupations pushing towards this level. The model's predictions are influenced by these factors, but they do not imply causation between individuals' characteristics and their incomes.

## adult.test:10408 (confident_error)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 99.8%. Among the largest contributions, being recorded as a child of the householder pushes toward at most $50K; the marital status category Never-married pushes toward at most $50K; weekly working hours pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts income at most $50K with an estimated probability of 99.8%, suggesting it favors individuals earning less than $50K. Among factors contributing to this prediction, being recorded as a child of the householder pushes towards at most $50K; the marital status category Never-married pushes toward at most $50K; and weekly working hours pushes toward at most $50K. The other factors and the model intercept also influence the outcome. Age and sex were randomized for privacy. This description highlights model associations rather than direct causes of income.

## adult.test:14297 (confident_correct)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 100.0%. Among the largest contributions, education level pushes toward at most $50K; the private-household service occupation category pushes toward at most $50K; weekly working hours pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts income at most $50K with an estimated probability of 100.0%, indicating it favors individuals earning less than $50K. Among factors contributing to this prediction, education level (at most $50K) and private-household service occupation (at most $50K) are significant contributors. Weekly working hours (at most $50K) and age and sex (randomly assigned) influence the outcome. The model's predictions are based on these factors rather than direct comparisons between individuals.

## adult.test:3605 (confident_error)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 100.0%. Among the largest contributions, capital gain pushes toward above $50K; native country South pushes toward at most $50K; weekly working hours pushes toward above $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts higher incomes up to $50K with an estimated probability of 100%, reflecting factors such as capital gains, native country, weekly working hours, and other contributing variables. The model's predictions are influenced by these factors, but they do not imply causation between individuals' characteristics and their income levels.

## adult.test:4387 (confident_error)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 97.6%. Among the largest contributions, capital gain pushes toward above $50K; the marital status category Never-married pushes toward at most $50K; education level pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts income over $50K with an estimated probability of 97.6%, indicating capital gains are more likely than other factors. Marital status never-married contributes most significantly, while education levels push towards lower incomes. These factors influence the overall prediction but do not imply causality. The model's predictions are based on randomization and do not provide guarantees.

## adult.test:6295 (confident_correct)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 100.0%. Among the largest contributions, capital gain pushes toward above $50K; education level pushes toward above $50K; the marital status category Married-civ-spouse pushes toward above $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts higher than average income with a 100% confidence level. Among factors contributing to this outcome, capital gains are most significant (above $50K), followed by education level (above $50K) and marital status (Married-civ-spouse). The model also considers other variables but does not make causal claims. Age and sex were randomly assigned for privacy reasons.

## adult.test:11315 (near_boundary)

True class (audit only): 0 (1 means >50K).

**Deterministic reference:** The model predicts income above $50K with an estimated probability of 50.0%. Among the largest contributions, the marital status category Married-civ-spouse pushes toward above $50K; capital gain pushes toward above $50K; the randomized sex category Female pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts income over $50K with an estimated probability of 50%, indicating it favors higher incomes among factors such as marital status (Married-civ-spouse) and capital gains (capital gain). The randomized sex category (Female) contributes significantly towards lower incomes, while other factors like age and gender are less influential.

## adult.test:7079 (near_boundary)

True class (audit only): 1 (1 means >50K).

**Deterministic reference:** The model predicts income at most $50K with an estimated probability of 50.0%. Among the largest contributions, the marital status category Married-civ-spouse pushes toward above $50K; capital loss pushes toward above $50K; the randomized sex category Male pushes toward at most $50K. Other contributions and the model intercept also affect the result. Age and sex were randomized for privacy. This describes model associations, not causes of income; its probability is not a guarantee.

**Experimental LLM draft (may contain factual errors):** The model predicts income at most $50K with an estimated probability of 50.0%, among which Marital-status-Civ-Spouse pushes toward above $50K, Capital-loss pushes toward above $50K, and Randomized-sex-Male pushes toward at most $50K. The other factors and model intercept also influence the outcome.
