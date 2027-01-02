# Changelog

All notable changes to `irtree` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed (covariates in `IRTree`)
- `IRTree` stopped with `TypeError: 'bool' object is not iterable` when a node took every
  covariate of a kind (`person_cov=True`, `item_cov=True` or `pi_cov=True`), as the user
  guide describes. It also refused valid column indices when the covariates came from
  `expand_data` without names, and a selection given as a NumPy array. `irtree_fit` was
  not affected.

### Fixed (item coefficients when locations are correlated across nodes)
- With item covariates and locations correlated across nodes, the item coefficients
  barely moved, at probit and logit nodes: the step that moves a coefficient together
  with the locations skipped these models. In a 2PL fit with 1,000 persons, 20 items
  and three nodes, the coefficients went from 4 to 3,735 effective draws out of 4,000,
  in the same time. All the coefficients of a correlation group are now drawn together
  (full conditionals §5.3). Rerun such fits: their estimates and intervals could be off.
- The common scale of traits and slopes (§5.6) now also moves when slopes or locations
  are correlated across nodes. The gain is small under the default priors.
- The same seed gives different draws for these models. All others give the same draws
  as before.

### Changed (matplotlib)
- The plots need matplotlib 3.7 or later (was 3.6). On 3.6 the category count plot of
  `fit.ppmc()` stopped with an `IndexError`.

### Tests
- `test_unit_conditionals.py` compares every Gibbs draw with its full conditional, derived
  from the model. The 3PL guessing indicators and lower asymptotes, the variances, the
  bounded locations, the draws of missing covariate values and the inverse-Wishart draw
  had no direct test. `test_invariants.py` and `test_identifiability.py` are the
  pytest forms of notebooks 20 and 30. `docs/TESTING.md` listed all three as done, but
  they were not in the repository.

### Fixed (bounded draws in `gibbs_samplers`)
- `gibbs_b` and `gibbs_theta_correlated` called directly with `prior_lower` or
  `prior_upper` could return values outside the bounds when the posterior lay far from
  them. Fits are not affected: the package refuses bounds on these priors.

### Fixed (posterior predictive checks: item pairs left out, simulations of another fit)
- Two items that always agree have an infinite Mantel-Haenszel ratio. `fit.ppmc()`
  treated it as missing and left the pair out without a word, so the strongest
  dependence in the data did not show. The logarithm of the ratio is now `inf` (`-inf`
  for a ratio of 0). Such a pair counts as beyond 3 SDs when fewer than 0.27% of the
  simulated datasets have the same (very easy or hard items can, by chance), and
  `print(check)` names it.
- `print(check)` names the items and pairs that it leaves out because they have no
  value to compare, and says why.
- `fit.ppmc(sims=...)` accepted simulations from a fit to other data, or from another
  fit to the same data, and its checks then described that fit. It now raises an
  error.
- `fit.ppmc(n=0)` says that `n` must be at least 1.
- A pair that had a value keeps its observed value, mean, SD and difference. Its 95%
  interval changes only when some simulated datasets have an infinite ratio, which the
  interval left out before.

### Fixed (slow mixing of items shared or correlated across nodes)
- Slopes, locations and guessing parameters that are shared or correlated across
  binary probit nodes now also move with the latent responses integrated out (full
  conditionals §5.4). They were left out before, so steep and extreme items barely
  moved. In a 2PL fit with 1,000 persons, 20 items and three nodes, the slowest slope
  went from 6 to 585 effective draws out of 4,000 with correlated locations, from 15
  to 728 with correlated slopes, and from 11 to 620 with shared locations. Chains of
  the usual length could give intervals that were too narrow: rerun 2PL and 3PL fits
  with shared or correlated items.
- These fits take longer, 1.2 to 1.5 times as long in the cases measured, and the
  same seed gives different draws. All other models give exactly the same draws as
  before.

### Fixed (slow mixing of correlations)
- An estimated correlation, between traits or between the locations or slopes of
  different nodes, took one small random step per iteration. Each iteration now
  draws it from its full conditional by slice sampling, with nothing to tune (full
  conditionals §3.3). In a disengagement tree with 1,500 persons and 25 items, the
  trait correlation went from 242 to 851 effective draws out of 4,000 at 2PL nodes,
  and from 250 to 626 at Rasch nodes, in the same time.
- Trees of 2PL and 3PL probit nodes under the default priors now have nothing left to
  tune. Like other such models they discard the first 600 iterations (before, the
  step size of the correlation decided, usually after 400).
- With an inverse-Wishart prior on the correlation of slopes, draws were kept only
  after half of the run: the warm-up waited for a block that has no step size. It no
  longer does.
- `accept_rates` and `frozen_at` no longer list correlations. The same seed gives
  different draws than before for models with an estimated correlation.

### Changed (posterior predictive checks: three statistics, 95% intervals)
- `fit.ppmc()` keeps one statistic per assumption: `biserial` (discriminations),
  `mantel_haenszel` (local dependence) and `category_counts` (trait distribution),
  with the summaries `biserial_sd` and `category_counts_chisq`. `odds_ratio` and
  `odds_ratio_between` are removed. Nothing built in checks the correlation between
  dimensions any more; pass your own `statistic` for that.
- `print(check)` counts the observed values outside the 95% interval of the
  replicated ones (it counted differences beyond 2 SDs) and the differences beyond
  3 SDs. The category counts use the interval only.
- `rep_lo` and `rep_hi` in `check.table()` are the 95% limits (they were 90%).
- Plots show the 90% and 95% intervals. A filled circle is an observed value
  outside the 95% interval, and the legend says so. The matrix of item pairs has
  five steps, red where the observed value is above the model, and crosses out the
  pairs that could not be computed.

### Fixed (slow mixing of the common scale of traits and slopes)
- Multiplying traits and locations by a constant and dividing the slopes by it
  changes no likelihood, and nothing in the sampler moved that constant, so all
  slopes drifted together. Each iteration now draws it from the priors (full
  conditionals §5.6), at every dimension, probit or logit, whose nodes all have
  slopes. It takes no measurable time. The gain is largest when the variance of a
  trait is estimated as well: in a 2PL fit with 1,000 persons and 20 items, the
  slowest slope went from 28 to 2,359 effective draws out of 4,000.
- The same seed gives different draws than before, also for logit nodes with
  slopes.

### Fixed (slow mixing of traits at probit nodes)
- The trait of a person whose answers were easy to predict barely moved: all items
  right, or no rapid guess at a disengagement node, which can be most persons. With
  6.6% rapid guesses, the slowest trait was worth 14 of 4,000 draws, the trait
  correlation 107 and the effect of a person covariate on disengagement 239. Each
  iteration now first moves the traits of every person with the latent responses
  integrated out (full conditionals §5.5). This covers every dimension whose nodes
  are all probit (Rasch, 2PL, 3PL, graded response, mixed), with correlated traits,
  covariates and shared parameters.
- Fits take longer again, about 1.4 times as long in the cases measured. The same
  seed gives different draws than before.

### Fixed (item coefficients at mixed nodes)
- At a node with both binary and ordered items, the coefficient of an item
  covariate barely moved, so chains of any usual length disagreed (#30). The step
  that moves a coefficient together with the item locations skipped these nodes.
  It now covers them, probit or logit, with or without shared locations. Rerun
  fits with item covariates at a mixed node. Other models give the same draws as
  before.

### Fixed (slow mixing of items at binary probit nodes)
- The slopes of steep items, and of items that almost everyone passes or fails,
  barely moved at probit 2PL and 3PL nodes: a run of 16,000 iterations could be
  worth a dozen independent draws, with estimates that could be off and intervals
  that could be too narrow. Each iteration now first moves the parameters of every
  item with the latent responses integrated out (full conditionals §5.4). This
  applies to probit Rasch, 2PL and 3PL nodes, with covariates and every accepted
  prior.
- A fit at binary probit nodes takes longer, 1.7 to 2.3 times as long in the
  cases measured, for many times more effective draws. The same seed gives
  different draws than before. Rerun 2PL and 3PL fits whose effective sample
  sizes were low.

### Changed (posterior predictive checks: difference and SD instead of PPP-values)
- `fit.ppmc()` no longer reports posterior predictive p-values. `check.table()`
  gives the mean and SD of the replicated values (`rep_mean`, `rep_sd`) and the
  `difference` (replicated mean minus observed value); `rep_median` and `ppp` are
  gone. A PPP-value shows how unusual the observed value is, not how large the
  misfit is.
- Odds ratios and Mantel-Haenszel statistics are reported as logarithms.
- `print(check)` counts the differences beyond 2 and 3 SDs. The matrix drawn by
  `check.plot()` shows differences in SDs.
- New: `check.replicated(name)` returns the observed and the replicated values, for
  any other summary, a PPP-value included.

### Fixed (graded response thresholds out of order)
- When nobody used one category of an item, a logit graded response node could
  return thresholds in the wrong order, with a likelihood that was not a valid
  probability. The same held for a mixed probit node with discriminations, and for
  probit graded response nodes with discriminations that are shared or correlated.
  Thresholds are now kept in order for every item, also for an item without
  responses. `GRMNode.log_prob` returns minus infinity for thresholds out of order,
  as documented. Items whose categories were all used are not affected.

### Fixed (discriminations)
- Discriminations shared between nodes ignored the responses at probit 3PL nodes.
  Two 3PL nodes kept every shared slope at 1; a 3PL node with a 2PL or logit node
  left the slope to the other node, with an interval that was too wide.
- An estimated variance of the discriminations had no effect at logit nodes (2PL,
  3PL, graded response, partial credit, and slopes shared with them): they used a
  variance of 0.5.

### Fixed (correlation groups)
- Overlapping `b_corr` groups, and overlapping `a_corr` groups, are refused. Each
  group was drawn on its own, so only the last correlation of a shared node held.
- A fixed correlation must fit its block: a matrix of another size, a common value
  too negative for the number of members, and a trait matrix that is not 0 between
  `theta_corr` blocks are refused. A matrix given as a nested list is now checked.

### Fixed (reading data)
- A missing code stored as text in a covariate table was read as a value: "99"
  became 99, counted as observed, without a warning. This began with the previous
  change to missing codes (below). It concerns covariate columns read as text, or
  with text and numbers mixed; numeric columns and responses were right. A code now
  matches a value that is equal to it as written or as a number, and empty text is
  missing. Refit models with such covariates.
- `load_data` and `expand_data` accept pandas' nullable types (`Int64`, for example)
  with missing values.
- A response that is not a whole number, such as 2.5, is refused. It was cut to 2.
- A formula with `center()`, `standardize()` or `bs()` on a covariate with missing
  values now says that these functions do not skip them, and what to use instead. A
  column that does not hold numbers is named in the error.

### Fixed (missing codes in covariates)
- `load_data` looks for `covariate_missing_codes` in the tables as given. It looked
  after formulas, centering and scaling, so `C(g)` made a category of the code 99,
  and a centered value that happened to be 99 was marked missing.
- A missing value in a categorical term of a formula is refused with an explanation.
  A missing text value became a category of its own.

### Fixed (priors of shared parameters)
- Different priors on two nodes that share locations are refused also when one is
  set on `"b"` and the other on `"b.poly"` or `"b.binary"`.
- `priors.summary(constraints)` shows the priors the sampler uses: a prior set on
  one node of a shared parameter appears at all its nodes.

### Documentation
- User guide, Section 8: what each convergence flag suggests, what to do about it,
  and how to weigh flags in a model with many parameters.

### Changed (stationarity tests passed after a discard, one chain)
- A parameter that passes Geweke only after early draws are discarded is no
  longer a WARN; Heidelberger-Welch already worked this way. A WARN means that
  one of the two tests never passes, a FAIL that neither does.
- The console and the HTML report say, for each test, how many parameters needed
  a discard and how large it was. For Heidelberger-Welch this was visible only in
  the `hw_n_discarded` column.

### Fixed (what the Heidelberger-Welch test detects)
- The docstring and the HTML report said that the test detects drift in any
  moment. It detects drift in the mean only.

### Changed (the chains start in different places)
- `irtree_fit(starts="spread")` and `.fit(starts="spread")`, the default: chain 1
  starts as before, and each later chain from the same values moved at random
  (levels of the nodes, discriminations, variances, correlations, coefficients,
  lower asymptotes, missing covariate values). Before, every chain started from
  the same values, and R-hat needs different ones to show that the chains have
  forgotten where they started. `starts="same"` gives the earlier behavior.
- One-chain fits, and the first chain of every fit, give the same draws as before
  for the same seed. Fits with several chains change within Monte Carlo error. In
  nine simulated models the warm-up length and the estimates did not change
  beyond that error.

### Fixed (PPP-values with ties)
- Ties now count half in a PPP-value. An observed statistic at its lowest value,
  such as an odds ratio of 0 for a rarely affirmed item, had a PPP-value of 1
  whatever the model, and was listed as standing out.

### Changed (mixed nodes: separate location variances)
- The binary items and the thresholds of a mixed node now have separate
  variances, as they already had separate means. The chain has
  `b.variance.binary_{node}` and `b.variance.poly_{node}` instead of one
  `b.variance_{node}`. Before, one variance was drawn from both parts together,
  also when one of them had a fixed variance of its own. Estimates of mixed nodes
  change, also under the default priors.
- In `final_params`, `"b.variance"` holds `{slot: value}` per location group, like
  `"b.mean"`.

### Fixed (priors that were accepted, then not used as set)
- An estimated variance set on `"b.poly"` or `"b.binary"` is now used. The sampler
  read the variance prior of `"b"` only. `priors.summary()` shows the prior in force
  at graded response and partial credit nodes.
- A prior set on any node of a shared parameter (`node=`) now applies to that
  parameter. Only the first node of the group was read. Different priors on two
  nodes of a group are refused.
- Refused: `node=` where the node does not have the parameter (coefficients without
  covariates, `"b.poly"` or `"b.binary"` without such items), `node=` for the
  missing-covariate priors, and a node that is not an integer.
- Discriminations correlated across nodes (`a_corr`): a `LogNormalPrior` is refused
  (a truncated normal was used instead), and a prior the user sets keeps its fixed
  variance also when it equals the package default.
- Fixed variances given as NumPy integers or 32-bit floats are used as given; they
  became 1 (or 0.5 for logit slopes). So is a `TruncNormalPrior` without bounds on
  locations. A slot that holds neither a number nor a prior is refused.

### Fixed (discriminations below their bound)
- **Probit discriminations could be drawn below 0.** When an item relates
  negatively to the trait that the other items define, the untruncated mean of its
  slope can lie more than about 7.6 standard deviations below 0. The inverse CDF
  then rounded to 1, and the clipped draw fell below the bound of the prior,
  without a warning. 2PL and 3PL nodes, common slopes and slopes shared between
  nodes now draw in log space (`gibbs_samplers.draw_slope`). Fits without such
  items target the same posterior; chains from the same seed can differ slightly.
- `sample_Z` had the same problem for an unexpected response at a linear predictor
  beyond about 7.6; those cells are now redrawn in log space, as in `sample_Z_grm`.

### Fixed (prior bounds that were accepted, then ignored)
- The upper bound of a discrimination prior is now applied at probit nodes (2PL,
  3PL, common slopes, slopes shared between nodes); only logit nodes used it.
- `LKJPrior(eta, lower=, upper=)` now applies its bounds to a single correlation
  (two traits, or two groups of locations or discriminations).
- Chains start inside the bounds of these priors.
- Now refused with an error, because the sampler does not apply them: bounds on
  the prior of an estimated variance, `LKJPrior` bounds for three or more members,
  correlation bounds that leave out all of (-1, 1), and bounds other than
  `lower=0` on discriminations in an `a_corr` group.

### Added (warning for negative items)
- Before sampling, a warning names each item whose outcome correlates negatively
  with the rest score of its node (Fisher z below -3), at nodes with item-specific
  discriminations. It gives no cause and changes nothing: the data show the
  direction of the relation, not whether an item is miskeyed.

### Removed
- `gibbs_samplers.gibbs_a_correlated`, an older joint rejection draw for correlated
  discriminations that nothing called. Its fallback could return values below 0.
  Fits with `a_corr` use componentwise exact draws and are unchanged.

### Changed (notebooks: estimated location mean, model fit)
- 61 (verbal aggression workflow): no intercept column, which repeated the
  estimated location mean and left only their sum identified; the location means
  are compared with the glmer intercepts, sign reversed. New steps compare the
  Rasch tree with the tree with discriminations by LOO, WAIC and marginal DIC,
  and check both with `fit.ppmc()`.
- 50 (cross-check): the one- and two-dimensional verbal aggression trees have the
  same prior on `b`; the PISA models estimate the location mean of node 1, which
  is the published intercept with the sign reversed (it was fixed at 0).
- 71 and `sbc_models.py` (simulation-based calibration): the location mean is
  drawn from its prior, estimated and tracked at both nodes. Delete any earlier
  `results/sbc_ranks.csv` before running.
- 31 (location and centering): fixes the location mean at 0 explicitly, since the
  package now estimates it, and shows that the default gives the same answer as
  an explicit intercept.

### Documentation
- README: a "Comparing and checking models" example; the capability table and
  the correctness section cover model comparison and model checking.
- User guide: Section 8 opens with the four questions a fit answers
  (convergence, estimates, relative fit, absolute fit) and says what the HTML
  report includes.
- Architecture (v11): what changed since v10, the directory listing, the
  `PreparedData` fields, the report's seventh section, the tests of the model
  fit layers, and the references they rest on.
- TESTING.md lists the three new test files; module docstrings of `irtree`,
  `irtree.fit` and `irtree.data_prep` mention the new methods and field.

### Added (absolute fit: posterior predictive checks)
- `fit.ppmc()`: could the model have produced these data? It simulates datasets
  from the fitted model (1,000 by default, one per posterior draw, with new
  traits drawn from the population) and compares the real data with them
  (Sinharay, Johnson & Stern, 2006). Statistics at each node with two outcomes:
  biserial correlations and their spread, odds ratios and Mantel-Haenszel
  statistics of item pairs; between nodes: odds ratios of pairs of different
  items; for every node: how often each person used each category. Your own
  statistic is a function of one dataset (`statistic=`). The result prints what
  stands out, and has `table(name, node=)` and `plot(name, node=)`. No pass or
  fail label is given.
- `fit.simulate()`: the simulated datasets, in the layout and category codes of
  the real data (`sims[j]`, `sims.array`, `sims.frame()`, `sims.node(r)`,
  `sims.observed`).
- The prepared data keep `categories_start`.
- Not yet: association statistics for nodes with more than two outcomes (#38).

### Changed (model comparison: LOO, WAIC, DIC)
- **`fit.loo()` and `fit.waic()` gave wrong numbers and are replaced.** They left
  out one person at a time but used the likelihood given that person's sampled
  trait, which is informed by the person's own responses. The estimates were too
  optimistic, differences between models were unreliable, and the k diagnostic
  could not exceed 0.5, so no warning appeared. On the verbal aggression data
  the difference between the tree with discriminations and the Rasch tree was
  reported as 13 to 44 in favor of discriminations depending on the run; it is
  -3.8 (SE 10.6) with the new code, and -10.2 (SE 10.6) by 10-fold
  cross-validation with refits. Any comparison made with the earlier versions
  should be recomputed.
- All criteria now use the **marginal likelihood**: person traits are integrated
  out by adaptive Gauss-Hermite quadrature (`fit.marginal_log_lik()`,
  `irtree.marginal_log_lik`; Merkle, Furr & Rabe-Hesketh, 2019). The prediction
  target is a new person. Missing person covariate values are integrated out as
  well; missing person-by-item covariate values and blocks of more than three
  correlated dimensions raise an error.
- `fit.loo()` is full PSIS-LOO (Vehtari et al., 2024): Zhang-Stephens k with its
  threshold min(1 - 1/log10(S), 0.7), smoothed weights, the relative efficiency
  of the draws, a standard error and a Monte Carlo error. The smoothing, k and
  relative efficiency are checked against ArviZ.
- `fit.waic()` uses the same table and warns when a person's penalty term
  exceeds 0.4.
- Result fields are renamed: `se_elpd` is `se`, `k_hats` is `k`, `n_warn` is
  `n_high_k`, `LOOResult.loo` is `looic`; `mcse`, `r_eff`, `k_threshold` are new.

### Added
- `fit.dic()`: the marginal DIC (Spiegelhalter et al., 2002; Merkle et al.,
  2019), labeled as such wherever it is shown. It is not comparable with a
  conditional DIC.
- `irtree.compare({"A": fit_a, "B": fit_b})`: models ordered by LOO, the
  difference from the best model computed person by person with its standard
  and Monte Carlo errors, stacking weights (Yao et al., 2018), and notes on how
  to read the result. `table(criteria="all")` shows LOO, WAIC and DIC on the
  deviance scale. Models fitted to different persons, observed categories or
  missing responses are refused.
- `irtree.psis`, `irtree.stacking_weights`, `irtree.loo`, `irtree.waic`,
  `irtree.dic` (functions of the marginal table).

### Removed
- `irtree.loo_cv`, `irtree.compare_loo`, `irtree.compare_waic`, and the
  functional `irtree.waic(results, data, ...)`. Use `fit.loo()`, `fit.waic()`
  and `irtree.compare`. `compare_waic` ignored that both models were fitted to
  the same persons; `compare_loo` accepted models with different numbers of
  persons.

### Changed (convergence diagnostics)
- **A parameter whose draws never change is a FAIL.** It was reported as PASS with
  R-hat 1 and the largest possible ESS, even when chains were stuck at different
  values. Values the model fixes on purpose (a trait variance of 1) are recorded
  in `MCMCResult.fixed_params` and get the new status `FIXED`.
- `rhat`, `ess` and `mcse` follow Vehtari et al. (2021) in full and are checked
  against ArviZ:
  - R-hat is the larger of the unfolded and folded versions, so it also detects
    chains that differ in spread;
  - the ESS uses split chains and the between-chain variance, so chains that
    disagree or drift have a low ESS; it is no longer capped at the number of draws;
  - the tail ESS is the smaller ESS of the 5% and 95% quantile indicators (it was
    the ESS of the folded draws);
  - the MCSE of the mean uses the ESS of the mean, not the bulk ESS;
  - the autocorrelation sum uses Geyer's initial monotone sequence.
- With several chains, Geweke and Heidelberger-Welch are no longer computed, and
  their columns are absent from the tables: split R-hat takes over. With one
  chain nothing changes, except that Geweke uses the same autocorrelation sum as
  the ESS.
- The lag-50 autocorrelation is reported but sets no status
  (`diagnostics.ACF_LAG50_WARN` is removed).
- The console and the HTML report count and explain low tail ESS, and no longer
  advise thinning.

### Added
- `docs/user_guide.md`: how to specify, fit and read a model, step by step,
  with the restrictions, prior names, defaults and `fit()` options in tables.
  `tests/test_user_guide.py` runs every example on the page.
- `irtree.questionnaire`: the specification questionnaire as code, the shared
  core of every interface. `Form` holds the answers and derives which
  questions are asked (in the documented order), their options and defaults,
  the checks (`problems()`: the package's own validation plus the
  questionnaire's rules), the compiled `IRTree` program (`code()`) and the
  model built by running it (`build()`); answers that no longer apply are
  cleared, and forms save to and resume from JSON.
- `irtree.wizard()`: the questionnaire as text prompts (notebook, VS Code,
  terminal) with back, help, resume and a review step; returns the model, its
  program and `fit()`.
- Tests: 12 random complete forms per commit and 588 in the slow suite must
  each be refused at review or fit.
- Questionnaire examples (`irtree.questionnaire.examples`): each question that
  takes typed input shows a sample answer built from the user's answers and
  data (supplied tables or CSV files nearby, their columns, the response codes
  and likely missing codes found in them, the roles of long-table columns, the
  items observed binary at a mixed node, node numbers that can be grouped,
  hyperparameters that match the other answers). Every literal example is an
  accepted answer (tested on the random paths). Number lists accept the
  `value*count` shorthand (`2*5, 3*3`).
- `IRTree` model object and `node()` helper (`irtree.model`): one object holds
  the tree, data, node models, priors, sharing and correlation blocks, with one
  chainable method per part (`.tree`, `.data`, `.nodes`, `.prior`/`.priors`,
  `.share`/`.correlate`/`.constraints`, `.fit`, `.build`). `.data()` takes the
  arguments of `load_data` (tables joined by id; `categories_start` required)
  or an already expanded `PreparedData`; nodes reference covariates by column
  name, checked as soon as the data arrive. `.fit()` passes everything to
  `irtree_fit` and gives the same draws as the hand-assembled calls (tested).
- `center_covariates(M, columns=None, names=None, missing_codes=(99,), scale=False)`:
  centers (optionally standardizes) X, Q or W arrays over their observed
  entries before `expand_data`; constant columns such as an intercept and
  missing entries are left unchanged. Returns the values with the means and
  scales used.
- `scale_covariates(M, columns=None, names=None, missing_codes=(99,))`:
  divides by the standard deviation without centering, for covariates that
  are already centered.
- `load_data(center=..., scale=...)`: centering and scaling of the aligned
  covariates, independent of each other (each `True` for every grain, or a
  dict such as `{"X": True, "Q": ["load"]}`). Off by default.
- Diagnostic tables: `fit.diagnostics()` displays a short summary and
  exposes pandas tables `overview`, `by_kind`, `params` (with `kind`,
  `node`, `index`, `sub` columns), `flagged` (with a plain-language reason)
  and `sampler` (acceptance rate and warm-up freeze per MH block and chain),
  plus `tables()`, `to_excel(path)` and `styled(name)`.
  `irtree.diagnostics.parse_param_name` splits a chain column name.
- `fit.draws(params=None, kind=None, long=False, log_lik=False)`: the
  posterior draws as a DataFrame (wide or long); `fit.draws_array()` as a
  NumPy array [chains, draws, parameters].

### Changed
- A latent dimension driven through both a probit and a logit link is refused
  with a `NotImplementedError`: the two links measure the trait in units that
  differ by a factor of about 1.7, and the package does not rescale between
  them yet (#33). Different dimensions can still use different links.
- The warning that the scale of a dimension is identified only by the prior on
  the discriminations is now raised whenever the theta variance is estimated
  on a dimension whose nodes all have discriminations, not only under an
  inverse-Wishart prior.
- The mean of the item locations is estimated by default, one per location
  group, with a N(0, 5) hyperprior (#31): the default b prior is now
  `NormalPrior(mean=NormalPrior(0, 5), variance=InvGammaPrior(1, 1))`. The
  trait mean alone fixes the origin, so the gap between traits and locations
  is identified by the data. No intercept covariate is needed and covariates
  need no centering; a constant covariate that repeats the location mean is
  warned about at setup. New chain columns `b.mean_{group}` (`b.mean.binary_`
  and `b.mean.poly_` at a mixed node), rescaled by `to_logit()`. **A number in
  the mean slot fixes the mean**: `NormalPrior(0, InvGammaPrior(1, 1))` on b
  is the previous default, with the same draws for a given seed.
- The location move shifts the estimated means with the locations (and then
  also runs for correlated location groups); the interweaving steps draw kappa
  jointly with the location mean, and beta jointly with a shift of the origin.
- A prior in the mean slot of any other parameter is refused by `set()`; it
  used to be accepted and crash in `fit()`.
- Questionnaire: an estimated slope variance is offered again at probit 3PL
  nodes, in shared slope groups of probit nodes and with a LogNormal slope
  prior (the sampler paths that rejected them were fixed); only nodes with one
  common slope are excluded. The update labels now say that a θ variance, or
  a b-group variance, is an exact InvGamma draw only when it is uncorrelated
  and MH inside a correlation block.
- **Breaking: `categories_start` has no default** in `expand_data`,
  `load_data` and `irtree_fit` (when it receives a raw matrix); a call without
  it raises a `TypeError` that explains the choice (1 for codes 1..K, 0 for
  0..K-1). The range check catches most wrong values, but when the lowest or
  highest category does not occur in the data both values are accepted and
  every response is read one category off, so the value must be stated.
  `load_data` checks it before reading any file. Calls that relied on the old
  default of 0 now pass `categories_start=0`.
- `DiagnosticReport.posterior_df` (never filled) and `diagnostic_df` are
  removed; `to_dataframe()` returns the `params` table as a plain DataFrame
  (it returned a Styler in notebooks); colours come from `styled()`.
- A polytomous probit `GRMNode(discrimination=True)` is now augmented
  instead of updated entirely by Metropolis-Hastings. Its cut points are
  a_i τ_ik, so given Z the discrimination and the thresholds pin each
  other; each iteration therefore moves τ_i (Cowles step) and a_i (random
  walk on log a) with Z integrated out, then redraws Z from
  N(a_i(θ + offset), 1) truncated to (a_i τ_m, a_i τ_{m+1}] and the
  thresholds exactly given Z / a_i. θ, the covariate coefficients and
  missing covariate values keep their exact updates, and the location move
  shifts the node's latent responses by a_i c. On simulated data the
  posteriors match the former MH path within Monte-Carlo error, with about
  2.6 times the effective sample size for θ in less time. A node whose
  discriminations are shared or correlated across nodes, whose thresholds
  are shared, or that mixes binary and polytomous items keeps the MH path
  (run-local routing; the caller's node objects are not changed).

### Fixed
- Docstrings and comments that described earlier behaviour (bounds on location
  priors, estimated variances of missing covariates, zero location means,
  `Constraints(beta_shared=...)`, update order in the sampler). No code change.
- **Correlated discriminations, two groups: truncation constant included.**
  The discriminations of an a-correlation group follow a joint normal
  truncated to positive values, so the likelihood of its covariance carries
  `C(Sigma_a)^(-I)`, `C = Pr(a > 0)`. The updates of the group variances, of
  the correlation and of an InverseWishart `Sigma_a` left it out, which biases
  the variances downward when the discriminations come near zero. For two
  groups `C` is a bivariate normal probability, now computed exactly
  (`_log_orthant2`, Owen's T) and included in all three updates; the
  InverseWishart draw becomes an independence proposal accepted with
  `[C(Sigma)/C(Sigma*)]^I` (`a.cov_mh_{cg}`). Three or more groups keep the
  approximation and `run_chain` warns (issue #23). The docstring of
  `_log_trunc_normal_density` had the direction of the bias reversed; leaving
  the constant out biases the variance downward.
- **Setup warnings with several chains.** `run_chain` raises its warnings
  during setup, and `irtree_fit` runs several chains in worker processes, so
  those warnings never reached the caller's warning filters (recording or an
  "error" filter saw nothing) and printed once per chain, or not at all in
  some notebooks. The setup depends only on the inputs, so `irtree_fit` now
  runs it alone in the calling process (`run_chain(..., _setup_only=True)`,
  no iteration, milliseconds), raises each distinct warning once, at the
  caller's line, before any chain starts, and the chains ignore exactly those
  warnings. An "error" filter now stops the fit before any chain starts. The
  draws are unchanged for a given seed (tested).
- **Variances of correlated traits and of correlated b-groups.** With
  `Sigma = D R D` and `R != I` (an estimated LKJ correlation, the default for
  two or more dimensions, or a fixed non-zero one), each estimated trait
  variance was drawn from the inverse-gamma posterior of its own dimension's
  traits alone. That ignores what the other dimensions say through `R`, so it
  was not the full conditional and the chain did not target the posterior:
  in a test with 30 items per dimension and a correlation of 0.9, the
  posterior SD of a trait variance came out up to 25% too wide. These
  variances are now updated by MH on `log v` with the full multivariate
  normal density (`_mh_dr_variance`, five random-walk steps per iteration;
  adaptation key `sigma2_mh_{d}`, or `log_sigma_{d}` under a HalfNormal
  prior). The estimated variance of a b-group in a b-correlation group
  (LKJ or fixed non-zero) had the same problem and gets the same update
  (`b.variance_mh_{g}`). Uncorrelated dimensions and groups keep the exact
  inverse-gamma draw; an InverseWishart prior was not affected. The
  variances of correlated discrimination groups, already updated with the
  full density, now use the same update (five steps per iteration instead
  of one).
- **Defaults docstring.** `priors.py` said the theta variance is fixed at 1
  on a dimension where *some* node has free discriminations; the code fixes
  it where *every* node has them (a node without slopes already sets the
  scale). The docstring also listed FixedCorrelation(0) as the default for
  every correlation; the trait default is LKJ(1).
- **Estimated slope variance.** A hierarchical variance in the a prior
  (`TruncNormalPrior(..., variance=InvGammaPrior())` or `HalfNormalPrior`,
  set with `force=True`) was read as a number by three slope updates, which
  then failed with a `TypeError`: the Gibbs draw at a probit 3PL node with its
  own slopes, the pooled Gibbs draw of a slope-sharing group of probit nodes
  that includes a probit 2PL (a binary GRM with slopes is one), and the MH
  prior under a `LogNormalPrior` at probit 2PL/3PL nodes. All three now use
  the current estimated variance.
- **LogNormal slopes with an estimated variance gave a wrong posterior** at
  every node where they ran (logit 2PL/3PL, GPCM, GRM with slopes): the
  variance update scored the slopes with a Normal density on a instead of on
  log a, so the variance went to about E[a^2]. On simulated logit data with
  Var(log a) = 0.24 the posterior mean was 1.76 (95% interval 0.99-3.27); it
  is now 0.34 (0.19-0.56). New `_log_slope_density` dispatches on the family.
- **A declared `b_corr` or `a_corr` block without a correlation prior stayed
  at 0** (the default `FixedCorrelation(rho=0)`), with no chain column and no
  warning. It is now estimated with `LKJPrior(eta=1)`, as declared trait
  blocks are; a correlation prior set with `priors.set(...)`, including an
  explicit `FixedCorrelation`, is kept.
- **`common_discrimination=True` on a node without slopes** (Rasch, PCM,
  GPCM with `discrimination=False`, GRM without `discrimination=True`) was
  accepted and ignored, keeping a = 1; it now raises a `ValueError`.
- `sample_Z_grm`: a latent response whose interval lies more than about
  7.6 standard deviations from its mean was drawn outside the interval
  (the linear-space inverse CDF underflows and was clipped). Such cells are
  now redrawn with the log-space `truncnorm_draw`; every other cell keeps
  the same random stream.
- The interweaving move for item covariates (ASIS, κ given b − Qκ) shifted
  the thresholds of a GRM node without shifting its latent responses, so
  until Z was redrawn in the next iteration the latent responses no longer
  matched their outcomes; the missing-covariate update in between used
  them. Z is now shifted with the thresholds (by a_i δ_i with
  discriminations), which makes the move exact on the augmented space.
- Multi-chain fits in evidence-mode warm-up (the default) whose chains froze
  at different iterations kept different numbers of draws, and the
  convergence report refused them ("All chains must have the same number of
  stored samples"): the automatic console summary was skipped silently and
  `fit.diagnostics()` raised. The report now aligns the chains on their last
  common number of draws, like the posterior summary; a failing summary now
  warns instead of passing silently.
- The report's `accept_rates` averaged chains pairwise in sequence, which
  weighted later chains more with three or more chains; it is now the mean.

### Changed
- Repository layout: the package files sit at the repository root (they were
  nested in an `irtree/` folder in the first commit, so GitHub did not find the
  CI workflow). Project URLs in `pyproject.toml` and the README point to
  `github.com/Juste-mehou/irtree-0.4.0`; the README shows the CI status badge.
- **Trait correlations are estimated by default.** The default
  `theta.correlation` prior is `LKJPrior(eta=1)` over all D latent dimensions
  (was `FixedCorrelation(rho=0)`). Correlations are scale-free, so they stay
  identified when σ² = 1 fixes the scale of a dimension; LKJ samples the
  correlation matrix alone and keeps that constraint. Independent traits:
  `priors.set("theta.correlation", FixedCorrelation(rho=0.0))`. Consequence:
  a model with D ≥ 2 now has one Metropolis-Hastings block (the correlation)
  by default, so it is no longer pure Gibbs unless traits are set independent.
- **σ² = 1 only where every node on the dimension has free slopes.** A
  slope-free node (Rasch, GRM, PCM) already fixes the scale through a = 1, so a
  dimension that mixes it with a 2PL/3PL/GPCM node now keeps σ² estimated
  (previously fixed at 1 as well, one restriction too many). The
  InverseWishart warning and `to_logit()` follow the same rule: on such a
  dimension θ carries the factor 1.702 and probit slopes are unchanged.

### Fixed
- Declaring `Constraints(theta_corr=...)` without setting a correlation prior
  silently kept the block's correlations at 0 (no chain column, no warning).
  With the new default the block is estimated.

## [0.4.0] - 2026-10-24

### Added
- `common_discrimination=True` at probit 2PL/3PL nodes: one slope shared by all
  the node's items, drawn by exact Gibbs from the latent regression pooled
  over every cell (one MH proposal under a LogNormal prior). Previously the
  setting was honoured only at logit/GPCM nodes and silently ignored at probit
  nodes. A node-wide slope inside an `a_shared` or `a_corr` group, or with an
  estimated slope variance, is rejected with an explicit error.
- `fit.to_logit()`: the posterior summary on the logistic-equivalent scale
  (D = 1.702), with the factor applied to each parameter and caveats in
  `df.attrs["notes"]`. The factor goes on whichever quantity carries the
  latent scale: on dimensions whose nodes are all probit without slopes
  (Rasch, GRM without a), θ, b, thresholds and covariate effects × 1.702 and
  variances × 1.702²; elsewhere probit slopes × 1.702 and the θ metric is
  kept. Correlations, guessing and logit nodes are unchanged.
  (`posterior.logit_scale_factors` gives the per-column factors.)
- Test harness: `analytic_kappa_marginal`, the exact posterior of an
  item-covariate coefficient with b integrated out.

### Fixed
- Each b-group's variance column now holds that group's variance. The chain
  stored `params["b.variance"]` indexed by the group's first node instead of
  the group, so with a shared group listed before a singleton (e.g.
  `b_shared=[[2, 3]]`) the `b.variance_*` columns were swapped or misread.
- Every prior `Priors.set` accepts is now honoured, and priors the sampler
  cannot honour are rejected at `set()` with the supported alternatives
  (found in the docs and questionnaire audits):
  - a non-zero prior mean on `b` was ignored by the probit Gibbs draws
    (node-level, pooled, mixed binary items, b-correlation groups) while the
    MH steps and the location move used it; it is now used everywhere,
    including the b-group variance draw and the Σ_b update;
  - bounded `NormalPrior`/`BetaPrior` priors on a two-member correlation
    crashed (`NameError: lkj_eta`) for θ and were never updated for b- and
    a-correlation groups; they are now proper MH targets;
  - bounds on θ, b, β, κ, γ priors were accepted with a warning promising a
    truncated draw that no Gibbs path made; now rejected;
  - a non-zero θ prior mean (it fixes the location) is rejected;
  - an estimated variance in `X_missing`/`Q_missing`/`W_missing` crashed at
    run time; now rejected at `set()`;
  - a non-Beta prior on `c` was silently replaced by Beta(5, 17); a
    `HalfNormalPrior` on `a` was read as LogNormal(0, 0.5) (probit) or
    Normal(1, 0.5) (logit); a HalfNormal variance on b/β/κ/γ was read as a
    fixed variance of 1 (b) or crashed (β/κ/γ); all now rejected.
- `gibbs_a` with `lower=None` truncated the draw to the upper half of its
  conditional (no current sampler path used an unbounded `a` prior here).

### Changed
- `posterior_summary` (and `fit.summary()`) report n_eff as the
  rank-normalized bulk ESS across chains, the same number as the
  diagnostics, instead of treating the stacked chains as one sequence.
- `Priors.free_params(constraints=None)` returns the chain column names of
  the estimated hyperparameters (`sigma2_1`, `b.variance_1&3`, `rho_1_2`,
  `beta.variance_1`, ...), computed by the chain-layout rules
  (`mcmc_sampler.hyperparameter_column_names`); `priors.summary(constraints)`
  lists them, and its "Shared?" column is renamed "Same prior" (it meant one
  type-level prior, not a shared parameter).
- Estimated covariate-group variances are stored in the chain
  (`beta.variance_{group}`, `kappa.variance_{group}`, `gamma.variance_{group}`)
  and rescaled by `to_logit()` (factor squared).
- `irtree_fit(categories_start=...)` defaults to 0, like `expand_data` and
  `load_data` (it defaulted to 1). Out-of-range codes raise with a hint.
- Docstrings no longer call GRM models pure Gibbs (the Cowles step is MH).
- `docs/TESTING.md` §5: the apparent collapse of item-covariate effects with
  free b was a two-block Gibbs mixing failure, not non-identifiability; κ is
  identified through b's prior. The identifiability probes now separate code,
  identifiability and mixing (start-dependence plus the exact posterior).
- Diagnostics are vectorized over parameters: rank normalization, split R-hat,
  bulk/tail ESS (FFT autocovariance) and MCSE are computed for all parameters
  at once, and the Geweke sweep re-tests only the parameters still failing.
  Results are identical to 0.3.0 (relative difference ~1e-14); a
  `convergence_report` on 4 chains × 1400 draws × 2094 parameters went from
  22.8 s to 5.5 s.
- `posterior_summary` is vectorized (means, SDs, quantiles, HDIs, n_eff):
  identical output, 19.7 s to 3.0 s on the same fit.
- HTML report: one trace/ACF figure is built once and redrawn per parameter
  (no `tight_layout` or `bbox_inches="tight"` re-renders), traces longer than
  800 points are drawn as a per-pixel min/max envelope (every excursion stays
  visible), and tick locators are fixed. A full report went from ~97 s to
  ~18 s.
- `plot_trace`, `plot_posterior`, `plot_acf` and the report no longer force
  the matplotlib backend to Agg, so they no longer change the user's backend
  (inline plots in notebooks keep working after a report).
- `docs/TESTING.md` §9.3: corrected the probit→logit table (it mixed the two
  identification conventions: slopes × 1.702 *and* θ × 1.702 with b
  unchanged), and widened the tolerance for rare-outcome nodes after a
  simulation showed 5–15% gaps there.
- `docs/full_conditionals.md` v5 and `docs/architecture.md` v10, rebuilt
  against the code: corrected GRM threshold conditional (prior truncated to
  the allowed interval), truncated-Normal slope default, the latent view,
  logit/GPCM/custom MH and mixed probit+logit groups, mixing moves, θ
  correlation blocks, componentwise a-correlation Gibbs, current API names.
- Lint cleanup of the whole package and test suite under the project's
  ruff configuration (E, F, I, UP, B, NPY): modern type annotations
  (`list[str]`, `X | None`), sorted imports, unused imports, variables and
  dead loops and helpers removed, exceptions chained (`raise ... from`),
  `zip(..., strict=True)` wherever the lengths must match,
  one statement per line in the tests. `ruff check` and `pyflakes` pass. B023
  is exempted in `mcmc_sampler.py` with the reason stated in the file (its
  iteration-loop closures are always called within the same iteration).

## [0.3.0] - 2026-10-23

The interface is still pre-1.0: names and defaults may change in minor
releases until 1.0.0 (planned with the JSS submission).

### Fixed
- Test harness: the GRM simulator (`_harness._draw_grm`) drew categories as a
  sum of independent Bernoulli trials with logistic probabilities. It now uses
  the node's link (probit by default, matching `GRMNode`) and one uniform per
  cell, so the simulated category probabilities are the GRM's.
- Test harness: `simulate_irtree(node_types=[..., 'gpcm'])` fell through to the
  binary branch and failed on the [I, M-1] step parameters. It now draws from
  the GPCM (`_harness._draw_gpcm`).

### Added
- `fast` / `slow` test markers: `pytest -m fast` runs the quick checks in
  seconds; unmarked tests are treated as fast.
- Full test suite along three axes (module correctness, recovery, external
  validity); see `docs/TESTING.md`. Delivered as inspectable notebooks
  (`notebooks/tests/`) mirrored by headless `pytest` files (`tests/`).
- Hierarchical variance estimation: an `InvGammaPrior` in a coefficient prior's
  `variance` slot is drawn by Gibbs; on a bounded prior (discrimination `a`) it
  is rejected unless `force=True`, then estimated by an adapted MH block.
- **MH updates at logit, GPCM and custom nodes.** Every parameter of a
  non-augmented node now has a proper update against its full conditional:
  - θ: person-wise MH per latent dimension. The target combines the
    conditional prior given the person's other dimensions, the Gaussian latent
    term of every probit node on the dimension, and each logit node's row
    log-likelihood. Probit-only dimensions are drawn by Gibbs given the MH
    dimensions (`gibbs_theta_given`).
  - b: item-wise MH per b-group, with the current hierarchical variance.
    Covers scalar difficulties, thresholds and mixed binary/polytomous parts.
  - Covariate coefficients (β, κ, γ): preconditioned random-walk MH for any
    group with a logit member.
  - Missing covariates (X, Q, W) used by a logit node: vectorized MH
    imputation.
  - Discrimination `a` and guessing `c` at logit 2PL/3PL nodes: item-wise MH
    (log scale for `a`, logit scale for `c`).
  - Proposals are preconditioned by the Gaussian precision plus the logit
    information bound (¼ a² per cell), with one adapted step per block.
- **GPCM discriminations** are estimated (one `a_i` per item, or one shared
  slope with `common_discrimination=True`). `PCMNode` (`"pcm"` in
  `make_node`), or `GPCMNode(discrimination=False)`, fixes `a_i = 1`.
- **Cowles (1996) threshold step** for GRM thresholds. Thresholds are proposed
  with Z integrated out (ordered random walk on the first threshold and the
  log gaps, with its Jacobian), then Z is redrawn. It is followed by the exact
  truncated-prior Gibbs step given Z.
- **Location move** (Liu & Sabatti, 2000): θ_d, the b-groups on dimension d
  and the GRM latent responses shift by a common constant drawn from its exact
  conditional.
- **ASIS interweaving** (Yu & Meng, 2011) for κ against b and β against θ.
- **θ correlation blocks:** `Constraints(theta_corr=...)` is now used. The θ
  correlation is block-diagonal over the declared blocks (LKJ: Fisher-z or
  vine per block; inverse-Wishart: one draw per block). Dimensions outside
  every block are independent.
- **Shared parameters across node types:**
  - Thresholds can be shared by GPCM and GRM nodes, and by several GRM nodes
    (one pooled update from all members).
  - b can be shared across mixed-format nodes.
  - b- and a-correlation groups can contain logit or GPCM nodes.
- **Estimated a-group variances** under an LKJ or fixed `a.correlation`, with
  the default `a` prior: Half-Normal(0, 0.5) on the sd. The ρ updates use
  slopes centred at the prior mean.
- Exact log-space truncated-Normal sampler (`truncnorm_draw`), accurate in
  far tails.
- `covariate_column_names()`, one source for coefficient column names (chain
  layout and posterior).
- `DiagnosticReport.geweke_alpha` (the Geweke significance the report was
  built with).
- Top-level exports: `irtree.LogitTwoPLNode`, `irtree.LogitThreePLNode`,
  `irtree.make_node`, `irtree.NODE_TYPES` and `irtree.load_data` (loaded on
  first access, so `import irtree` still needs only numpy and scipy).
- Published references for the example trees (`disengagement_tree`,
  `ers_tree`, `distractor_tree`).

### Fixed
- `log_prob` returned `NaN` in irrelevant cells; the likelihood mask now uses
  `np.where` (not `T * logprob`), which was poisoning the log-likelihood trace and
  freezing pure-MH nodes at 0% acceptance.
- Shared `b` / `a` / `c` across nodes were drawn once per node (last write wins),
  silently discarding most of the data and widening intervals ~50%; now pooled.
- 2PL-with-covariates used inconsistent offset conventions between `sample_Z` and
  `log_prob` (offset added before vs. after `a`-scaling); now consistent.
- `gibbs_a` ignored the covariate offset in its regressor, so `a` absorbed the
  covariate signal; the offset is now included.
- GRM/GPCM `log_prob` crashed on `int(NaN)` (→ `INT_MIN` indexing) in irrelevant
  cells; casts are now NaN-safe.
- Missing `import warnings` crashed any `b_corr` model before sampling.
- Theta ownership: pure-MH (Logit) nodes had their `theta` overwritten each
  iteration by a Gibbs draw built on an all-zero `Z`; MH nodes now own their θ.
- **Partially missing covariate rows:** observed values in such rows are kept.
  The whole row used to be zeroed, and those zeros were treated as data.
- **Covariate regression and imputation** use the latent regression
  Z = a (core + x'β + q'κ + w'γ) + ε on each node's latent mask:
  - imputed Q and W values enter the likelihood and every update;
  - each node uses its own discriminations;
  - the X imputation removes q'κ;
  - 3PL nodes contribute only their U = 0 cells.
  A 2PL model with missing X and an item covariate diverged (κ ~ 1e17).
- The coefficient prior mean is honoured (it was taken as 0).
- **GRM thresholds:** the Gibbs update multiplied the prior by a
  pseudo-likelihood built from Z, which is not in the model (threshold RMSE
  0.137 → 0.056). A duplicated `gibbs_thresholds_grm` definition had silently
  overridden the corrected one.
- **3PL statistics:** θ, pooled b and correlated b used every relevant cell,
  including guess cells with Z = 0 (probit 3PL: b bias −3.64 → +0.05,
  c 0.12 → 0.21).
- **Mixed GRM nodes:**
  - θ statistics dropped the binary difficulties;
  - the first iteration crashed with the default priors.
- **Correlated b** used only each group's first node.
- **Correlated a:**
  - the update used only each group's first node, every relevant cell and no
    offset;
  - it fell back to independent draws on failure;
  - ρ was evaluated on uncentred slopes, pushing it toward ±1.
- **Pooled probit a draw:** the raw covariate offset was subtracted from Z
  (valid only when a = 1).
- **WAIC/LOO** dropped named, pooled and column-selected covariates, and
  skipped mixed nodes. They now rebuild the linear predictor the chain used,
  and a node with missing columns raises an error.
- A fixed θ variance (`NormalPrior(variance=v)` on θ) was ignored (σ² stayed
  at 1).
- **Logit 3PL** nodes went through the probit 3PL Gibbs path (slope bias
  −0.7 → −0.01, c 0.05 → 0.20).
- `sample_U_3pl` ignored the covariate offset.
- `Constraints.validate()` was never called, so the documented sharing rules
  were not enforced. `run_chain` now calls it.
- `CustomNode` was treated as probit-augmentable, so its `log_prob` was never
  used for θ/b.
- **Adaptation blocks:**
  - HalfNormal σ² blocks were keyed by node instead of by dimension;
  - the pooled shared-`a` MH block never adapted;
  - evidence mode could keep zero draws when a block never proposed.
- Pure-Gibbs chains in evidence mode kept every draw from iteration 0. They
  now burn in (`n_warmup` clamped to [2·M·W, n_iter − min_keep·thin_by], 600
  by default).

### Changed
- De-looped the hot paths for large speedups with identical output:
  `gibbs_theta_correlated` (batched over persons, ~37×), the missing-data draws
  (vectorized), `gibbs_thresholds_grm` (single-pass groupby). Overall ~3× on the
  standard model, ~8× on covariate models.
- Consolidated the three identical variance draws into one
  `gibbs_variance_invgamma`, with `gibbs_sigma2` / `gibbs_b_variance` as aliases.
- Removed dead `gibbs_theta` / `gibbs_theta_grm`; θ is drawn only via the
  cross-node path.
- `__init__.py` now imports the full public API directly (no `try/except`
  guards), so a broken submodule fails loudly at import time.
- **Identification default:** on a latent dimension where some node has free
  discriminations, `build_default_priors` fixes the θ variance at 1 (shown in
  `summary()`; a type-level `priors.set("theta", ...)` replaces it).
- Covariate coefficients β, κ, γ are drawn from each node's latent residual
  by `gibbs_coef_pooled`.
- **`MCMCResult.log_posterior_trace` is renamed `log_lik_trace`.** It holds
  the data log-likelihood, without prior terms. The progress callback keyword
  `logpost` is renamed `loglik`, and the progress line prints `loglik`.
- **Geweke cutoff:** the multi-chain Geweke line in `console_summary` uses
  the report's `geweke_alpha` (the same cutoff as `convergence_report`).
- A shared guessing group (`c_shared`) containing a logit 3PL node is
  rejected by `Constraints.validate()` (NotImplementedError). Shared guessing
  is supported between probit 3PL nodes only.
- The inverse-Wishart default scale stays 0.01·I (I was tested and biased
  small variances upward).

### Removed
- `ProbitRaschWithCovariates` (a convenience subclass equivalent to
  `ProbitRaschNode(person_covariates=True, item_covariates=True,
  pi_covariates=True)`). Declare covariates via the constructor arguments on any
  node instead (the mechanism is per-instance, not per-subclass).
- `gibbs_beta`, `gibbs_kappa`, `gibbs_gamma` and their `_pooled` wrappers
  (replaced by `gibbs_coef_pooled`).
- `diagnostics.GEWEKE_FAIL` (use `GEWEKE_ALPHA` / `geweke_alpha`).
- `posterior._pointwise_log_lik` (unused, with the same column-lookup bug).

## [0.2.0]

### Added
- Albert–Chib data-augmented Gibbs sampler for probit IRTree nodes.
- Node models: Rasch, 2PL, 3PL, GRM, GPCM, mixed-format, logit and probit links.
- Trees: dichotomous/trichotomous disengagement, distractor, ERS, custom.
- Priors with sensible per-parameter defaults; parameter sharing and estimated
  latent correlations via `Constraints`.
- Convergence diagnostics (R-hat, ESS, MCSE, ACF, Geweke, Heidelberger–Welch)
  and model comparison (WAIC, LOO-CV).
- High-level `irtree_fit` wrapper: parallel chains, warm start, unified result.
