# irtree user guide

How to specify, fit, read, compare and check an IRTree model with irtree 0.4. The sections
follow the order in which a model is built, which is also the order of Section 5
of the paper. For derivations see [full_conditionals.md](full_conditionals.md);
for the internal design see [architecture.md](architecture.md).

Every Python block on this page is run by `tests/test_user_guide.py`, in order,
so the examples work with the version of the package they come with.

1. [Install and overview](#1-install-and-overview)
2. [The tree](#2-the-tree)
3. [The data](#3-the-data)
4. [Node models](#4-node-models)
5. [Sharing and correlation](#5-sharing-and-correlation)
6. [Priors](#6-priors)
7. [Running the sampler](#7-running-the-sampler)
8. [Reading the results](#8-reading-the-results)
9. [The same steps as functions](#9-the-same-steps-as-functions)
10. [Current limits](#10-current-limits)

---

## 1. Install and overview

```bash
git clone https://github.com/Juste-mehou/irtree-0.4.0.git
cd irtree-0.4.0
pip install -e ".[full]"
```

The sampler needs only NumPy and SciPy. The `full` option adds pandas (data
tables and result tables), matplotlib (plots and the HTML report) and patsy
(formulas for covariates).

A model is one `IRTree` object, built one step at a time:

| Step | Method | Required |
|---|---|---|
| Tree | `.tree(spec)` | yes |
| Data | `.data(responses, categories_start=..., ...)` | yes |
| Node models | `.nodes([...])` | yes |
| Sharing and correlation | `.share(...)`, `.correlate(...)` | no |
| Priors | `.prior(parameter, prior, node=None)` | no |
| Run | `.fit(...)` | |

Each step is checked against the steps already given. `.build()` runs every
check and returns the assembled pieces without sampling.

The examples use a small simulated data set: 300 persons, 10 items, and three
response categories (1 = rapid guess, 2 = incorrect, 3 = correct).

```python
import numpy as np
import pandas as pd
import irtree

rng = np.random.default_rng(1)
P, I = 300, 10
female, escs = rng.integers(0, 2, P), rng.normal(size=P)
words = rng.integers(20, 120, I).astype(float)
disengagement = 0.3 * escs + rng.normal(size=P)
ability = rng.normal(size=P)
rapid = rng.normal(size=(P, I)) < disengagement[:, None] - 1.0
correct = rng.normal(size=(P, I)) < ability[:, None] - 0.01 * (words - 60)
Y = np.where(rapid, 1, np.where(correct, 3, 2))

items = [f"item{i}" for i in range(1, I + 1)]
responses = pd.DataFrame(Y, columns=items)            # wide: one row per person
responses.insert(0, "id", np.arange(1, P + 1))
persons = pd.DataFrame({"id": responses["id"], "female": female, "escs": escs})
persons.loc[:9, "escs"] = np.nan                      # ten missing values
item_table = pd.DataFrame({"item": items, "words": words})
```

A complete analysis:

```python
m = (irtree.IRTree()
     .tree(irtree.disengagement_tree(binary=True))
     .data(responses, person_id="id", item_id="item", categories_start=1,
           person_covariates=persons, item_covariates=item_table,
           center=True, scale=True)
     .nodes([irtree.node("rasch", person_cov=["escs"]),
             irtree.node("2pl", item_cov=["words"])]))
fit = m.fit(chains=4, iters=4000, seed=2026)
fit.summary_df()
```

---

## 2. The tree

A tree is an `IRTreeSpec`. Its mapping matrix has one row per response category
and one column per node. An entry is the outcome at that node on the path to the
category, and `np.nan` where the path does not reach the node.

```python
nan = np.nan
M = np.array([[0,   0,   1, nan],     # strongly disagree
              [0,   0,   0, nan],     # disagree
              [1, nan, nan, nan],     # neither
              [0,   1, nan,   0],     # agree
              [0,   1, nan,   1]])    # strongly agree
likert = irtree.IRTreeSpec(
    mapping=M,
    node_to_latent=(1, 2, 3, 3),      # nodes 3 and 4 share dimension 3
    category_names=("SD", "D", "N", "A", "SA"),
    node_names=("midpoint", "direction", "extreme_neg", "extreme_pos"))
print(likert.summary())
```

| Argument | Meaning |
|---|---|
| `mapping` | the mapping matrix, categories × nodes |
| `node_to_latent` | the latent dimension of each node, numbered from 1. Without it, every node has its own dimension |
| `category_names`, `node_names` | labels for output |
| `values_start` | 1 if the outcomes in `mapping` are coded from 1 instead of 0 |

Ready-made trees: `disengagement_tree(binary=True)` (3 categories),
`disengagement_tree(binary=False)` (4 categories, partial credit at the ability
node), `distractor_tree()` and `ers_tree()`.

Nodes and dimensions are numbered from 1 everywhere in the interface.

---

## 3. The data

`.data()` takes pandas data frames or paths to CSV files. Tables are joined by
person and item identifiers, never by row order.

### Responses

- **Wide:** one row per person, one column per item. The column names are the
  item identifiers. If the table has other columns, name the items with
  `item_columns`.
- **Long:** one row per person and item, with columns `person_id`, `item_id` and
  `response_col`.

The layout is detected; `responses_layout="wide"` or `"long"` sets it.

### Covariates

| Kind | Argument | Table |
|---|---|---|
| person | `person_covariates` | one row per person |
| item | `item_covariates` | one row per item |
| person-by-item | `cell_covariates` | one row per person and item (long) |

Everything can also come in one long table. `roles` then says which columns are
of which kind (`X` person, `Q` item, `W` person-by-item):

```python
long = responses.melt(id_vars="id", var_name="item", value_name="response")
long = long.merge(persons, on="id").merge(item_table, on="item")
long["position"] = rng.permuted(np.tile(np.arange(I), (P, 1)), axis=1).ravel()

m_long = (irtree.IRTree(tree=irtree.disengagement_tree())
          .data(long, person_id="id", item_id="item", response_col="response",
                categories_start=1,
                roles={"X": ["female", "escs"], "Q": ["words"], "W": ["position"]},
                center=True, scale={"X": ["escs"], "Q": True, "W": True}))
```

### Arguments

| Argument | Default | Meaning |
|---|---|---|
| `categories_start` | none, required | 1 if the categories are coded 1 to K, 0 if coded 0 to K−1. There is no default because a wrong value can shift every response by one category without an error |
| `missing_codes` | `(99,)` | codes for a missing response, as numbers or as text: 99 also stands for "99" in a table read as text. Empty cells are always missing |
| `covariate_missing_codes` | `(99,)` | the same for covariates. The codes are looked for in the tables as given, before formulas, `center` and `scale` |
| `center`, `scale` | `False` | `True` for every column that is not constant, or a dictionary such as `{"X": ["escs"], "Q": True}` |
| `formulas` | none | patsy formulas per kind, such as `{"X": "C(gender) + escs"}` |
| `drop_intercept` | `True` | drops the intercept that patsy adds to each formula |
| `verbose` | `True` | reports rows that match no response, and units with no covariate row |

**Missing responses** do not enter the likelihood. This is appropriate when they
are missing at random; otherwise, model them as a category of the tree. A response
that is not a whole number, such as 2.5, is refused.

**Missing covariate values** are parameters, drawn at each iteration. Their
default N(0, 1) prior suits standardized covariates, so use `center` and `scale`
for covariates with missing values. A missing value in a categorical term of a
formula, such as `C(group)`, is refused: give missing values a category of their
own in the table, or leave the term out. Functions of a formula that use the whole
column, such as `center(x)` or `bs(x, df=4)`, do not skip missing values and are
refused as well: use `center` and `scale`, or add the finished column to the table.

**Intercepts.** No intercept column is needed: the estimated location mean of
each location group is its intercept (Section 6). Centering is optional. It only
changes the covariate values to which the location mean refers.

---

## 4. Node models

`.nodes()` takes one model per node, in the order of the tree. `irtree.node()`
builds it from a short name:

| Short name | Class | Model of an item at the node | Link | Updates |
|---|---|---|---|---|
| `"rasch"`, `"1pl"` | `ProbitRaschNode` | Rasch | probit | exact, after a Metropolis-Hastings update of the traits and item parameters |
| `"2pl"` | `ProbitTwoPLNode` | two-parameter | probit | exact, after a Metropolis-Hastings update of the traits and item parameters |
| `"3pl"` | `ProbitThreePLNode` | three-parameter | probit | exact, after a Metropolis-Hastings update of the traits and item parameters |
| `"grm"` | `GRMNode` | graded response | probit | exact, after a Metropolis-Hastings update of the traits and thresholds (and discriminations) |
| `"logit-rasch"`, `"logit-1pl"` | `LogitRaschNode` | Rasch | logit | Metropolis-Hastings |
| `"logit-2pl"` | `LogitTwoPLNode` | two-parameter | logit | Metropolis-Hastings |
| `"logit-3pl"` | `LogitThreePLNode` | three-parameter | logit | Metropolis-Hastings |
| `"logit-grm"` | `GRMNode(link="logit")` | graded response | logit | Metropolis-Hastings |
| `"gpcm"` | `GPCMNode` | generalized partial credit | logit | Metropolis-Hastings |
| `"pcm"` | `PCMNode` | partial credit | logit | Metropolis-Hastings |

A short name without a link means probit, except `"gpcm"` and `"pcm"`, which are
logit models. "Updates" refers to the traits, item parameters and coefficients
under the default priors. A probit graded response node with discriminations is
updated by Metropolis-Hastings as a whole when it is mixed, when its
discriminations are shared or correlated across nodes, or when its thresholds
are shared.

At probit nodes the traits of each person, and at binary probit nodes the
parameters of each item, first move with the latent responses integrated out.
This keeps persons who answer every item alike (no rapid guess, for example),
and steep, very easy or very hard items, mixing. Neither update needs tuning.
Items shared or correlated across binary probit nodes are included. The update is
skipped when an item parameter is shared with another kind of node (a logit node,
for example); such items can mix more slowly.

### Options

| Option | Nodes | Meaning |
|---|---|---|
| `person_cov`, `item_cov`, `pi_cov` | all | covariates that enter the node, by column name; `True` for every column of that kind |
| `common_discrimination=True` | nodes with discriminations | one discrimination for all items of the node |
| `n_outcomes` | graded response, partial credit | number of outcomes, the same for all items |
| `pseudo_item_outcomes` | graded response, partial credit | number of outcomes of each item, in the order of the items (a mixed node) |
| `discrimination` | `"grm"` (default `False`), `"gpcm"` (default `True`) | one discrimination per item |

Discriminations can only be positive. When an item relates negatively to the
rest score of its node (persons higher on the trait defined by the other items
tend to have lower outcomes on it), its discrimination is held near 0, and the
package warns before sampling. The warning names the item and gives the
correlation, not a cause: check the key, the wording and the content of the item,
and whether it fits the dimension. Items are never recoded or removed. Nodes
without item-specific discriminations are not checked.

A mixed node, with six items of two outcomes and four of three:

```python
mixed = irtree.node("grm", pseudo_item_outcomes=[2]*6 + [3]*4, discrimination=True)
```

All polytomous items at one node must have the same number of outcomes.

### Covariates at a node

The data step makes covariates available. A covariate enters the model only at
the nodes that name it, so nodes can use different covariates:

```python
m_long.nodes([irtree.node("rasch", person_cov=["female", "escs"], pi_cov=["position"]),
              irtree.node("2pl", item_cov=["words"])])
m_long.build();
```

- Nodes that share a latent dimension must name the same person covariates,
  because they share one coefficient vector.
- Nodes that share item locations must name the same item covariates.
- All covariate terms are added to the linear predictor. A positive person
  coefficient raises the trait. A positive item coefficient raises the
  probability of outcome 1, so it lowers the location.

### One link per dimension

All the nodes of one latent dimension must use the same link, because the units
of the two links differ by a factor of about 1.7. Mixing them raises an error.
Different dimensions can use different links.

### Your own node model

Subclass `CustomNode` and write `log_prob`, the log-probability of each
pseudo-item response as a persons × items array. All its parameters are then
updated by Metropolis-Hastings. The example uses a complementary log-log link:

```python
class CLogLogNode(irtree.CustomNode):
    n_outcomes = 2

    def log_prob(self, y_star, theta_r, b_r, a_r=None, c_r=None, offset=None):
        eta = theta_r[:, None] - b_r[None, :]
        if offset is not None:                 # covariates of the node
            eta = eta + offset
        rate = np.exp(np.clip(eta, -30, 6))    # -log Pr(Y* = 0)
        log_p1 = np.log(-np.expm1(-rate) + 1e-300)
        return np.where(y_star == 1, log_p1, -rate)

custom = irtree.IRTree(tree=irtree.disengagement_tree(),
                       nodes=[CLogLogNode(), irtree.node("rasch")])
custom.data(responses, person_id="id", categories_start=1)
custom_fit = custom.fit(chains=1, iters=4000)
```

The likelihood must depend on the trait and the location only through their
difference (issue #29). To run several chains, define the class in a module that
can be imported, not in a notebook cell.

---

## 5. Sharing and correlation

Each call names one group. Call again to add groups.

| Call | Effect | Numbers refer to |
|---|---|---|
| `.share(b=[2, 3])` | each item keeps one location (or one set of thresholds) at these nodes | nodes |
| `.share(a=[2, 3])` | one discrimination per item at these nodes | nodes |
| `.share(c=[2, 3])` | one lower asymptote per item at these nodes | nodes |
| `.share(gamma=[2, 3])` | one vector of person-by-item coefficients | nodes |
| `.correlate(b=[2, 3])` | the locations of an item are correlated across these nodes | nodes |
| `.correlate(a=[2, 3])` | the discriminations of an item are correlated across these nodes | nodes |
| `.correlate(theta=[1, 3])` | only these traits are correlated | dimensions |

Traits need no call: by default, all are correlated. `.correlate(theta=...)`
limits the correlations to the sets you name. Nodes share a trait through
`node_to_latent` in the tree.

The extreme response style tree, with one discrimination per item at the two
extremity nodes and correlated locations:

```python
likert4 = pd.DataFrame(rng.integers(1, 5, size=(P, I)), columns=items)
likert4.insert(0, "id", np.arange(1, P + 1))
ers = (irtree.IRTree(tree=irtree.ers_tree())
       .data(likert4, person_id="id", categories_start=1)
       .nodes([irtree.node("2pl"), irtree.node("2pl"), irtree.node("2pl")])
       .share(a=[2, 3])
       .correlate(b=[2, 3]))
ers.build()["constraints"].summary()
```

### Restrictions

| Group | Requirement at every node of the group |
|---|---|
| `share(b=...)` | the same number of outcomes; at mixed nodes, the same `pseudo_item_outcomes` |
| `share(a=...)` | one discrimination per item (not Rasch, not a common discrimination) |
| `share(c=...)` | probit three-parameter items |
| `share(gamma=...)` | the same person-by-item covariates |
| `correlate(b=...)` | items with two outcomes; no two nodes that share locations; no node in two groups |
| `correlate(a=...)` | one discrimination per item; no two nodes that share discriminations; no node in two groups |

To correlate three nodes with each other, use one group: `correlate(b=[1, 2, 3])`,
not `[1, 2]` and `[2, 3]`.

Two checks are left to you for now. Locations or discriminations shared by a
probit and a logit node (issue #16), or by a graded response and a partial credit
node (issue #15), are accepted, but the shared value has no clear meaning.

---

## 6. Priors

Every parameter has a default prior, so this step is optional. `.prior()` changes
one, for all nodes or for one node:

```python
m.prior("a", irtree.TruncNormalPrior(1, 0.25, lower=0), node=2)
m.prior("theta.correlation", irtree.LKJPrior(eta=2.0))
b = m.build()
b["priors"].summary(b["constraints"])  # every prior in force, and its level
```

### Parameter names and defaults

| Name | Parameter | Default |
|---|---|---|
| `"theta"` | traits | N(0, σ²), σ² ~ inverse-gamma(1, 1); σ² = 1 on a dimension whose nodes all have discriminations |
| `"b"` | locations, thresholds, steps | N(μ, τ²), μ ~ N(0, 5), τ² ~ inverse-gamma(1, 1), one μ and one τ² per location group (two of each at a mixed node) |
| `"b.binary"`, `"b.poly"` | the same, for the binary and the polytomous items of a mixed node | as `"b"` |
| `"a"` | discriminations | N(1, 0.5) truncated to a > 0 |
| `"c"` | lower asymptotes | beta(5, 17) |
| `"beta"`, `"kappa"`, `"gamma"` | person, item and person-by-item coefficients | N(0, τ²), τ² ~ inverse-gamma(1, 1), one τ² per group |
| `"X_missing"`, `"Q_missing"`, `"W_missing"` | missing covariate values | N(0, 1) |
| `"theta.correlation"` | trait correlations | LKJ(1) |
| `"b.correlation"`, `"a.correlation"` | correlations declared with `.correlate()` | LKJ(1) |

**Shared parameters.** Nodes that share a trait, a location, a discrimination or
a coefficient have one parameter, so it has one prior. A prior set with `node=`
on any one of them applies to all of them. Different priors on two of them are
refused, because one parameter cannot have two priors.

The second argument of every normal prior is a **variance**, not a standard
deviation. For discriminations correlated across nodes, the variance of each
group is estimated by default, with a half-normal(0, 0.5) prior on its square
root, and the mean stays at 1.

### Fixed or estimated

In a prior, a number fixes a mean or a variance, and a prior in its place
estimates it:

```python
fixed_effects = irtree.NormalPrior(0, 10)                                # nothing estimated
known_mean = irtree.NormalPrior(0, irtree.InvGammaPrior(1, 1))           # variance estimated
default_b = irtree.NormalPrior(irtree.NormalPrior(0, 5), irtree.InvGammaPrior(1, 1))
m.prior("b", irtree.NormalPrior(irtree.NormalPrior(0, 5), irtree.InvGammaPrior(1, 0.1)))
```

A new prior on `"b"` replaces the whole prior, so repeat the inner
`NormalPrior(0, 5)` to keep the location mean estimated. Only the mean of the
locations can be estimated. The mean of the traits is always 0, because it fixes
the origin.

**Fixing the location mean.** The node then needs an intercept to capture the gap
between the traits and the locations, unless the fixed value is the true gap. Add
a column of ones to the item covariates:

```python
item_table["one"] = 1.0
fixed = (irtree.IRTree(tree=irtree.disengagement_tree())
         .data(responses, person_id="id", item_id="item", categories_start=1,
               item_covariates=item_table, center=True)   # leaves "one" unchanged
         .nodes([irtree.node("rasch", item_cov=["one"]),
                 irtree.node("rasch", item_cov=["one", "words"])])
         .prior("b", irtree.NormalPrior(0, irtree.InvGammaPrior(1, 1))))
fixed.build();
```

With an estimated mean, a column of ones repeats the location mean. The package
warns, and the column should be removed.

### Priors each parameter accepts

| Parameter | Accepted | Update |
|---|---|---|
| traits, locations, coefficients | `NormalPrior` without bounds | exact at probit nodes |
| their variances | a number or `InvGammaPrior`; `HalfNormalPrior` also for `"theta"` | exact for `InvGammaPrior`, unless the parameters are correlated |
| discriminations | `NormalPrior` or `TruncNormalPrior` with `lower=0` or higher, and an optional `upper`; `LogNormalPrior` | exact at binary probit nodes for the first two, Metropolis-Hastings for the third |
| lower asymptotes | `BetaPrior` | exact at probit nodes |
| correlations | `LKJPrior(eta)` (with `lower` and `upper` for two members), `InverseWishartPrior(scale, df)`, `FixedCorrelation(rho)`; for two members, also a `NormalPrior` or `BetaPrior` on (−1, 1) | slice sampling, with nothing to tune; exact for the inverse-Wishart (not for discriminations) |

Anything else is refused, with the accepted alternatives, when the prior is set
or when the fit starts. In particular, bounds are refused on the prior of an
estimated variance, on the correlations of three or more members, and on
discriminations correlated across nodes (other than `lower=0`). Discriminations
correlated across nodes also need a `NormalPrior` or `TruncNormalPrior`, and a
prior is refused at a node that does not have the parameter.

**Scale.** On a dimension whose nodes all have discriminations, an estimated trait
variance leaves the scale to the prior on the discriminations. The package warns.

---

## 7. Running the sampler

```python
fit = m.fit(chains=4, iters=4000, seed=2026)
```

| Argument | Default | Meaning |
|---|---|---|
| `chains` | 4 | number of chains, run in parallel |
| `iters` | 2000 | iterations per chain, warm-up included |
| `warmup` | `"evidence"` | adaptive warm-up. A number, such as `500`, sets a fixed length |
| `n_warmup` | 0 | with adaptive warm-up, a cap on its length (0 = automatic) |
| `min_keep` | 1000 | with adaptive warm-up, the draws kept per chain at least |
| `seed` | 42 | master seed. Each chain gets its own seed from it |
| `thin` | 1 | keep every `thin`-th draw |
| `workers` | one per chain, up to the number of cores | parallel processes |
| `warm_start` | `True` | start the locations from the observed proportions |
| `starts` | `"spread"` | give each chain after the first its own starting values, so that R-hat can show whether the chains have forgotten them; `"same"` starts all chains alike |
| `chain_dtype` | `"float32"` | `"float64"` stores the draws in double precision |
| `progress`, `print_every` | `True`, about ten reports | with one chain, a progress line; with several, a line as each finishes |

**Adaptive warm-up.** Each Metropolis-Hastings block tunes its proposal until its
acceptance rate has stayed near its target for three windows of 100 iterations,
or until the cap (at most half of the run). Draws are kept once every block has
stopped tuning. When no block needs tuning, the first 600 iterations are discarded.
This is the case for trees of 2PL and 3PL probit nodes under the default priors. (At
Rasch nodes the trait variances are estimated, and those of correlated traits need
tuning.) A run needs about 1,600 iterations or more; for a shorter trial run, use a
fixed warm-up:

```python
trial = m.fit(chains=1, iters=300, warmup=100)
```

On Windows and macOS, a script that runs several chains must call `fit()` under
`if __name__ == "__main__":`.

---

## 8. Reading the results

| Question | Where |
|---|---|
| Did the chains converge? | [Convergence](#convergence) |
| What are the estimates? | [Estimates and draws](#estimates-and-draws), [Logistic metric](#logistic-metric) |
| Which model predicts better? | [Comparing models](#comparing-models) |
| Could the model have produced the data? | [Checking the model](#checking-the-model) |

Only the convergence verdict is computed when the fit ends. Everything else is
computed when asked for.

### Convergence

`fit()` prints a short verdict. The details are in tables:

```python
report = fit.diagnostics()
report.overview            # one row: status, chains, draws, counts
report.by_kind             # worst values per kind of parameter
report.flagged             # parameters to look at, with the reason
report.params              # every diagnostic for every parameter
report.sampler             # acceptance rate and end of warm-up per block
```

| Status | Meaning |
|---|---|
| PASS | no sign of a problem |
| WARN | usable, but check: low effective sample size, large Monte Carlo error, or R-hat above 1.01. With one chain, also one stationarity test that fails even without the first half of the draws |
| FAIL | R-hat above 1.05, or draws that never change. With one chain, also both stationarity tests failing in this way |
| FIXED | held at a value by the model, such as a trait variance fixed at 1; no diagnostics |

Parameters are flagged when R-hat is above 1.01, the bulk or tail effective
sample size is below 400, or the Monte Carlo standard error of the mean is above
0.10 posterior standard deviations.

| Measure | Question |
|---|---|
| R-hat | do the chains, and the two halves of each chain, agree in location and spread? |
| bulk ESS | how many independent draws is the center of the posterior worth? |
| tail ESS | the same for its 5% and 95% points |
| MCSE | how far may the posterior mean be from its exact value, because the run is finite? |

With one chain there is no R-hat, and the Geweke and Heidelberger-Welch tests
take its place. Both look for drift in the mean. When a parameter fails, the test
is repeated without the first 10% of the draws, then 20%, up to 50%. The discard
is a diagnosis only: the estimates still use every kept draw, so run again with a
longer warm-up. A parameter that passes after a discard keeps its status, because
some fail on the full chain by chance (at least 0.3% for Geweke and 5% for
Heidelberger-Welch). The console and the report say how many needed a discard: many
more than that mean that the warm-up was too short. With several chains
these two tests are not computed. The
autocorrelations are reported to help explain a low effective sample size and set
no status.

**What a flag suggests, and what to do**

| Flag | It suggests | What to do |
|---|---|---|
| R-hat above 1.01 | the chains mix slowly and do not fully agree yet | run longer |
| R-hat above 1.05 | the chains have not reached the same distribution | look at the trace plots, then run longer with a longer warm-up; if the chains stay in different places, review the model and the priors |
| one stationarity test fails (one chain) | the mean may still be drifting | look at the trace plot; run longer, or run several chains |
| both stationarity tests fail (one chain) | the mean is still drifting | run again with a longer warm-up |
| low bulk or tail ESS | too few effective draws for the center, or for the limits, of the posterior | run longer; thinning does not help |
| MCSE above 0.10 posterior SD | the posterior mean is imprecise | run longer |
| the draws never change | every proposal was rejected, or the starting value cannot be left | do not use the parameter; look at the acceptance rates (`report.sampler`) and review the model and the priors |

A status directs attention; it does not replace judgment:

- With many parameters, a few are flagged by chance. Look at how many are flagged
  and of which kind (`report.by_kind`) before looking at single ones.
- What matters is the role of the parameter in your analysis. A low effective
  sample size for one person's trait has little consequence when the trait
  correlation is the result you report.
- Do not interpret a parameter with a FAIL before you know its cause. Start with
  its trace plot, which `fit.report()` shows next to an explanation of every
  diagnostic of each flagged parameter.

### Estimates and draws

```python
fit.summary_df()                              # mean, SD, quantiles, 95% HDI, ESS
fit.coef()["b.mean_1"]                        # one posterior mean, by name
fit.credible_interval(level=0.90, method="eti")
fit.draws(kind=["rho", "beta"])               # draws as a data frame
fit.draws_array(kind="theta")                 # (array: chains × draws × parameters, names)
```

### Parameter names

Names carry the node (or the nodes that share the parameter, joined by `&`), then
the person, item or covariate, numbered from 1 in the order of the data.

| Name | Parameter |
|---|---|
| `theta_1_25`, `theta_2&3_25` | trait of person 25 on the dimension of node 1, or of nodes 2 and 3 |
| `b_1_4` | location of item 4 at node 1 |
| `b_2_4_thresh_1`, `b_2_4_tau1` | first threshold or step of item 4, at a node with one format or a mixed node |
| `a_2_4`, `c_2_4` | discrimination, lower asymptote |
| `sigma2_1` | trait variance |
| `b.mean_1`, `b.variance_1` | mean and variance of the locations; at a mixed node `b.mean.binary_1`, `b.mean.poly_1`, `b.variance.binary_1`, `b.variance.poly_1` |
| `b.mean.binary_1`, `b.mean.poly_1` | location means at a mixed node |
| `rho_1_2` | correlation between dimensions 1 and 2 |
| `b.rho_2_3`, `a.rho_2_3` | correlations of locations or discriminations |
| `beta_1_escs`, `kappa_2_words`, `gamma_1_position` | coefficients |
| `beta.variance_1` | variance of a group of coefficients |
| `X_missing_7_2` | person 7's missing value on the second person covariate |

### Logistic metric

`fit.to_logit()` reports a probit fit in logistic units (factor 1.702), with a
`factor` column that shows what each value was multiplied by. The conversion is
approximate: a logit refit usually differs by 1 to 3%, and by more at a node
with a rare outcome.

```python
fit.to_logit()
```

### Comparing models

`irtree.compare()` compares fitted models on how well each predicts the
responses of a person it has not seen.

```python
rasch = (irtree.IRTree(tree=irtree.disengagement_tree())
         .data(responses, person_id="id", categories_start=1)
         .nodes([irtree.node("rasch"), irtree.node("rasch")])
         .fit(chains=4, iters=4000, seed=2026))
cmp = irtree.compare({"Rasch": rasch, "2PL": fit})
print(cmp)                                    # the LOO comparison and how to read it
cmp.table()                                   # the same as a data frame
```

The models are ordered by leave-one-person-out cross-validation (PSIS-LOO),
best first.

| Column | Meaning |
|---|---|
| `elpd_loo`, `se` | the model's score (higher is better) and its standard error |
| `elpd_diff`, `se_diff` | difference from the best model, computed person by person, and its standard error |
| `mcse_diff` | Monte Carlo error of the difference |
| `weight` | stacking weight: the share of the model in the mixture that predicts best |
| `p_loo` | effective number of parameters |
| `high_k` | persons whose LOO value is unreliable |

How to read it:

* A difference within two standard errors is not evidence for either model.
  The printed notes say so.
* The standard error reflects the sampling of persons, and the Monte Carlo
  error the finite length of the chains. When the Monte Carlo error is not
  small next to the standard error, run longer chains. Model comparison needs
  longer chains than the estimates do.
* `k` is computed for every person. Above its threshold (0.7 with 2,000 draws
  or more), the LOO value of that person is unreliable, and a warning is
  raised.

The models must have been fitted to the same data: the same persons, the same
observed categories and the same missing responses. `compare()` stops
otherwise. A tree that treats omitted responses as a category cannot be
compared with a tree that treats them as missing, because the two predict
different data.

**WAIC and DIC** are computed from the same table and shown on request, on the
deviance scale (lower is better):

```python
cmp.table(criteria="all")                     # looic, waic, dic and their penalties
```

The DIC is the marginal version: person traits are integrated out (Merkle,
Furr & Rabe-Hesketh, 2019), with the penalty of Spiegelhalter et al. (2002).
Do not compare it with a conditional DIC, in which traits count as parameters
(the usual output of BUGS, JAGS and Stan).

**One model.** Each criterion is also a method of the fit:

```python
fit.loo()                                     # elpd_loo, se, mcse, p_loo, k per person
fit.waic()
fit.dic()
```

**What is computed.** All three criteria use the marginal likelihood: for each
draw and person, the probability of the person's responses with the traits
integrated out (`fit.marginal_log_lik()`). The trait sampled for a person is
not used, because it was learned from that person's own responses. Missing
person covariate values are integrated out for the same reason. The integral
is computed by adaptive Gauss-Hermite quadrature, with 7, 11 or 17 points per
dimension: the smallest number whose results differ from the next one's by
less than 0.01. The table is computed once and kept, and nothing is computed
until a criterion is asked for. Its cost grows with the number of persons,
items and draws, and multiplies with the number of correlated dimensions.

### Checking the model

Comparing models says which one predicts better. It does not say whether the
best one is adequate. `fit.ppmc()` asks that second question: could the model
have produced these data? It simulates datasets from the fitted model and
compares the real data with them (posterior predictive model checking;
Sinharay, Johnson & Stern, 2006).

```python
check = fit.ppmc()                            # 1,000 simulated datasets, all statistics
print(check)                                  # what stands out, by statistic and node
check.table("mantel_haenszel", node=2)        # observed, replicated mean and SD, difference
check.plot("mantel_haenszel", node=2)         # a matplotlib figure
```

Each simulated dataset uses the shared parameters of one posterior draw and a
new trait for every person, drawn from the population of that draw. It keeps
the persons, items, covariate values and missing responses of the real data.

| Statistic | What it is | What it detects |
|---|---|---|
| `biserial`, `biserial_sd` | correlation of an item's outcome at a node with the rest score; its SD over the items of the node | items that discriminate unequally |
| `mantel_haenszel` | how strongly two items go together at a node among persons with a similar rest score | dependence that the trait does not explain; extra dimensions |
| `category_counts`, `category_counts_chisq` | how many persons used each category 0, 1, 2, ... times; one summary per category | a trait distribution that is not normal; guessing |

What a statistic can show depends on the node model. The biserial says most at a
node without slopes. With slopes, each item has a parameter for it, so a mismatch
points to something else, such as guessing; at a 3PL node a good biserial is weak
evidence of fit. No item parameter relaxes what the other two check. Nothing here
checks the correlation between dimensions directly: use your own statistic.

The share of each category at an item is not offered: the item locations fit
it, so it looks fine under any model.

How to read it:

* The table gives, for each item or pair, the observed value, the mean and SD of
  the simulated values (`rep_mean`, `rep_sd`), their 95% interval, and the
  `difference`: the simulated mean minus the observed value. A negative difference
  means that the data show more than the model produces; a positive one, less.
* Read the two numbers together. The difference is the size of the misfit, in the
  units of the statistic; whether it matters depends on your use of the model. The
  SD is how much the statistic varies from one simulated dataset to the next. A
  difference that is small next to the SD is what chance alone produces.
* The Mantel-Haenszel statistics are given as logarithms, where 0 means no
  association. A value of `inf` is the strongest association there is (two items
  with identical answers have it), and `-inf` the strongest negative one. Very easy
  or very hard items can have one by chance. Look at the interval then: it reaches
  `inf` when the simulated datasets often have one too. `print(check)` names the
  pairs for which they almost never do.
* `print(check)` counts the values outside the 95% interval and the differences
  beyond 3 SDs. This says where to look; it is not a test, and with many pairs a
  few occur by chance. For category counts only the interval is used, because an
  SD says little about a count that is almost always 0.
* `print(check)` also names the items and pairs that it leaves out. They have no
  value to compare, because too few persons reached the node on `min_items=5` other
  items, or because nearly everyone answers an item alike.
* Plots show the 90% interval (thick) and the 95% interval (thin). A filled circle
  is an observed value outside the 95% interval.
* Read patterns, not single values: all the pairs of one item, or a block of
  items that go together more than the model allows. The matrix drawn by
  `plot()` shows such blocks. No pass or fail label is given.
* A model that passes every check is not proven right; it is not shown wrong
  on the features that were checked.

**The rest score in a tree.** A person has an outcome at a node only on the
items where they reached it, so the rest score is the share of 1s among the
other items reached, cut into `bins=5` equal intervals. Persons who reached
the node on fewer than `min_items=5` other items are left out of the
statistics that use it.

**Nodes with more than two outcomes** are simulated, and `category_counts`
covers them, but the biserial and Mantel-Haenszel statistics need two
outcomes. `print(check)` lists the nodes left out.

**Other summaries.** `check.replicated(name)` returns the observed and the
simulated values, from which any other summary can be computed:

```python
observed, simulated = check.replicated("biserial_sd")     # (elements,), (datasets, elements)
(simulated > observed).mean(axis=0)                       # e.g. a posterior predictive p-value
```

**Your own statistic** is a function of one dataset. It is applied to the real
data and to every simulated dataset:

```python
def rapid_spread(y):                          # y: persons by items, your codes, NaN if missing
    return np.nanstd(np.nanmean(y == 1, axis=1))   # how much persons differ in rapid guessing

fit.ppmc(statistics=[], statistic=rapid_spread).table("rapid_spread")
```

**The simulated datasets** themselves:

```python
sims = fit.simulate(100)                      # one dataset per posterior draw
sims[0]                                       # one dataset, laid out like your responses
sims.array                                    # all: datasets by persons by items (-1 if missing)
sims.frame(datasets=range(5))                 # long table: dataset, person, item, response
sims.node(2)                                  # the 0/1 outcomes at node 2
sims.observed                                 # the real data in the same layout
```

`fit.ppmc(sims=sims)` checks datasets that were already simulated. They must come
from the same fit: datasets from a fit to other data, or from another fit to the same
data, are refused.

### Plots and report

```python
fit.plot_trace(["rho_1_2", "sigma2_1"])       # matplotlib figures
fit.plot_posterior(["rho_1_2"])
fit.plot_acf(["rho_1_2"])
fit.report("model.html")                      # one self-contained HTML file
```

The report covers convergence and the estimates. It adds LOO, WAIC and the
marginal DIC when one of them was computed before, and never starts that
computation by itself. The posterior predictive checks are not in the report:
use `print(check)`, `check.table()` and `check.plot()`.

---

## 9. The same steps as functions

`IRTree` calls the functions below, which can be used directly, for example with
NumPy arrays. The draws are the same.

| Step | Function or class |
|---|---|
| Data from tables | `load_data(responses, spec=..., ...)` |
| Data from arrays | `expand_data(Y, spec, categories_start=..., X=, Q=, W=, X_names=, ...)`, `center_covariates`, `scale_covariates` |
| Node models | `make_node(name, person_covariates=..., ...)` or the classes of Section 4 |
| Sharing and correlation | `Constraints(b_shared=[[2, 3]], a_shared=, c_shared=, gamma_shared=, b_corr=, a_corr=, theta_corr=)` |
| Priors | `build_default_priors(spec, nodes)`, then `.set(name, prior, node=None)` |
| Run | `irtree_fit(data, spec, nodes, priors=, constraints=, n_iter=, n_chains=, warmup_mode=, n_warmup=, ...)` |
| Compare | `marginal_log_lik(results, data, nodes, spec=, constraints=, priors=)`, then `loo(table)`, `waic(table)`, `dic(table)`; `compare(fits)` |
| Check | `simulate(fit, n=)`, `ppmc(fit, n=, statistics=, statistic=)` |

```python
spec = irtree.disengagement_tree()
data = irtree.expand_data(Y, spec, categories_start=1)
nodes = [irtree.make_node("rasch"), irtree.make_node("2pl")]
priors = irtree.build_default_priors(spec, nodes)
priors.set("theta.correlation", irtree.LKJPrior(eta=2.0))
f = irtree.irtree_fit(data, spec, nodes, priors=priors, n_iter=300, n_chains=1,
                      warmup_mode="fixed", n_warmup=100, progress=False)
```

`irtree.wizard()` builds a model by asking questions, in a notebook or a terminal,
and returns the model with its program.

---

## 10. Current limits

| Limit | Issue |
|---|---|
| Probit and logit nodes cannot share a latent dimension | #33 |
| Shared locations and discriminations are not checked for the same link or the same model family | #16, #15 |
| With three or more correlated discrimination groups, the update of their covariance matrix is approximate (the package warns) | #23 |
| A custom node must depend on trait and location only through their difference | #29 |
| Thresholds and steps can be shared across nodes but not correlated | |
| LOO, WAIC and DIC integrate at most three correlated dimensions, and stop with an error beyond | |
| LOO, WAIC and DIC do not support missing person-by-item covariate values | |
| The association statistics of `ppmc()` cover nodes with two outcomes only | #38 |
| K-fold cross-validation by persons is not available yet | #40 |

The changes in each version are in [CHANGELOG.md](../CHANGELOG.md).
