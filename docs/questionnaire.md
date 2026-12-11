# The Deterministic Questionnaire

*Model-specification questionnaire for `irtree` (package 0.4, checked against
`main` on 2026-12-04). Source: "Week 7 thoughts" (J. M. Mehou), corrected
against the code.*

## Purpose

The questionnaire is the deterministic middle layer between a user's intent and
the package code. Answering it fully specifies an IRTree analysis, and every
complete set of answers compiles to exactly one valid program. The AI overlay
does not write code: it explains, fills in answers, confirms them with the user,
and lets the questionnaire compile them.

Three ways to run an analysis use it differently:

| User | Input | Uses |
|---|---|---|
| **User 1**: knows roughly what they want, some IRTree exposure | the AI overlay | AI asks, explains, fills the questionnaire, confirms |
| **User 2**: knows exactly what they want, basic coding | the questionnaire directly | answers it; reads the compiled code |
| **User 3**: writes code | the package API | the questionnaire's compiled output is the same code |

An analysis has six groups of elements: the tree, the data, the node models,
the constraints across nodes, the priors, and the run settings. Each section
below covers one group.

## How each question is written

| Field | Meaning |
|---|---|
| **ID** | Stable key used by reachability rules, the compiler and the AI |
| **Prompt** | The plain-language question |
| **Description** | Short elaboration, only where the prompt is not self-explanatory |
| **Type** | single, multi, bool, integer, number, text, file, list, matrix |
| **Options** | The bounded answer set (or range) |
| **Default** | Used when unanswered; "required" means no default |
| **Asked when** | The reachability rule, an expression over earlier answers |
| **Maps to** | The code element the answer compiles into |

Every question either has a default or is required, so a form is complete once
the required questions on its path are answered.

## Order of asking

IDs are stable, but the order differs from the numbering in four places: in
long-table mode Q1.4.table (the table) comes before the id-column questions of
Q1.2, so they can show the table's columns; the
covariate questions of Section 2 come **after** Section 4, because a covariate on
a shared parameter must be declared identically on every node that shares it;
Q4.4 (pooling γ) comes after them, because it needs the person×item
declarations of Q2.3; and Q6.2 (outputs) comes before Q6.1, so the reviewed
program includes the outputs and the confirmation is the last answer.

```
Section 0 → Section 1 → Q2.0–Q2.2b → Q4.0–Q4.3 → Q2.3–Q2.3a → Q4.4 → Section 3 → Section 5 → Q6.2 → Q6.1
```

## Implementation

`irtree.questionnaire` is this document as code, and the shared core of every
interface (text prompts, notebook form, web page, AI interviewer).
`questions.py` holds the questions as data, with each one's reachability rule,
options, default and check. `Form` keeps the answers and works out the rest:
which questions are asked now, which answers are missing or no longer apply,
and the checks. `compile.py` writes the program, and the objects are built by
running that same program. Interface A is `irtree.wizard()`.

A compound question here is split into sub-questions with dotted ids, so that
every id holds one value: Q1.2 → `Q1.2.table`, `.layout`, `.person_id`,
`.item_id`, `.response_col`, `.item_columns`, `.categories_start`; Q1.4 →
`Q1.4.table`, `Q1.4.roles[X|Q|W]`; Q3.2 → `Q3.2.scope`, `.family`, `.mean`,
`.variance`, `.value`, `.alpha`, `.beta`, `.scale`, `.c_alpha`, `.c_beta`;
Q3.3c → `Q3.3c.prior`, `.eta`, `.rho`, `.mean`, `.variance`, `.alpha`, `.beta`.
A question asked per node, covariate kind, prior parameter or correlation
family carries the index in brackets: `Q2.1[2]`, `Q1.7[X]`, `Q3.2.mean[b]`,
`Q3.3b[theta]`. An answer is kept only while its question is still asked and the
answer is still valid, and changing the tree clears the answers of Sections 2–4.

**Examples built from the user's own answers and data.** A question gets a
sample answer, written exactly as it would be typed, with a note saying where
it comes from (`examples.py`), when the example can be built from the user's
data or other answers, or shows a format that is not obvious (a matrix,
groups, lists). An example that would only repeat the listed choices is not
written.

| Question | The example comes from |
|---|---|
| Q0.3a, Q1.2.categories_start, Q1.5.responses | the codes found in the responses table: the run of consecutive codes is the categories, its first code is the starting code, any other code is a likely missing code; text answers get a recode hint |
| Q0.3b–Q0.3d | K, R and the outcomes per node, matched to the tree shapes that fit: a chain (each node on one branch, so the (m − 1) add up to K − 1), midpoint first (midpoint, direction, extremity for K = 5), crossed (every node on every path, e.g. direction then extremity for K = 4). The matrix example lays out each fitting shape as a table; every one is accepted by `IRTreeSpec` |
| Q0.3e, Q0.4a | a trait numbering; node and category names of the shape or built-in tree |
| Q1.2.table, Q1.3, Q1.4.table | the tables supplied to `wizard(tables=...)`, else the CSV/TSV files in the working folder or its `data/` folder |
| Q1.2.person_id, .item_id, .response_col, .item_columns | the columns of that table |
| Q1.4.roles | each column of the long table by what it is constant within: persons (X), items (Q), neither (W) |
| Q1.5.covariates, Q1.6, Q1.7.columns | the covariate values (common missing codes found), their types (`C()` for text or 3–5-level columns) and which columns are continuous |
| Q2.2b.counts | the outcomes observed per item at that node: items with only two are guessed binary |
| Q4.1–Q4.4, Q3.3b | node numbers that can really be grouped (same outcomes, per-item slopes, same person x item columns, one node per sharing group), preferring nodes that share a trait |
| Q3.2 hyperparameters, Q5.1, Q5.2a, Q5.2b, Q5.5 | the other answers: InvGamma β for a prior mean of 1 given α, the largest thinning the iterations allow, a longer run when MH nodes are present |

Every example marked literal is an answer the form accepts (tested on random
paths); an example that may not apply as typed (a file name when no file was
found) is marked as an illustration. Lists accept the `value*count` shorthand:
`2*5, 3*3` is five 2s then three 3s.

**What is shown where.** The content of a question (prompt, choices, default,
example, explanation, the code it maps to) is written once; each interface
decides where each part goes. The rule for the text wizard:

| Part | Where | Why |
|---|---|---|
| Prompt, how to answer when not obvious ("any number: e.g. 1, 3"), choices, default or current answer | always | needed to answer |
| Example | under the question, only if it fits on one line (100 characters) **and** its answer is not the one already shown as default | it then saves reading or typing; otherwise it costs a line for nothing |
| Example that is too long (a laid-out matrix) | on `?`; the question is marked "(? shows an example)" | worth seeing, too big to show every time |
| Meaning, the full example and its source, the code it maps to (later, the AI's answer) | on `?` | needed only when unsure |

A notebook form or web page applies its own rule to the same content (the
example as a field's placeholder, `?` as an expandable panel).

**Leaving, coming back, changing an answer.** Every session, new or resumed,
starts with its status (the file, how many answers are saved, the next
section) and the commands, including the few Python calls needed before and
after the wizard; `help` shows them again at any question. The answers are saved, with the
order they were given in, to `.irtree_session.json` in the working folder (or
`path=`); data are not saved, only the names of the supplied tables the
answers use. `exit` saves and leaves; calling `irtree.wizard()` again offers
to resume (a finished session opens at the review), start over, or delete
the saved answers. `forget` at any question deletes them and leaves. `goto`
takes an id (`goto Q5.1`), an id asked per node (`goto Q2.1` lists
`Q2.1[1]`, `Q2.1[2]`) or a line number of `summary`; after a change the
wizard returns to the first question that needs an answer, usually the
review. `back` works across a resume. If a supplied table the answers use is
not supplied again, the wizard stops without touching the saved answers.

## What changed from the Week 7 draft

| ID | Change | Why (from the code) |
|---|---|---|
| Q0.2 | `linear_2node_shared_trait` replaced by `nested_3node_shared_trait`; each topology names its factory | Two binary nodes in sequence give 3 categories, not 4. `ers_tree()` has 3 nodes, nodes 2 and 3 share one trait |
| Q0.3e | **New**: shared traits for custom trees | Without it a custom tree cannot share a trait (`node_to_latent`) |
| Q1.5 | **New**: missing-value codes | Needed by `load_data`; the draft's closing note referred to it but no question asked it |
| Q1.6 | **New** (optional): covariate formulas | `load_data(formulas=...)` |
| Q2.1 / Q2.2 | Merged into one model question (Q2.1); Q2.2 retired | Link and model asked separately allow pairs that do not exist (probit GPCM, logit GRM); PCM was missing |
| Q2.2a | GRM removed from the list | GRM nodes had no discrimination (superseded: see below) |
| Q2.2b | Outcome count taken from the tree; only homogeneous vs mixed asked | The number of outcomes is fixed by Section 0 |
| Q2.3 | Asked after Section 4; choices propagate across shared traits and shared b | Identical declarations are required, else validation fails |
| Q3.1–Q3.2 | Only priors the sampler honours; θ mean fixed at 0; scope (all nodes / one node) added; thresholds, missing-covariate priors and slope variance added | `priors.set()` rejects the rest (0.4 fixes) |
| Q3.3b–c | Shifted Beta and bounded Normal kept for two-member blocks; a-correlation also covers logit nodes with slopes | Both are implemented; logit and GPCM nodes have slopes |
| Q4.2–Q4.3 | Slope sharing excludes GRM and one-slope nodes; guessing sharing is probit 3PL only | Constraint validation (GRM part superseded: see below) |
| Q5.1 | Minimum 1600 iterations in evidence mode for every model | Burn-in floor 600 + 1000 kept draws, Gibbs or not |
| Q5.2a | Meaning of `n_warmup` in each mode corrected | Cap for models with MH, burn-in for pure-Gibbs models |
| Q5.7 | "Cuts burn-in 2–5×" removed | Never measured |
| Section 6 | **New**: compile, validate, confirm | The AI's confirmation step needs the summaries and the validation result |

## What changed since 0.4.0

Package changes merged between 2026-10-25 and 2026-12-10 (see `CHANGELOG.md`,
Unreleased).

| ID | Change | Why (from the code) |
|---|---|---|
| Q1.7 | **New**: center or scale the covariates | `load_data(center=..., scale=...)` |
| Q2.1 | GRM split into four options: with or without slopes, probit or logit; an Update column added | `GRMNode(link="logit")` (key `"logit-grm"`) and `GRMNode(discrimination=True)` |
| Q2.2a | Asked again for a GRM with slopes | `common_discrimination=True` gives such a node one slope; on a GRM without slopes it has no effect |
| Q2.2b | Note added: a mixed GRM with slopes is updated by MH | Not augmentable (`GRMNode.augmentable`) |
| Section 3 | A GRM with slopes counts as a node with free slopes (σ² = 1 rule) and can enter an a-correlation block | Priors and constraints test `has_discrimination` |
| Q4.1–Q4.2 | A GRM with slopes can share slopes; sharing or correlating its slopes, or sharing its thresholds, moves a polytomous GRM to the MH path | `Constraints` validation; run-local routing in `mcmc_sampler` |
| Q6.2 | Diagnostic tables and posterior draws added to the outputs | `fit.diagnostics()`, `fit.draws()` |
| Q3.1–Q3.2 | An estimated slope variance offered at every node with per-item slopes (probit 3PL, shared probit groups, LogNormal family included) | #19 fixed the sampler paths that rejected them |
| Q3.2 | θ and b-group variances in a correlation block are updated by MH, not Gibbs; labels say so | #20 (`_mh_dr_variance`): the conditional is no longer InvGamma once the dimension is correlated |

------------------------------------------------------------------------

## Section 0: The tree (`tree_spec`)

### Q0.1: How do you want to specify the tree?

- **Description:** Built-in picks a ready-made tree from the package (shape at
  Q0.2). Custom means you build the mapping matrix yourself (Q0.3a–e).
- **Type:** single
- **Options:** built-in · custom
- **Default:** required
- **Asked when:** always
- **Maps to:** nothing yet

### Q0.2: Which built-in tree topology?

- **Description:** Each option fixes the number of nodes, the mapping matrix,
  the number of categories, which nodes are polytomous and which share a trait.
- **Type:** single
- **Options:**

  | Option | Shape | Factory |
  |---|---|---|
  | `linear_2node_binary` | node 1 binary → node 2 binary; 3 categories | `disengagement_tree(binary=True)` |
  | `linear_2node_polytomous` | node 1 binary → node 2 three-outcome; 4 categories | `disengagement_tree(binary=False)` |
  | `nested_3node` | node 1 → node 2 on one branch, node 3 on the other; all binary; 4 categories | `distractor_tree()` |
  | `nested_3node_shared_trait` | as `nested_3node`, with nodes 2 and 3 driven by one trait; 4 categories, 2 traits | `ers_tree()` |

- **Default:** required
- **Asked when:** Q0.1 = built-in
- **Maps to:** the factory call (fixes R, M, the categories, `node_to_latent`)

### Q0.2a: Which labels? (optional)

- **Description:** Names only (nodes and categories) for readable output. It
  does not change the model.
- **Type:** single
- **Options** (filtered by Q0.2; generic and custom always available):
  - `linear_2node_binary`: disengagement (node 1 = rapid guess vs engaged;
    node 2 = correct vs incorrect)
  - `linear_2node_polytomous`: disengagement (node 1 = rapid guess vs engaged;
    node 2 = degree of correctness)
  - `nested_3node`: distractor (node 1 = semantically related vs not; node 2 =
    visually similar vs not, unrelated branch; node 3 = correct vs incorrect,
    related branch)
  - `nested_3node_shared_trait`: ERS (node 1 = endorsement direction; nodes 2
    and 3 = extremity on each branch)
  - generic (Node 1, Node 2, …; Category 1, …)
  - custom (enter names at Q0.4a)
- **Default:** the application labels of the factory
- **Asked when:** Q0.1 = built-in
- **Maps to:** `node_names`, `category_names` of the spec (generic: `None`)

### Q0.3a: How many observed categories?

- **Type:** integer ≥ 2
- **Default:** required
- **Asked when:** Q0.1 = custom
- **Maps to:** K, the rows of M

### Q0.3b: How many internal nodes?

- **Type:** integer ≥ 1
- **Default:** required
- **Asked when:** Q0.1 = custom
- **Maps to:** R, the columns of M

### Q0.3c: How many outcomes does each node have?

- **Description:** 2 = binary; more than 2 = polytomous. Fixes the values each
  column of the mapping matrix may contain.
- **Type:** integer ≥ 2, one per node
- **Default:** 2 for every node
- **Asked when:** Q0.1 = custom
- **Maps to:** the allowed entries of each column of M; which nodes are polytomous
- **Example:** node 1 binary, node 2 three-outcome → [2, 3]

### Q0.3d: Build the mapping matrix

- **Description:** One row per observed category, one column per node. A cell
  is the outcome produced at that node on the path to that category, or "—" if
  the path never reaches the node.
- **Type:** matrix K × R; each cell single choice
- **Options:** per cell (k, r): "—" or 0, …, (outcomes of node r) − 1
- **Default:** required
- **Asked when:** Q0.1 = custom
- **Validation:** rows distinct; every node reached by at least one row; each
  node's outcome values contiguous from 0
- **Maps to:** `IRTreeSpec(mapping=M, values_start=0)`, "—" → NaN
- **Example** (verbal aggression, 3 categories, 2 nodes): no = [0, —],
  perhaps = [1, 0], yes = [1, 1]

### Q0.3e: Do any nodes share a latent trait? (new)

- **Description:** Nodes that measure the same trait (e.g. extremity on both
  branches of an ERS tree) share one θ. Give each node a trait number; nodes
  with the same number share it. Their item parameters stay separate unless you
  also share them (Q4.1).
- **Type:** integer per node, 1-based, contiguous labels (1, …, D)
- **Default:** every node its own trait (1, 2, …, R)
- **Asked when:** Q0.1 = custom and R ≥ 2
- **Maps to:** `IRTreeSpec(node_to_latent=(…))`

### Q0.4: Name your nodes and categories? (optional)

- **Type:** bool
- **Default:** no
- **Asked when:** Q0.1 = custom (Q0.2a = custom already asks for names)
- **Maps to:** nothing yet

### Q0.4a: Node names 1…R; category names 1…K

- **Type:** text, one per node and one per category
- **Default:** required
- **Asked when:** Q0.4 = yes, or Q0.2a = custom
- **Maps to:** `node_names`, `category_names`

------------------------------------------------------------------------

## Section 1: Data (`ingest.load_data`)

Responses come as a file path (csv/tsv) or a pandas DataFrame, wide (one row per
person, one column per item) or long (one row per person-item cell).

### Q1.0: Do you have covariates?

- **Description:** Predictors beyond the responses, attached to persons (X),
  items (Q) or person-item cells (W).
- **Type:** bool
- **Default:** required
- **Asked when:** always
- **Maps to:** whether covariate arguments are passed to `load_data`

### Q1.1: How is your data organized?

- **Type:** single
- **Options:** (0) one long table with responses and covariates ·
  (1) one responses table plus one table per covariate kind
- **Default:** required
- **Asked when:** Q1.0 = yes
- **Maps to:** single-table mode (`roles=`) vs separate tables

### Q1.2: Your responses table

- **Description:** Wide: an id column and one column per item (headers become
  item ids). Long: person id, item id and response columns. The first category
  code is 0 or 1.
- **Type:** file/DataFrame + layout (wide, long, auto) + column names
  (person id; for long also item id and response) + first category code (0 or 1)
  + optional item columns (wide only, when the file holds other columns)
- **Default:** required (layout default auto)
- **Asked when:** Q1.0 = no, or Q1.1 = (1)
- **Maps to:** `load_data(responses, person_id=, item_id=, response_col=,
  responses_layout=, item_columns=, categories_start=)`

### Q1.3: Your covariate tables

- **Description:** One entry per table, tagged person (X, joins on person id),
  item (Q, joins on item id) or cell (W, long format, joins on both).
- **Type:** file/DataFrame per table + kind (X, Q, W)
- **Default:** required
- **Asked when:** Q1.1 = (1)
- **Maps to:** `load_data(person_covariates=, item_covariates=, cell_covariates=)`

### Q1.4: Your single long table

- **Type:** file/DataFrame + person id, item id and response columns + first
  category code + the columns that are person, item and cell covariates
- **Default:** required
- **Asked when:** Q1.1 = (0)
- **Maps to:** `load_data(responses, ..., roles={"X": [...], "Q": [...], "W": [...]})`

### Q1.5: Which codes mark missing values? (new)

- **Description:** `NaN` is always missing. List any other codes (e.g. 99). A
  missing response is excluded from the likelihood (valid under MCAR/MAR); a
  missing covariate value is estimated each iteration.
- **Type:** list of numbers, for responses and for covariates
- **Default:** (99,) for both
- **Asked when:** always (covariate codes only when Q1.0 = yes)
- **Maps to:** `missing_codes=`, `covariate_missing_codes=`

### Q1.6: Expand covariates with a formula? (new, optional)

- **Description:** A patsy formula per covariate kind, e.g. `C(gender) + escs`
  (dummy coding, interactions). Needs the `formula` extra.
- **Type:** text per kind (X, Q, W)
- **Default:** none (columns used as given)
- **Asked when:** Q1.0 = yes
- **Maps to:** `load_data(formulas={"X": ..., "Q": ..., "W": ...})`

### Q1.7: Center or scale the covariates? (new, optional)

- **Description:** Centering subtracts each column's observed mean, after the
  tables are aligned, so that the covariate does not shift the traits or
  item locations, whose means are fixed. Scaling divides by the standard
  deviation; both
  together standardize. Constant columns (such as an intercept) and missing
  entries are never changed.
- **Type:** per kind (X, Q, W): single + optional list of columns
- **Options:** as given · center · scale · center and scale (standardize);
  each for all columns of the kind or for the named columns only
- **Default:** as given (off)
- **Asked when:** Q1.0 = yes
- **Warning shown:** covariates with missing values that are not standardized,
  while the missing-value prior stays at its default N(0, 1) (Q3.2), which
  assumes standardized covariates
- **Maps to:** `load_data(center=..., scale=...)`: `True` for every kind, or a
  dict per kind such as `{"X": True, "Q": ["load"], "W": False}` (a list names
  the columns)

------------------------------------------------------------------------

## Section 2: Node models (`node_models`)

One model per node. A node is specified on its own; sharing across nodes is
Section 4.

### Q2.0: Is the same node model used at every node?

- **Type:** bool
- **Options:** yes (specify once, applied to all R nodes) · no (per node)
- **Default:** no
- **Asked when:** R ≥ 2 and all nodes have the same number of outcomes
- **Maps to:** whether Q2.1–Q2.2b are asked once or per node

### Q2.1: Which model governs node r? (merged with the former Q2.2)

- **Description:** Probit models are sampled mostly by exact Gibbs draws (fast,
  little tuning); logit models by Metropolis-Hastings (MH). The link is a
  per-node choice. The Update column is about the item parameters; θ variances
  and the variances of b-groups are drawn exactly unless the traits or groups
  are correlated (then MH, see Q3.2). The Update column says which; it is information, not a
  question.
- **Type:** single
- **Options** (filtered by node r's number of outcomes):

  | Option | Outcomes | Class (`make_node` key) | Update |
  |---|---|---|---|
  | Rasch / 1PL, probit | 2 | `ProbitRaschNode` (`"rasch"`) | Gibbs |
  | 2PL, probit | 2 | `ProbitTwoPLNode` (`"2pl"`) | Gibbs |
  | 3PL, probit | 2 | `ProbitThreePLNode` (`"3pl"`) | Gibbs |
  | Rasch / 1PL, logit | 2 | `LogitRaschNode` (`"logit-rasch"`) | MH |
  | 2PL, logit | 2 | `LogitTwoPLNode` (`"logit-2pl"`) | MH |
  | 3PL, logit | 2 | `LogitThreePLNode` (`"logit-3pl"`) | MH |
  | GRM (graded response, a = 1), probit | ≥ 2 | `GRMNode` (`"grm"`) | Gibbs; thresholds of polytomous items by a Cowles (MH) step |
  | GRM with slopes, probit | ≥ 2 | `GRMNode(discrimination=True)` (`"grm"`, `discrimination=True`) | Binary items as a probit 2PL (Gibbs). Polytomous: θ and coefficients drawn exactly, slopes and thresholds by MH; the whole node by MH when its items are mixed or its slopes or thresholds are shared or correlated across nodes (Section 4, Q3.3) |
  | GRM (a = 1), logit | ≥ 2 | `GRMNode(link="logit")` (`"logit-grm"`) | MH |
  | GRM with slopes, logit | ≥ 2 | `GRMNode(link="logit", discrimination=True)` (`"logit-grm"`, `discrimination=True`) | MH |
  | GPCM (generalized partial credit), logit | ≥ 2 | `GPCMNode` (`"gpcm"`) | MH |
  | PCM (partial credit, a = 1), logit | ≥ 2 | `PCMNode` (`"pcm"`) | MH |
  | custom | any | a user `CustomNode` subclass (code, not a choice) | MH |

- **Default:** Rasch / 1PL, probit (binary nodes); GRM (a = 1), probit
  (polytomous nodes)
- **Asked when:** always, per node
- **Maps to:** `node_models[r] = make_node(key, ...)`; a GRM with slopes adds
  `discrimination=True`
- **Custom:** the form records a reference to the user's class; writing the
  class (its `log_prob`) is Input 3 territory. A custom node is updated by MH.

### Q2.2a: One slope per item, or one slope for the whole node?

- **Description:** Per item lets each item discriminate differently; common
  forces a single slope at this node (parallel items).
- **Type:** single
- **Options:** per item · common
- **Default:** per item
- **Asked when:** Q2.1 ∈ {2PL, 3PL (probit or logit), GPCM, GRM with slopes
  (probit or logit)}
- **Maps to:** `common_discrimination=False / True`. On a GRM it takes effect
  only with `discrimination=True`; the package accepts it without and keeps
  a = 1, so the form never asks it there.

### Q2.2b: Do all items at node r have the same number of outcomes?

- **Description:** Homogeneous: every item has the node's number of outcomes.
  Mixed: give one count per item (e.g. [2, 2, 3, 3]); binary items follow the
  binary form of the model inside the same node. All polytomous items must have
  the same count, equal to the node's. A mixed GRM with slopes is updated
  entirely by MH.
- **Type:** single + (mixed) integer per item
- **Options:** homogeneous · mixed
- **Default:** homogeneous
- **Asked when:** Q2.1 ∈ {GRM, GPCM, PCM}
- **Maps to:** `n_outcomes=` (from Section 0) or `pseudo_item_outcomes=`

### Q2.3: Which covariates act on node r? (asked after Section 4)

- **Description:** Covariates enter the node's linear predictor inside the
  slope: a(θ − b + Xβ + Qκ + Wγ).
- **Type:** multi
- **Options:** none · person (X) · item (Q) · person×item (W)
- **Default:** none
- **Asked when:** Q1.0 = yes
- **Propagation:** nodes sharing a trait (Q0.3e / Q0.2) are asked once for X;
  nodes sharing b (Q4.1) are asked once for Q. The answer is copied to every
  member, because one shared coefficient needs one design.
- **Maps to:** `person_covariates=`, `item_covariates=`, `pi_covariates=` on the node

### Q2.3a: Which columns enter node r?

- **Type:** multi, the ingested covariate names of the kinds chosen at Q2.3
- **Default:** all columns of that kind
- **Asked when:** a kind was chosen at Q2.3 (same propagation as Q2.3)
- **Maps to:** e.g. `person_covariates=["escs", "female"]`

------------------------------------------------------------------------

## Section 3: Priors and correlations (`priors`)

Every parameter has a default, so the section can be skipped. Resolution order:
node level → type level → package default.

**Package defaults:** θ ~ N(0, σ²) with σ² ~ InvGamma(1, 1) on dimensions whose
at least one node is slope-free (Rasch, PCM, GRM without slopes), and σ² = 1
where every node has free slopes (2PL, 3PL, GPCM, GRM with slopes;
identification); b ~ N(0, τ²) with τ² ~ InvGamma(1, 1) per b-group (also
the GRM thresholds); a ~ TruncNormal(1, 0.5) on (0, ∞); c ~ Beta(5, 17);
β, κ, γ ~ N(0, τ²) with τ² ~ InvGamma(1, 1); missing covariate values ~ N(0, 1);
θ correlations estimated, LKJ(1) over all latent dimensions; b and a correlations
fixed at 0.

**Only priors the sampler honours are offered.** `priors.set()` rejects anything
else, so a form answer can never run a different model than it says.

### Q3.0: Use the default priors for everything?

- **Type:** bool
- **Default:** yes
- **Asked when:** always
- **Maps to:** `build_default_priors(spec, node_models)`; if no, Q3.1–Q3.2

### Q3.1: Which priors do you want to change?

- **Type:** multi
- **Options** (each offered only where the parameter exists):
  - b: item locations, difficulties and thresholds/steps alike (key `"b"`;
    use the scope at Q3.2 to target one node)
  - mixed nodes only: b of the binary items (`"b.binary"`) and thresholds of
    the polytomous items (`"b.poly"`)
  - a: slopes
  - a variance (estimate the spread of slopes), offered at every node with
    per-item slopes (probit or logit, 3PL, shared slope groups, under a
    TruncNormal or a LogNormal slope prior). Not at a node with one common
    slope: there is one slope, so no spread to estimate, and the package
    rejects it
  - c: guessing (3PL)
  - θ variance
  - β, κ, γ: covariate coefficients
  - missing covariate values (X, Q, W)
- **Default:** none
- **Asked when:** Q3.0 = no
- **Maps to:** which `priors.set(...)` calls are generated

### Q3.2: Prior for each selected parameter

- **Description:** A distribution in the variance slot means "estimate this
  variance with that prior". When both a and its variance are changed they
  share one scope question (a's); with a LogNormal family the variance is the
  variance of log a. "All nodes" is offered for the a variance only when every
  node with slopes has per-item slopes.
- **Type:** scope (all nodes, or one node r) + family + hyperparameters
- **Options:**

  | Parameter | Allowed priors | Update |
  |---|---|---|
  | b, thresholds/steps, β, κ, γ | `NormalPrior(mean, variance)` without bounds; mean any value; variance a number or `InvGammaPrior(α, β)` | Gibbs; an estimated b variance is an exact InvGamma draw, or MH when its b-group is in a correlation block (Q3.3) |
  | θ variance | a number (fixed), `InvGammaPrior(α, β)` or `HalfNormalPrior(scale)` on the SD; θ's mean stays 0 | InvGamma: exact draw when the trait is uncorrelated, MH on log σ² with the full multivariate density when it is in a correlation block (the default with two or more traits, since #20). HalfNormal: MH |
  | a | `TruncNormalPrior(mean, variance, lower=0)` (Gibbs) · `LogNormalPrior(mean, variance)` without bounds (MH); at a polytomous GRM with slopes, a is moved by MH under either prior | — |
  | a variance | `InvGammaPrior` or `HalfNormalPrior` in the slope prior's variance slot, with `force=True` (not with one slope per node) | MH |
  | c | `BetaPrior(α, β)` | Gibbs (probit), MH (logit) |
  | missing X/Q/W | `NormalPrior(mean, variance)` with a fixed variance | Gibbs, or MH where a logit node uses it |

- **Default:** the package default for that parameter
- **Asked when:** that parameter was selected at Q3.1
- **Warning shown:** changing the θ variance on a dimension whose nodes all have
  free slopes removes the identification default (σ² = 1)
- **Maps to:** `priors.set(param, PriorSpec, node=None or r, force=...)`; keys
  `"b"`, `"b.binary"`, `"b.poly"`, `"a"`, `"c"`, `"theta"`, `"beta"`, `"kappa"`,
  `"gamma"`, `"X_missing"`, `"Q_missing"`, `"W_missing"`

### Q3.3: Are any parameters correlated across nodes or traits?

- **Description:** Three families can be correlated, each on its own: traits θ
  (across latent dimensions), difficulties b (across nodes), slopes a (across
  nodes with slopes). Correlated parameters stay separate; their covariance is
  estimated or fixed. Sharing (one common parameter) is Section 4.
- **Type:** bool
- **Default:** θ correlated (LKJ(1) over all latent dimensions, when D ≥ 2); b and a not correlated
- **Asked when:** ≥ 2 latent dimensions, or ≥ 2 binary nodes, or ≥ 2 nodes with slopes
- **Maps to:** if no, `FixedCorrelation(rho=0)` for b and a, and for θ only if the user
  chooses independent traits (`priors.set("theta.correlation", FixedCorrelation(rho=0))`)

### Q3.3a: Which families are correlated?

- **Type:** multi
- **Options:** θ (latent dimensions) · b (binary nodes) · a (nodes with per-item
  slopes, GRM with slopes included); b and a are offered only when at least two
  eligible nodes belong to different sharing groups, since a block takes one
  node per sharing group
- **Default:** θ when D ≥ 2 (the package default), otherwise required
- **Asked when:** Q3.3 = yes
- **Maps to:** which correlation keys receive a block and a prior

### Q3.3b: Correlation blocks for each selected family

- **Description:** A block is a set of two or more members correlated jointly;
  a block of size G gives a G×G matrix. θ blocks list latent-dimension numbers;
  b and a blocks list node numbers (a node stands for its sharing group).
  Blocks are disjoint; members not in a block stay independent.
- **Type:** list of blocks per family (each ≥ 2 one-based indices)
- **Options:**
  - θ: blocks of dimensions 1…D; empty = all D dimensions in one block
  - b: blocks of binary nodes; no two nodes from the same b-sharing group
  - a: blocks of nodes with per-item slopes; no two from the same a-sharing
    group; a polytomous GRM in a block is updated by MH
- **Default:** required
- **Asked when:** that family was selected at Q3.3a
- **Maps to:** `Constraints(theta_corr=[...], b_corr=[...], a_corr=[...])`

### Q3.3c: Prior on each correlation

- **Type:** single + hyperparameters, per family
- **Options:**

  | Prior | Block size | Update |
  |---|---|---|
  | `FixedCorrelation(rho=scalar or G×G matrix)` | any | fixed |
  | `LKJPrior(eta)` | any | MH (Fisher-z for G = 2, vine for G > 2) |
  | `InverseWishartPrior(scale, df)` | any | exact Gibbs (variances read from Σ; the only way to keep exact variance draws in a correlation block) |
  | `NormalPrior(mean, variance, lower=-1, upper=1)` | 2 only | MH (Fisher-z) |
  | `BetaPrior(alpha, beta, lower=-1, upper=1)` | 2 only | MH (Fisher-z) |

- **Default:** `LKJPrior(eta=1)` for every selected family. (Selecting b or a
  means its correlation is estimated; a declared `b_corr` or `a_corr` block
  without a prior stays at 0 with no chain column and no warning, so the form
  always writes the prior.)
- **Asked when:** that family was selected at Q3.3a
- **Note:** one prior per family (it applies to all its blocks); for θ the
  two-member priors require D = 2; the form offers a scalar fixed correlation
  (a G×G matrix is written in code)
- **Maps to:** `priors.set("theta.correlation" | "b.correlation" | "a.correlation", PriorSpec)`

------------------------------------------------------------------------

## Section 4: Sharing across nodes (`constraints`)

Sharing ties a parameter across nodes to one estimated array. Covariate pooling
follows automatically: β is pooled across nodes sharing a trait, κ across nodes
sharing b; γ pooling is opt-in (Q4.4). Correlation is Section 3.

### Q4.0: Do any nodes share item parameters?

- **Type:** bool
- **Default:** no
- **Asked when:** R ≥ 2
- **Maps to:** the `*_shared` fields of `Constraints`; `None` without sharing or correlation

### Q4.1: Share difficulties b?

- **Type:** list of groups of 1-based node numbers, e.g. [[1, 3], [2, 4]]
- **Rule:** members have the same number of outcomes and the same per-item
  outcome counts (both homogeneous, or identical mixed vectors)
- **Note:** sharing the thresholds of a polytomous GRM with slopes moves that
  node to the MH path
- **Default:** none
- **Asked when:** Q4.0 = yes
- **Maps to:** `Constraints(b_shared=[...])` (`share_nodes(1, 3)` is the same as `[1, 3]`)

### Q4.2: Share slopes a?

- **Type:** list of groups
- **Rule:** members have per-item slopes (2PL, 3PL, GPCM, GRM with slopes; not
  PCM or GRM without slopes, not one-slope-per-node nodes)
- **Note:** a polytomous GRM in a slope-sharing group is updated by MH
- **Default:** none
- **Asked when:** Q4.0 = yes and ≥ 2 such nodes exist
- **Maps to:** `Constraints(a_shared=[...])`

### Q4.3: Share guessing c?

- **Type:** list of groups
- **Rule:** members are probit 3PL nodes
- **Default:** none
- **Asked when:** Q4.0 = yes and ≥ 2 probit 3PL nodes exist
- **Maps to:** `Constraints(c_shared=[...])`

### Q4.4: Pool person×item covariate effects γ?

- **Type:** list of groups
- **Rule:** members declare the identical person×item columns (Q2.3a); this is
  asked again after Q2.3 if needed
- **Default:** none
- **Asked when:** Q4.0 = yes and ≥ 2 nodes declare person×item covariates
- **Maps to:** `Constraints(gamma_shared=[...])`

------------------------------------------------------------------------

## Section 5: Run settings (`irtree_fit`)

All defaulted. Evidence-mode warm-up is the default, so warm-up need not be set.

### Q5.1: Iterations per chain

- **Description:** In evidence mode every model needs room for a burn-in of at
  least 600 iterations (2·M·W) plus the guaranteed kept draws (1000 by default).
- **Type:** integer
- **Options:** ≥ 2·M·W + min_keep·thin_by (≈ 1600) in evidence mode; ≥ n_warmup + 1 in fixed mode
- **Default:** 2000
- **Asked when:** always
- **Maps to:** `n_iter`

### Q5.2: Warm-up mode

- **Type:** single
- **Options:** evidence (each MH step size freezes once its acceptance rate is
  stable; draws are kept once all have frozen) · fixed (adapt for exactly
  n_warmup iterations; for short diagnostic runs)
- **Default:** evidence
- **Asked when:** always
- **Maps to:** `warmup_mode`

### Q5.2a: n_warmup

- **Type:** integer ≥ 0
- **Options:**
  - evidence mode, model with MH blocks: optional cap on the warm-up (0 = automatic)
  - evidence mode, pure-Gibbs model: burn-in length, clamped to at least 600 (0 = 600)
  - fixed mode: number of adaptation/burn-in iterations (> 0)
- **Default:** 0
- **Asked when:** always (required > 0 when Q5.2 = fixed)
- **Maps to:** `n_warmup`

### Q5.2b: Minimum kept draws per chain

- **Type:** integer, or default
- **Default:** 1000 (raise for high-dimensional logit/GPCM blocks)
- **Asked when:** Q5.2 = evidence
- **Maps to:** `min_keep`

### Q5.3: Number of chains

- **Type:** integer ≥ 1 (≥ 2 for R-hat)
- **Default:** 4
- **Asked when:** always
- **Maps to:** `n_chains`

### Q5.4: Seed

- **Description:** Each chain gets its own child seed (`SeedSequence.spawn`).
- **Type:** integer, or none
- **Default:** 42
- **Asked when:** always
- **Maps to:** `seed`

### Q5.5: Thinning

- **Type:** integer ≥ 1
- **Default:** 1
- **Asked when:** always
- **Maps to:** `thin_by`

### Q5.6: Chain storage precision

- **Type:** single: float32 (half the memory) · float64
- **Default:** float32
- **Asked when:** always
- **Maps to:** `chain_dtype`

### Q5.7: Start item difficulties from the data?

- **Description:** Initializes b from each item's observed proportions instead
  of zero, which usually shortens burn-in.
- **Type:** bool
- **Default:** yes
- **Asked when:** always
- **Maps to:** `warm_start`

`categories_start` and the missing-value codes come from Section 1. `max_workers`
(parallel chains, default min(chains, CPUs)) and `progress` are optional
conveniences.

------------------------------------------------------------------------

## Section 6: Compile, check and confirm (new)

### Q6.1: Review the specification

- **Description:** The answers are compiled and checked before anything runs.
  The form shows the tree (`spec.summary()`), the priors (`priors.summary()`,
  with where each came from and the identification note), the constraints
  (`constraints.summary()`), the data summary (`summarize_prepared`), and the
  generated Python. The checks are the package's own: `IRTreeSpec` validation,
  `priors.set()` validation, `Constraints.validate(spec, node_models)`, and the
  covariate-selection checks of `resolve_covariate_indices`.
- **Type:** bool (confirm / go back)
- **Default:** required
- **Asked when:** always
- **Maps to:** the compiled program (its `model.fit(...)` runs when the user chooses)

### Q6.2: Outputs after the run (optional)

- **Type:** multi
- **Options:** console verdict (always) · diagnostics (`fit.diagnostics()`: a
  short summary plus the tables `overview`, `by_kind`, `params`, `flagged` with
  a plain-language reason, and `sampler`; `to_excel(path)` saves them) · HTML
  report (`fit.report(path, plot_params=...)`, first 50 parameters plotted, or
  a number, or all) · posterior table (`fit.summary()`, `fit.summary_df()`) ·
  posterior draws as a DataFrame (`fit.draws(params=, kind=, long=)`) ·
  logistic-equivalent estimates (`fit.to_logit()`) · WAIC / LOO (`fit.waic()`,
  `fit.loo()`)
- **Default:** console verdict and posterior table
- **Asked when:** always
- **Maps to:** the calls after `irtree_fit`

------------------------------------------------------------------------

## The compiled program

A complete form compiles to one program, one block per section, written with
the `IRTree` model object; each line is tagged with the questions it comes
from. The objects the wizard returns are built by running this program, so the
reviewed code and the objects cannot differ. Example (a custom two-node tree
with a centered person covariate and one changed prior), as produced by
`Form.code()`:

```python
import irtree
from irtree import IRTree, node, NormalPrior

# Section 0: the tree
tree = irtree.IRTreeSpec(  # Q0.3a-Q0.4a: custom tree
    mapping=[[0, None], [1, 0], [1, 1]],
    node_names=("engagement", "accuracy"),
    category_names=("no", "perhaps", "yes"),
)
model = IRTree(tree=tree)

# Section 1: the data
model.data(
    "responses.csv",
    categories_start=1,  # Q1.2
    person_id="id",
    person_covariates="persons.csv",  # Q1.3
    center={"X": True},  # Q1.7
)

# Section 2: node models
model.nodes([
    node("rasch", person_cov=["escs"]),  # Q2.1-Q2.3a: node 1 (engagement)
    node("2pl"),  # Q2.1-Q2.3a: node 2 (accuracy)
])

# Section 3: priors and correlations
model.prior("b", NormalPrior(mean=1.0, variance=1.0), node=1)  # Q3.2

# Section 5: run
fit = model.fit(iters=2000, chains=4, seed=42)  # Q5.1-Q5.7

# Section 6: outputs
fit.summary()  # Q6.2
```

Only answers that differ from the package defaults produce lines (except the
tree, the data and `categories_start`, which are always written). The same
model in the functional API is `load_data(...)`, `make_node(...)`,
`build_default_priors(...)` and `priors.set(...)`, `Constraints(...)`, and
`irtree_fit(...)`; `tests/test_model_builder.py` checks that both give
identical draws.

## Testing the "100%" guarantee

A complete form must either be refused at review, with a message that names the
question to change, or run. `tests/_questionnaire_paths.py` walks the
questionnaire with random valid answers (custom and built-in trees, both
starting codes, covariates in separate tables or one long table, centering,
mixed nodes, sharing, changed priors, correlation blocks), generates data that
fits the tree, confirms the review, and fits the compiled program with a short
run. `tests/test_questionnaire.py` runs 12 paths on every commit;
`tests/test_questionnaire_paths.py` (slow) runs 588 more. All of them fit.

Three combinations that the package's own checks accepted but its sampler
rejected were found this way: an estimated slope variance at a probit 3PL node
with its own slopes, in a slope-sharing group of probit nodes that includes a
probit 2PL (or a binary GRM with slopes, which is the same model), and with a
LogNormal slope prior at a probit node. The form first stopped offering them;
the package fixed all three (#19), and the form offers them again. The same
tests check that every literal example (see Implementation) is accepted.
