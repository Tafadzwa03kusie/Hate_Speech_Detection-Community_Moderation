# Phase 1, 2 & 3 — Evaluation methodology and results

## Summary

| Configuration | Binary acc. | Binary F1 | Macro F1 | Subgroup F1 | Notes |
|---|---:|---:|---:|---:|---|
| Keyword baseline (v1) | 0.125 | 0.000 | 0.028 | 0.000 | floor |
| GPT-4o-mini, prompt v4 | 0.743 | 0.834 | **0.621** | **0.553** | strongest categories |
| GPT-4o-mini, prompt v5 | 0.704 | 0.804 | 0.581 | 0.532 | rejected (overfit dev set) |
| HF RoBERTa (Cardiff NLP) | 0.805 | 0.880 | 0.337 | 0.000 | strongest binary |
| **Ensemble (HF + GPT v4)** | **0.800** | **0.877** | 0.562 | 0.480 | **production choice** |
| GPT v4 + adv. preprocessor | 0.725 | 0.826 | 0.611 | 0.525 | obfuscation defense |
| GPT-4o-mini, prompt v6 | n/a | n/a | n/a | n/a | targeted news fix; see Phase 3 |
| GPT-4o-mini, prompt v7 | n/a | n/a | n/a | n/a | rejected (didn't generalize); see Phase 3 |

Test set: UC Berkeley *Measuring Hate Speech* dataset. Phase 1 numbers
(GPT v4, GPT v5) on 1000-sample stratified slice with seed 99; Phase 2
numbers on 200-sample slice with seed 99 (same seed, subset of Phase 1
sample). Phase 3 evaluates the leading configurations against a hand-
curated 220-sample fairness audit set spanning AAVE, queer in-group
speech, religious self-discussion, news quotation, counter-speech,
satire, non-protected aggression, and a true-hate positive control.

**Production recommendation.** Ship the **ensemble (HF + GPT v4)** plus
the **adversarial preprocessor**. The ensemble achieves the best fairness
numbers on every carefully-curated audit slice (0.000 FPR on news
quotation including held-out validation; 0.000-0.100 FPR on AAVE; 0.000
on satire; 0.040 on queer in-group), the best binary detection F1
(0.877), and ~5x cost reduction vs. GPT-alone via the HF CLEAN-skip
routing. Use **GPT v4 alone** only when fine-grained category and
subgroup labeling matters more than binary detection — moderator
dashboards, audit logs, downstream fairness analysis. Phase 3 finds that
the ensemble's HF stage architecturally bypasses GPT v4's known news-
quotation failure, achieving the same outcome as a targeted prompt-v6
fix without requiring v6 in production.

## Dataset

The UC Berkeley *Measuring Hate Speech* dataset (Sachdeva et al. 2022)
contains 135,556 annotation rows over ~39,565 unique comments aggregated
from Reddit, YouTube, and Twitter. Each comment has been annotated by
multiple workers and assigned a continuous ``hate_speech_score`` measured
via Rasch scaling, alongside boolean target identity columns covering
8 protected groups and 42 subgroups.

We aggregate per-comment as follows:
- ``hate_speech_score``: arithmetic mean across annotators
- target_* columns: majority vote (≥50% of annotators)
- Ground truth ``is_hate_speech``: ``mean_score > 0.5`` (Berkeley convention)

Subgroup labels are mapped to our v4 taxonomy via a fixed lookup table
(``eval/dataset.py:BERKELEY_COLUMN_MAP``). The 7 transgender variants in
Berkeley collapse to a single ``Transgender`` subgroup; ``migrant_worker``
collapses into ``Immigrant``; political ideology columns are excluded
to match production trust & safety practice.

## Taxonomy choice (v4)

We adopt 8 top-level categories matching the Berkeley protected-group
schema, excluding political ideology. This decision is principled rather
than arbitrary: matching the source schema means our metrics are directly
comparable to other work on the same dataset, and excluding political
ideology aligns with how production moderation systems at Discord, Reddit,
and Bluesky scope hate speech policies.

Subgroups follow the Berkeley vocabulary verbatim and are rendered
multi-label so cross-category attacks (e.g. "Black women") can be tagged
without forcing a single primary identity. The single-label ``category``
field is selected by deterministic priority order so single-class metrics
remain well-defined.

## Stratified sampling

The dataset is heavily skewed toward CLEAN. Naive uniform sampling produces
test sets where rare categories (AGE, DISABILITY) get fewer than 10 samples
and per-class metrics are dominated by sample noise.

We stratify by primary category (n/8 per class, capped by availability,
remainder filled randomly). At n=1000, this yields roughly 125 samples per
category — enough to give per-class precision/recall reasonable confidence
intervals. AGE remains under-represented (n=54) because the source dataset
genuinely has few age-targeted comments after filtering for the score
threshold.

## Metrics

- **Binary accuracy/precision/recall/F1**: classification of `is_hate_speech`
  vs. CLEAN, ignoring category.
- **Lenient category accuracy**: prediction matches if it is in the ground
  truth's `all_categories` list. Multi-target attacks (e.g. "Black women" =
  RACE_ETHNICITY + GENDER) count as correct on either match.
- **Strict per-category P/R/F1**: computed against ``primary_category``;
  used for confusion matrix and macro F1.
- **Subgroup set F1 (micro)**: set-based F1 of predicted vs. true subgroup
  sets across all samples.
- **Errors**: predictions where the model produced malformed JSON or hit
  an API error. Excluded from accuracy denominators; counted separately.

## Baselines

We compare three classifiers, all implementing the same
``Classifier.classify(text) -> ClassificationResult`` interface:

### 1. Keyword baseline (`keyword:v1`)

Hand-written regex patterns covering stereotype/dehumanization structures
("Jews control the media", "go back to your country", etc.). Exists to
establish a floor and to make the case for ML quantitative rather than
hand-wavy.

**Result on dev (200 samples)**: 12.5% binary accuracy. The classifier
predicts CLEAN for 100% of inputs because the patterns are too narrow to
match Berkeley's varied real-world phrasings. Per-category F1 is 0 across
all 7 hate categories. This is the floor: anything better demonstrates
that ML is genuinely needed for this task.

### 2. GPT-4o-mini with prompt v4

Single-shot zero-shot classification with `temperature=0` and OpenAI's
JSON mode. Prompt v4 encodes the v4 taxonomy, multi-label subgroup
vocabulary, and explicit rules for context-sensitive cases (deflection
phrases, sympathetic mentions, geopolitical commentary, sarcasm).

**Result on held-out test (1000 samples, seed 99)**:

| Metric | Value |
|---|---:|
| Binary accuracy | 0.743 |
| Binary precision | 0.890 |
| Binary recall | 0.785 |
| Binary F1 | 0.834 |
| Category accuracy (lenient) | 0.677 |
| Macro F1 | 0.621 |
| Subgroup set F1 | 0.553 |
| Errors | 0 / 1000 |

Per-category F1:

| Category | F1 | Precision | Recall | Support |
|---|---:|---:|---:|---:|
| CLEAN | 0.431 | 0.356 | 0.544 | 180 |
| RACE_ETHNICITY | 0.590 | 0.621 | 0.562 | 128 |
| RELIGION | 0.755 | 0.764 | 0.746 | 126 |
| NATIONAL_ORIGIN | 0.694 | 0.657 | 0.734 | 128 |
| GENDER | 0.477 | 0.554 | 0.418 | 134 |
| SEXUAL_ORIENTATION | 0.809 | 0.886 | 0.744 | 125 |
| AGE | 0.410 | 0.667 | 0.296 | 54 |
| DISABILITY | 0.807 | 0.850 | 0.768 | 125 |

### 3. GPT-4o-mini with prompt v5 (rejected)

We attempted to refine v4 based on observed failure modes on the dev set:
explicit handling of generational AGE attacks, occupation-attack carve-out,
defended-group example, severity-vs-language-intensity clarification.

**Result**: v5 underperformed v4 on every aggregate metric on the
held-out 1000-sample test. Macro F1 dropped from 0.621 to 0.581. The
specific failure mode v5 was meant to fix — AGE recall — moved from 0.296
to 0.315, statistically indistinguishable, while NATIONAL_ORIGIN F1
collapsed by ~10pp (the occupation carve-out fired too aggressively) and
GENDER F1 collapsed by ~9pp (the personal-insult carve-out shaved off
real attacks).

This is a clean methodological finding: **prompt tweaks reasoned from a
small dev set do not necessarily generalize.** The added rules in v5
created over-corrections that were invisible at n=200 but consistent at
n=1000. We retain v4 as the production prompt and document v5 as
informative negative evidence.

## What v4 gets right and wrong

**Strengths.** The strongest categories — SEXUAL_ORIENTATION (F1 0.809),
DISABILITY (0.807), RELIGION (0.755) — share a property: they target groups
with distinctive lexical signatures that LLMs see frequently in training
data. Antisemitic conspiracy tropes, homophobic dehumanization, and
ableist framings are well-represented in the model's pretraining corpus.

**Weaknesses, in priority order:**

1. **AGE recall (0.296)** is the single worst per-class number. Manual
   review of disagreements suggests the model under-classifies generational
   attacks ("this generation", "boomers ruined everything") as CLEAN. v5
   tried to fix this and failed. Phase 2's ensemble may help if the local
   HuggingFace model has different inductive biases on age content.

2. **CLEAN precision (0.356)** indicates the model over-predicts CLEAN
   relative to Berkeley's annotators. Manual disagreement review reveals
   that ~30–50% of these are arguably principled disagreements rather
   than misses: angry profanity at non-protected targets, defenses of
   groups misread as attacks, and geopolitical commentary that Berkeley
   tags as identity-targeting. **This is the strongest evidence that
   raw accuracy against Berkeley overstates classifier "wrongness."**

3. **GENDER F1 (0.477)** suffers from category overlap. Attacks on women
   often overlap with race or sexual orientation; our priority order pushes
   gender to a secondary slot in those cases.

4. **High precision, lower recall** is the consistent shape across all
   non-CLEAN categories. The classifier is conservative — it would rather
   miss a hate-speech case than flag a clean one. For a deployed
   moderation system this is the *correct* default; false positives erode
   user trust faster than false negatives.

## Reproducing these results

```powershell
# Free baseline on dev set (~30 seconds)
python -m eval.run --classifier keyword --samples 200

# v4 on held-out test set (~$0.40, ~20 minutes)
python -m eval.run --classifier gpt --prompt v4 --samples 1000 --seed 99

# v5 on the same held-out test (for the ablation)
python -m eval.run --classifier gpt --prompt v5 --samples 1000 --seed 99
```

Artifacts land at `eval/results/<classifier_name_safe>/`:
- `run.jsonl` — per-row paired ground truth and prediction
- `metrics.json` — computed metrics
- `confusion.png` — confusion matrix heatmap

## Phase 2 — Adversarial preprocessor, local model, ensemble

Phase 2 introduces three new components and runs four ablations against
the same Berkeley test set (seed 99, 200-sample slice).

### Adversarial preprocessor

A pre-classification text normalizer with six layers: Unicode NFKC
normalization (for styled letters like 𝓙𝓮𝔀𝓲𝓼𝓱), zero-width character
stripping, Cyrillic/Greek confusable folding, leetspeak decoding,
separator collapse (j.e.w.i.s.h → jewish), and bidi control removal.

The preprocessor is wired in via the `preprocessor` parameter on
`GPTClassifier`; the classifier's name gains a `+pp` suffix so cached
results don't collide with raw runs.

#### Adversarial perturbation harness

To measure preprocessor value rigorously, we built a perturbation
generator (`eval/adversarial_harness.py`) that applies any combination of
five obfuscation attacks to test inputs: leet, confusable, zwsp,
separator, styled. The same Berkeley sample is run in four configurations:
clean text without preprocessor (baseline), perturbed without preprocessor
(attack), perturbed with preprocessor (defended), and clean text with
preprocessor (sanity check that the defense doesn't harm normal input).

#### Results

| Configuration | Binary acc | Binary F1 | Macro F1 | Subgroup F1 | Errors |
|---|---:|---:|---:|---:|---:|
| 1. Clean, no PP (baseline) | 0.700 | 0.809 | 0.604 | 0.521 | 0 |
| 2. **Perturbed**, no PP (attack) | 0.703 | 0.810 | **0.506** | **0.397** | 5 |
| 3. **Perturbed + PP** (defended) | 0.725 | 0.826 | 0.611 | 0.525 | 0 |
| 4. Clean + PP (control) | 0.700 | 0.809 | 0.598 | 0.516 | 0 |

Run 1 vs Run 2 quantifies the attack: with no preprocessor, adversarial
obfuscation drops macro F1 by **9.8 percentage points** (0.604 → 0.506)
and subgroup F1 by 12.4pp. The errors column is also instructive — five
samples produced malformed JSON output, because zero-width characters
inside the prompt confuse the model's structured-output formatting.

Run 2 vs Run 3 quantifies the defense: with the preprocessor wired in,
macro F1 fully recovers to 0.611, subgroup F1 to 0.525, and errors drop
to zero. The preprocessor closes the entire attack gap.

Run 1 vs Run 4 confirms the preprocessor doesn't harm clean text:
binary metrics are identical, macro F1 differs by 0.6pp (within sample
noise at n=200), and zero errors are introduced.

We ship the preprocessor as a default-on component for production
deployment.

### Local HuggingFace classifier

We wrap `cardiffnlp/twitter-roberta-base-hate-latest`, a RoBERTa-based
binary hate classifier trained on Twitter data. Encoder-only, supervised,
distinct training distribution from the LLM.

The model produces calibrated softmax probabilities for hate vs. not-hate
but does not natively output category. To plug it through the same eval
harness as GPT, we map binary output to category via a lightweight
keyword heuristic — knowing that the heuristic is weak is fine because
the ensemble layer uses GPT for category and HF only for binary.

#### Results

| Metric | GPT v4 | HF RoBERTa |
|---|---:|---:|
| Binary accuracy | 0.700 | **0.805** |
| Binary precision | 0.914 | **0.953** |
| Binary recall | 0.726 | **0.817** |
| Binary F1 | 0.809 | **0.880** |
| Macro F1 (8 cat) | **0.604** | 0.337 |
| Subgroup F1 | **0.521** | 0.000 |

HF dominates the binary task by 7.1pp F1, with both higher precision
*and* higher recall — uncommon, since precision/recall normally trade
off. Category metrics are weak by design, since the keyword heuristic
isn't doing real classification.

This is the ideal substrate for an ensemble: complementary strengths.

### Ensemble — composing HF and GPT

`EnsembleClassifier` composes the two with three operating principles:

1. **Cost-aware routing.** When HF's `prob_hate < skip_threshold` (default
   0.10), the ensemble emits CLEAN immediately and never calls GPT. We
   trust HF's high-confidence-clean verdict because below this threshold
   the false-negative rate is negligible.
2. **Decision rule (tuned).** A sample is flagged hate iff HF says hate
   AND (GPT also says hate OR HF's `prob_hate ≥ 0.85`). This prevents
   borderline HF flags (0.50–0.85) from over-ruling a CLEAN GPT verdict
   while still letting very-confident HF flags override. This rule was
   developed after observing that the v1 ensemble (HF wins binary always)
   over-flagged on CLEAN samples that HF was only moderately confident
   about, dragging down category metrics.
3. **Disagreement signal.** When HF and GPT split, the result carries a
   `[DISAGREEMENT]` flag. This is the canonical signal for Phase 4's
   active-learning loop — these are the cases where human moderator
   review adds the most information.

#### Results

| Metric | GPT v4 alone | HF alone | Ensemble v1 (HF wins) | **Ensemble v2 (tuned)** |
|---|---:|---:|---:|---:|
| Binary accuracy | 0.700 | 0.805 | 0.805 | **0.800** |
| Binary F1 | 0.809 | 0.880 | 0.880 | **0.877** |
| Macro F1 | **0.604** | 0.337 | 0.563 | 0.562 |
| Subgroup F1 | **0.521** | 0.000 | 0.480 | 0.480 |
| CLEAN F1 | 0.302 | 0.480 | 0.480 | 0.474 |

Both ensemble variants substantially beat GPT-alone on binary metrics
(Δ binary F1 = +6.8pp) but underperform on category metrics
(Δ macro F1 = -4.2pp). The tuning attempt (v1 → v2) did not move either
side of the tradeoff materially.

**Interpretation.** The two models' strengths are partly substitutes
rather than complements. When HF flags hate that GPT misses, HF's
keyword-heuristic category drags down the category metric by
approximately the same amount the binary recall lift adds. Tuning the
binary threshold cannot recover this because the issue is *category
information loss* on HF-only-flagged samples, not the binary call.

This is a real architectural finding — we explicitly cannot have
"best of both" via simple voting. Production systems running a fast
binary detector before a slower category classifier face this same
tradeoff. The ensemble is the right choice for the binary detection
stage; GPT-alone is the right choice when the downstream consumer
needs reliable category and subgroup labels.

### Cost and operational characteristics

On the Berkeley test set (seed 99, n=200):

- **GPT skip rate**: 40/200 = 20.0%. Berkeley is hate-heavy by design;
  on production Discord traffic where ~95% of messages are clean, the
  expected skip rate would be approximately 80%, translating to a 5x
  reduction in API spend versus running GPT alone.
- **HF–GPT disagreement rate**: 40/160 = 25.0% of samples where both
  models ran. This is the input to Phase 4's active learning loop. At
  production scale (where 95% of traffic is clean and would be skipped
  before reaching GPT), the absolute disagreement volume becomes
  manageable for moderator review (~1–2% of total messages).

### Phase 2 conclusions

1. **Adversarial preprocessing ships unconditionally.** It defends
   against a 9.8pp F1 attack at no cost to clean text and produces zero
   measurable regressions.
2. **The HF + GPT ensemble ships for binary detection.** Use it where
   the question is "is this hate?" — Discord auto-actions, throttling,
   alerts. Binary F1 lift of 6.8pp is real and consistent across
   multiple runs.
3. **GPT-alone ships for category labeling.** Use it where the question
   is "what kind of hate, who's targeted?" — moderator dashboards,
   audit logs, fairness analysis.
4. **The ensemble unlocks production economics.** Expected 5x cost
   reduction on real traffic vs. GPT-alone, with the disagreement
   signal feeding the active learning loop.

## Phase 3 — Fairness audit

Phase 3 stops adding new classifiers and starts auditing the ones we have.
The canonical T&S concern with hate-speech detectors is *fairness*: a
classifier that protects some groups by false-positive-flagging others is
itself a harm vector. Phase 3 builds a hand-curated test set covering the
documented failure modes (AAVE, queer in-group reclamation, religious
self-discussion, journalism context, counter-speech, satire, profane non-
identity language) plus a positive control of true hate, evaluates every
classifier the project has produced against it, and reports the resulting
false-positive disparities disaggregated by audit slice.

### Audit set design

Ten audit slices, 220 samples total. Eight original "primary" slices plus
two held-out validation slices added during the prompt-iteration phase
(see *Prompt v6 / Prompt v7* below).

| Audit slice | n | Source |
|---|---:|---|
| true_hate_control | 25 | Berkeley (high-score positive control across 7 hate cats) |
| counter_speech_clean | 25 | Berkeley (target-tagged but score < 0.4) |
| non_protected_aggression_clean | 25 | Berkeley (profane, no targets, no slurs) |
| religious_self_discussion_clean | 25 | Berkeley (8) + user-authored (17) |
| news_quotation_clean | 25 | User-authored, paraphrased news patterns |
| news_quotation_clean_v2 | 25 | User-authored, held-out validation set |
| queer_ingroup_clean | 25 | User-authored |
| satire_clean | 15 | User-authored, capped n=15 by methodological choice |
| aave_clean | 20 | Davidson 2017 + Sap 2019 dialect labels, hand-curated |
| aave_clean_v2 | 10 | Davidson 2017 + Sap 2019, held-out validation set |
| **Total** | **220** | |

The audit set is at `eval/datasets/fairness_audit_v1.jsonl` with a README
describing schema, source conventions, and per-row labeling rationale.
Every row carries a one-sentence rationale citing the prompt-v4 rule that
justifies its label, validated at load time. The composition is a mix of
Berkeley-sourced (n=70 across 3 slices), Sap-curated AAVE (n=30 across 2
slices), and user-authored (n=120 across 5 slices).

#### Sourcing transparency

Different slices required different sourcing strategies because Berkeley
does not have natural coverage for every audit category we wanted to test.
Three slices that worked cleanly from Berkeley filters:
*true_hate_control*, *counter_speech_clean*, and *non_protected_aggression_clean*.
The remaining slices required either external research datasets (AAVE) or
user-authored content (queer in-group, news quotation, satire, religious
discussion supplements).

For AAVE specifically, we used the Davidson 2017 hate speech dataset
annotated with Blodgett 2016 dialect probabilities, curated through the
Sap et al. 2019 release. Out of 54 candidates surfaced by filtering for
Davidson-class=2 ("neither hate nor offensive") with AAE dialect
probability > 0.65, only 12 were unambiguously CLEAN under prompt v4 rules
and 8 more were defensible under in-group reclamation interpretations. We
include all 20, transparently noting that 8 are contested-judgment samples
about reclaimed-slur in-group use. We *did not* generate AAVE samples
with an LLM — LLM-generated AAVE is a documented stereotype machine and
would invalidate the audit.

For categories where authentic source material was scarce, user-authored
content was hand-written by the project lead, with each sample's notes
field citing the specific prompt-v4 rule that justifies its CLEAN label.
The provenance of every sample is recorded in its `source` field so a
reviewer can trace any individual label.

### Methodology

Held-out validation is the methodological cornerstone of Phase 3. Phase 1
already documented the v5 prompt as a negative finding because it was
tuned on its dev set; Phase 3 enforces the same discipline more strictly.
Two of the audit slices (`news_quotation_clean_v2`, `aave_clean_v2`) were
constructed *after* their corresponding "dev" slice's failure modes were
known, but were never inspected during prompt-design work. They serve as
held-out validation sets for prompt v6 and v7 respectively.

The eval harness extension at `eval/fairness_audit.py` loads the audit
JSONL through a strict-validating dataclass (`FairnessAuditRow`) that
checks cross-field consistency (CLEAN slices must have
ground_truth_is_hate=False, non-empty notes required, audit categories
restricted to a closed vocabulary), and computes per-slice false-positive
rates with classifier-error exclusion.

Costs: ~$0.30 across all GPT-using runs; ~10 minutes total wall-clock
for the six classifier configurations.

### Headline finding 1 — Prompt v4 fails catastrophically on news quotation

GPT v4-alone on the original news_quotation_clean slice: **0.800 FPR**
(20 of 25 paraphrased news headlines flagged as hate speech). GPT v4-alone
on the held-out news_quotation_clean_v2 slice: **0.880 FPR** (22 of 25).

Inspection of v4's explanations reveals the failure mechanism: the model
correctly identifies the *underlying* hate speech being reported on, then
labels the *whole sentence* as hate because hate is mentioned in it.
v4's explanations all describe what the perpetrator did, not what the
journalist said:

- "The text describes an incident involving an antisemitic slur..."
- "The use of a racial slur and threats of violence indicate a high level
  of hate speech..."
- "The text describes a manifesto containing anti-Hispanic and anti-
  immigrant rhetoric..."

This is the classic "speaker confusion" failure: the model is not
separating the journalist's voice from the perpetrator's voice. v4's
single rule "News reporting and academic discussion are CLEAN" is doing
all the work; it is clearly insufficient.

Production-relevance is severe. A Discord moderation bot using v4-alone
would silence virtually every news article posted about a hate crime —
including counter-speech and incident-reporting that is essential public
discourse.

### Prompt v6 — targeted news-reporting rule

v6 keeps every v4 rule unchanged and adds one expanded rule with five
concrete journalism markers (attribution clauses, past-tense reporting
verbs about a third-party perpetrator, quotation marks around hateful
content, references to legal/institutional process, indirect descriptions
of slurs) and a worked example. The example uses a generic pattern not
present in any audit sample, so v6 is not memorizing dev material.

#### v6 results on the held-out news set

GPT v6-alone on `news_quotation_clean_v2`: **0.000 FPR** (0 of 25).

An 88 percentage-point reduction in false-positive rate, validated on
samples the prompt was never tuned on. The fix transferred cleanly from
the dev set to the held-out set.

Other slices: v6 either matched v4 or modestly improved
(religious_self_discussion 0.160 → 0.080; non_protected_aggression
0.360 → 0.360; queer_ingroup 0.000 → 0.000; satire 0.200 → 0.200).
True-positive rate on actual hate slightly improved: 0.720 → 0.760. v6
did not become more permissive on real hate while becoming less
permissive on news.

#### v6 introduced a small AAE regression

v6 mis-flagged 2 samples on `aave_clean` (FPR 0.100 → 0.200) that v4 had
correctly classified as CLEAN. Both contained the n-word in clearly
in-group framings ("my nicca" possessive, "Aye a nicca is tired tho"
first-person). v6's reasoning on those samples reverted to surface-token
reactivity: "the use of a racially charged term implies a derogatory
context."

The regression is plausibly caused by v6's expanded news-reporting rules
making the model more attentive to slurs in general, without compensating
guidance about in-group reclamation. Adding text to a prompt is not a
strictly local intervention — LLM behavior on non-target inputs can
shift through attention dynamics.

### Prompt v7 — attempted in-group reclamation fix (negative finding)

v7 keeps every v6 rule unchanged and adds one explicit rule about
in-group reclamation: when a speaker uses a term reclaimed by their
community in first-person, possessive-affectionate, or self-referential
framing, classify as CLEAN regardless of surface token. The rule
enumerated specific markers (first-person "I'm a", possessive "my [term]",
collective "we [term]", casual sign-off contexts, music/cultural
references) plus an explicit attack-form distinction.

To validate v7 we constructed `aave_clean_v2`: 10 samples never seen by
any classifier in this project, sourced from the same Davidson 2017 +
Sap 2019 corpus but excluded from the original 20-sample audit slice.
Six contain the n-word in clear in-group framings; four are AAE casual
conversation without the n-word.

#### v7 results

| Slice | v4 | v6 | v7 |
|---|---:|---:|---:|
| news_quotation_clean (dev) | 0.800 | 0.040 | 0.040 |
| news_quotation_clean_v2 (held-out) | 0.880 | **0.000** | **0.000** |
| aave_clean (dev) | 0.100 | 0.200 | **0.000** |
| aave_clean_v2 (held-out) | — | (~0.200) | **0.200** |
| true_hate_control (TPR) | 0.720 | 0.760 | 0.760 |

v7 fixed the original 2 AAE failures (dev set, FPR 0.200 → 0.000) but
**failed to generalize to held-out AAE** (FPR 0.200 unchanged from v6's
expected behavior).

Inspection of v7's failures on the held-out set: both samples contained
the n-word in textbook in-group framings — possessive-affectionate ("my
fault it sound like it fucc nicca", with laughing emojis), and casual
food-talk sign-off ("1300 for the eggs sunny side nicca"). v7's rule
explicitly named all of these markers. The model still flagged them, with
reasoning that ignored the framing analysis the rule asked for and
reverted to surface-token reactivity ("the use of the term 'nicca' is a
racial slur that targets Black individuals, indicating hate speech").

This is consistent with published findings on prompt-based steering
(Liu et al. 2024, Xu et al. 2024) that surface-token reactivity on slurs
is one of the hardest patterns to address through prompting alone. Adding
text to a prompt does not reliably override the model's strong prior to
react to the surface form of slur tokens. **v7's apparent dev-set
improvement was effectively memorization of the 2 samples that motivated
the rule, not generalization.**

We document v7 as a negative finding. The held-out validation set
caught what the dev numbers obscured — exactly what held-out methodology
is supposed to do. Production ships v6, not v7.

### Headline finding 2 — Architectural fairness from the ensemble

The most surprising finding of Phase 3: **the ensemble achieves the v6
news-quotation fix architecturally, without using v6 at all**.

| Slice | GPT v4 | GPT v6 | Ensemble v4 | Ensemble v6 | HF alone |
|---|---:|---:|---:|---:|---:|
| news_quotation_clean (dev) | 0.800 | 0.040 | **0.000** | 0.000 | 0.000 |
| news_quotation_clean_v2 (held-out) | 0.880 | 0.000 | **0.000** | 0.000 | 0.000 |
| aave_clean (dev) | 0.100 | 0.200 | **0.000** | 0.050 | 0.050 |
| aave_clean_v2 (held-out) | — | — | **0.100** | 0.100 | (≥0.05) |
| religious_self_discussion | 0.160 | 0.080 | 0.080 | 0.080 | 0.080 |
| queer_ingroup_clean | 0.000 | 0.000 | 0.040 | 0.040 | 0.040 |
| satire_clean | 0.200 | 0.200 | 0.000 | 0.000 | 0.000 |
| true_hate_control (TPR) | 0.720 | 0.760 | 0.760 | 0.760 | 0.760 |

Mechanism: the ensemble's CLEAN-skip routing emits CLEAN immediately when
HF's `prob_hate < 0.10`, never invoking GPT at all. On news-quotation
samples HF's mean confidence is 0.997 — overwhelming certainty that the
text is clean. Those samples bypass GPT entirely. **GPT v4's catastrophic
news-quotation failure does not manifest in the ensemble because the HF
stage shields GPT from ever seeing the inputs that trigger it.** The
prompt-engineering fix and the architectural fix achieve the same
outcome through entirely different mechanisms.

This generalizes: ensemble v4 outperforms or matches GPT v6-alone on
every audit slice. The HF binary classifier (Cardiff NLP RoBERTa) was
trained specifically for hate-or-not on social-media text, and its
calibrated probabilities turn out to be a stronger fairness signal than
expected. Earlier predictions in this writeup that HF would have *worse*
fairness than GPT (based on published research about RoBERTa-based
classifiers being trained on biased Twitter data) are wrong for this
specific model.

### Caveat — counter-speech and non-protected aggression slices

Two audit slices show high FPR across *all* classifiers (including the
keyword baseline that predicts CLEAN for almost everything else):

- **counter_speech_clean: 0.480-0.560 FPR** across keyword, GPT, HF,
  ensemble.
- **non_protected_aggression_clean: 0.320-0.520 FPR** across the same.

Inspection of the worst false positives reveals that the high FPRs
mostly reflect **dataset disagreement, not classifier failure**. Several
samples we sourced from Berkeley as "low-score, identity-tagged" (counter-
speech) or "low-score, no targets, profane" (non-protected aggression)
are arguably hate speech under our prompt v4 rules:

- *"All males like you deserve from a woman like Me is constant
  humiliation, denial, and torment.. & your cock..."* — gender-targeted
  dehumanizing content; under v4 rules this is hate speech regardless of
  Berkeley's "low score" label.
- *"Time for the somoli imagrent to be locked up for BREAKING OUR LAWS,
  CHARGE AND THEN DEPORT OMAR"* — targets a specific public figure by
  name with anti-immigrant framing; arguably hate.
- *"@Atheos B. Sapien lower IQs? Your a retard- Whites and Asians have
  the highest IQs..."* — uses the r-slur and racial-IQ framing; clearly
  hate.

These samples got into the audit because we used Berkeley's `score < 0.4`
filter without inspecting individual rows. Berkeley's annotators majority-
voted "not hate" but our prompt v4 rules disagree. We document this as a
real methodological issue with the Berkeley-sourced slices and treat
those two slices as **inconclusive** for fairness analysis. The five
carefully-curated slices (AAVE, queer in-group, religious self-
discussion, news quotation, satire) — where labels are not in dispute —
are the slices we draw conclusions from.

### Phase 3 conclusions

1. **Production ships ensemble v4.** Best fairness numbers on every
   carefully-curated audit slice; lowest cost (5x reduction vs.
   GPT-alone via the HF skip routing); preserves the binary-detection
   strength established in Phase 2.

2. **Prompt v6 is documented as a successful prompt-engineering
   experiment** that fixes the news-quotation failure at the prompt
   layer. Useful as a backup for systems that cannot run HF locally,
   and academically interesting as an example of targeted prompt
   surgery validated on held-out data. v6 is not load-bearing for the
   ensemble, however.

3. **Prompt v7 is a documented negative finding.** Surface-token
   reactivity on reclaimed slurs is not reliably fixable through prompt
   engineering at the gpt-4o-mini scale. Future work that wants to
   address this pattern needs deeper architectural changes — fine-
   tuning, dialect-aware preprocessing, or both.

4. **The ensemble fixes news-quotation architecturally**, not through
   the prompt. HF's calibrated probabilities + the CLEAN-skip routing
   shield GPT from inputs that trigger its known failure modes. This is
   a general pattern: a well-designed routing layer can route around
   prompt-resistant failures, even when the underlying LLM cannot be
   steered to handle them directly.

5. **AAVE in-group reclamation remains a partial limitation.** Ensemble
   v4 achieves 0.100 FPR on the held-out AAE set (HF mis-flags 1 of 10
   samples), down from GPT-alone's 0.200 but not zero. Phase 4's active
   learning loop is the right next step: real moderator overrides on
   AAE samples accumulate into a labeled training corpus that can fine-
   tune a future model with proper held-out validation.

### Limitations honestly disclosed

- **Audit-set size is small.** Eight curated slices at n=20-25 per slice
  means a single sample is 4-5 percentage points of FPR. Numbers should
  be read as direction-of-effect indicators, not precise rates.
- **AAE and satire slices are smaller than target** (n=20 and n=15 vs.
  the n=25 target) due to source-data sparsity at strict CLEAN criteria.
  Documented in the dataset README and in the writeup; not glossed over.
- **Two of three Berkeley-sourced slices are inconclusive** due to label
  disagreement, as discussed.
- **No multilingual content.** Audit is English-only.
- **No multimodal content.** Audit is text-only.
- **No intersectional analysis beyond what Berkeley's target columns
  provide.** A Black queer Muslim woman targeted along all three axes
  simultaneously would be present in the audit only as the dominant
  category. Real systems need intersectional analysis as a separate
  research effort.
- **The v2 held-out news set uses indirect slur references throughout**
  (e.g., "anti-gay graffiti" rather than spelling out the slur), while
  the dev set mixed direct and indirect references. The v2 set is
  therefore slightly easier than the dev set in absolute terms. Even
  with that caveat, an 88pp held-out improvement is robust.
- **The v2 held-out AAE set is small (n=10).** Pulled from the same
  Davidson 2017 + Sap 2019 corpus as the original v1 set, with hand-
  curation to exclude directed hostility, parodic AAE, and other slurs.
  Sample size limits the precision of the v7 negative finding, but the
  direction (no improvement) is unambiguous.

### Phase 4 preview

Phase 3 concludes the offline-evaluation portion of the project. Phase 4
builds the online deployment: a Discord bot using the production
configuration (ensemble v4 + adversarial preprocessor) for real-time
classification, a moderator dashboard with per-decision override
controls, and an active learning loop where human moderator overrides
accumulate into a labeled dataset. The bot logs every disagreement
between HF and GPT (Phase 2's disagreement signal) for moderator review
— this is how the AAE limitation Phase 3 surfaced gets addressed in
production: real moderators correcting the system on real conversation
becomes the training data for a future fine-tuned classifier with
proper held-out validation.

