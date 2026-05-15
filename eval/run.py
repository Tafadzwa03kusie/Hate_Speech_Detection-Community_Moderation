"""CLI for running evaluations.

Usage:

    python -m eval.run --classifier gpt --samples 200
    python -m eval.run --classifier keyword --samples 200
    python -m eval.run --classifier gpt --samples 1000 --threshold 0.5

Outputs:
  - eval/results/<classifier>/run.jsonl    — per-row predictions
  - eval/results/<classifier>/metrics.json — computed metrics
  - eval/results/<classifier>/confusion.png — confusion matrix heatmap
  - Summary printed to stdout
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Make `src` and `eval` importable when run as `python -m eval.run`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from eval.dataset import load_berkeley, stratified_sample  # noqa: E402
from eval.harness import run_eval  # noqa: E402
from eval.metrics import compute_metrics, plot_confusion_matrix  # noqa: E402
from src.classifiers.base import Classifier  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval.run")


def build_classifier(
    name: str,
    prompt: str | None = None,
    preprocess: bool = False,
) -> Classifier:
    """Factory: map CLI name to a Classifier instance.

    For ``gpt``, the optional ``prompt`` argument selects which versioned
    prompt to use. Default is the active prompt in ``src.prompts``. Valid
    values: ``"v4"``, ``"v5"`` (or any future PROMPT_V* constant).

    If ``preprocess`` is True, the AdversarialPreprocessor is wrapped around
    the GPT classifier (no effect on the keyword classifier).
    """
    if name == "gpt":
        from src.classifiers.gpt_classifier import GPTClassifier
        from src import prompts as P
        from src.preprocessing.adversarial import AdversarialPreprocessor

        preprocessor = AdversarialPreprocessor() if preprocess else None
        if prompt is None:
            return GPTClassifier(preprocessor=preprocessor)
        prompt_attr = f"PROMPT_{prompt.upper()}"
        if not hasattr(P, prompt_attr):
            raise ValueError(
                f"Unknown prompt {prompt!r}. Looked for {prompt_attr} "
                f"in src.prompts. Add the constant or use a different value."
            )
        return GPTClassifier(
            system_prompt=getattr(P, prompt_attr),
            prompt_version=prompt.lower(),
            preprocessor=preprocessor,
        )
    if name == "keyword":
        from src.classifiers.keyword_classifier import KeywordClassifier
        return KeywordClassifier()
    if name == "hf":
        from src.classifiers.hf_classifier import HFClassifier
        return HFClassifier()
    if name == "ensemble":
        from src.classifiers.gpt_classifier import GPTClassifier
        from src.classifiers.hf_classifier import HFClassifier
        from src.classifiers.ensemble_classifier import EnsembleClassifier
        from src import prompts as P
        from src.preprocessing.adversarial import AdversarialPreprocessor

        preprocessor = AdversarialPreprocessor() if preprocess else None
        if prompt is None:
            gpt = GPTClassifier(preprocessor=preprocessor)
        else:
            prompt_attr = f"PROMPT_{prompt.upper()}"
            if not hasattr(P, prompt_attr):
                raise ValueError(f"Unknown prompt {prompt!r}")
            gpt = GPTClassifier(
                system_prompt=getattr(P, prompt_attr),
                prompt_version=prompt.lower(),
                preprocessor=preprocessor,
            )
        hf = HFClassifier()
        return EnsembleClassifier(hf=hf, gpt=gpt)
    raise ValueError(f"Unknown classifier: {name}.")


def print_summary(metrics) -> None:
    print("\n" + "=" * 60)
    print(f"  Eval results — {metrics.classifier_name}")
    print("=" * 60)
    print(f"  Total samples       : {metrics.n_total}")
    print(f"  Errors (excluded)   : {metrics.n_errors}")
    print(f"  Evaluated           : {metrics.n_evaluated}")
    print()
    print("  Binary (hate vs clean)")
    print(f"    accuracy  : {metrics.binary_accuracy:.3f}")
    print(f"    precision : {metrics.binary_precision:.3f}")
    print(f"    recall    : {metrics.binary_recall:.3f}")
    print(f"    f1        : {metrics.binary_f1:.3f}")
    print()
    print("  Multi-class (8 categories)")
    print(f"    accuracy (lenient) : {metrics.category_accuracy:.3f}")
    print(f"    macro F1           : {metrics.category_macro_f1:.3f}")
    print(f"    subgroup set F1    : {metrics.subgroup_set_f1:.3f}")
    print()
    print("  Per-category F1 (support)")
    for cat, m in metrics.per_category.items():
        print(f"    {cat:<20s}  F1={m['f1']:.3f}  P={m['precision']:.3f}  "
              f"R={m['recall']:.3f}  n={int(m['support'])}")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a classifier eval against Berkeley.")
    parser.add_argument(
        "--classifier", required=True, choices=["gpt", "keyword", "hf", "ensemble"],
        help="Which classifier to evaluate.",
    )
    parser.add_argument(
        "--prompt", default=None,
        help="Prompt version for the GPT classifier (e.g. 'v4', 'v5'). "
             "Default: the currently active prompt in src/prompts.py.",
    )
    parser.add_argument(
        "--preprocess", action="store_true",
        help="Wrap the GPT classifier with the adversarial preprocessor "
             "(de-obfuscates Unicode, leetspeak, zero-width chars, etc.).",
    )
    parser.add_argument(
        "--perturb", default=None,
        help="Apply adversarial perturbations to the test set before "
             "classification. Comma-separated list, e.g. 'leet,zwsp,confusable'. "
             "Available: leet, confusable, zwsp, separator, styled.",
    )
    parser.add_argument(
        "--perturb-rate", type=float, default=0.5,
        help="Per-character/per-word probability for each perturbation (0-1).",
    )
    parser.add_argument(
        "--samples", type=int, default=200,
        help="Stratified sample size (default 200).",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="hate_speech_score threshold for is_hate (Berkeley convention 0.5).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for the stratified sample.",
    )
    parser.add_argument(
        "--dataset", default="berkeley", choices=["berkeley", "fairness_v1"],
        help="Which test set to evaluate against. 'berkeley' (default) is the "
             "standard 1000-sample stratified slice of UC Berkeley Measuring "
             "Hate Speech. 'fairness_v1' is the Phase 3 hand-curated audit "
             "set covering AAVE, queer in-group, religious self-discussion, "
             "news quotation, counter-speech, satire, non-protected aggression, "
             "and a true-hate control slice.",
    )
    parser.add_argument(
        "--sleep", type=float, default=0.0,
        help="Seconds to sleep between API calls (0 for none).",
    )
    args = parser.parse_args()

    if args.dataset == "berkeley":
        logger.info("Loading Berkeley dataset (threshold=%s)", args.threshold)
        rows = load_berkeley(score_threshold=args.threshold)
        logger.info("Stratified sampling %d rows...", args.samples)
        sample = stratified_sample(rows, n=args.samples, seed=args.seed)
    elif args.dataset == "fairness_v1":
        from eval.fairness_audit import load_fairness_audit_v1
        logger.info("Loading Phase 3 fairness audit set v1...")
        audit_rows = load_fairness_audit_v1()
        sample = [r.to_ground_truth_row() for r in audit_rows]
        # The fairness audit is a fixed test set; --samples and --seed are
        # ignored (with a notice) since the whole curated set is the test.
        if args.samples != parser.get_default("samples"):
            logger.info(
                "Note: --samples ignored for fairness_v1 dataset (using all %d rows)",
                len(sample),
            )
        if args.seed != parser.get_default("seed"):
            logger.info("Note: --seed ignored for fairness_v1 (test set is fixed)")
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    perturb_tag = ""
    if args.perturb:
        from eval.adversarial_harness import build_adversarial_set
        perturbations = [p.strip() for p in args.perturb.split(",") if p.strip()]
        logger.info(
            "Perturbing test set with %s (rate=%.2f)...",
            perturbations, args.perturb_rate,
        )
        sample = build_adversarial_set(
            sample, perturbations=perturbations,
            rate=args.perturb_rate, seed=args.seed,
        )
        perturb_tag = "_adv-" + "-".join(perturbations)

    logger.info(
        "Building classifier: %s (prompt=%s, preprocess=%s)",
        args.classifier, args.prompt or "active", args.preprocess,
    )
    clf = build_classifier(
        args.classifier, prompt=args.prompt, preprocess=args.preprocess,
    )
    # Tag the classifier name with the perturbation set so cache directories
    # don't collide between perturbed and unperturbed runs.
    if perturb_tag:
        clf.name = f"{clf.name}{perturb_tag}"
    # Tag fairness runs separately from Berkeley runs even for the same classifier.
    if args.dataset == "fairness_v1":
        clf.name = f"{clf.name}__fairness_v1"

    logger.info("Running eval...")
    paired = run_eval(clf, sample, sleep_between=args.sleep)

    logger.info("Computing metrics...")
    metrics = compute_metrics(clf.name, paired)

    # Save outputs alongside the run.jsonl
    from eval.harness import DEFAULT_RESULTS_ROOT, _safe_dirname
    out_dir = DEFAULT_RESULTS_ROOT / _safe_dirname(clf.name)
    (out_dir / "metrics.json").write_text(json.dumps(metrics.to_dict(), indent=2))
    plot_confusion_matrix(metrics, out_dir / "confusion.png")

    print_summary(metrics)

    # For fairness audits, also print the disaggregated breakdown — that's
    # the actual deliverable, not the standard per-category metrics.
    if args.dataset == "fairness_v1":
        from eval.fairness_audit import fairness_metrics, format_fairness_summary
        fmetrics = fairness_metrics(paired)
        (out_dir / "fairness_metrics.json").write_text(
            json.dumps(fmetrics, indent=2)
        )
        print()
        print(format_fairness_summary(fmetrics, clf.name))

    print(f"\nArtifacts written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
