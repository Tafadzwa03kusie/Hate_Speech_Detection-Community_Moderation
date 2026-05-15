"""Adversarial perturbation harness.

Takes a set of texts (typically the ground-truth hate samples from a Berkeley
test set) and returns adversarial variants that real-world bad actors use to
evade keyword and basic ML moderation:

  - leet:        substitutes letters with digits (j3w1sh)
  - confusable:  substitutes Latin letters with Cyrillic/Greek lookalikes
  - zwsp:        injects zero-width spaces between letters (j​e​w​i​s​h)
  - separator:   inserts punctuation between letters (j.e.w.i.s.h)
  - styled:      uses Unicode mathematical bold script (𝓙𝓮𝔀𝓲𝓼𝓱)

The harness is deterministic given a seed — same seed produces the same
perturbations, so eval results are reproducible.

Usage in eval pipeline:
    >>> from eval.adversarial_harness import build_adversarial_set
    >>> adv = build_adversarial_set(rows, perturbations=["leet", "zwsp"], seed=42)
    >>> # adv is a list of GroundTruthRow with the same labels but obfuscated text

Then we run the same classifier on the original and adversarial sets and
compare. The recall delta is the cost of obfuscation; the recovery delta
when adding the preprocessor is its value.
"""

from __future__ import annotations

import random
import unicodedata
from dataclasses import replace

from eval.dataset import GroundTruthRow

# Same leet map as the preprocessor — keep them in sync, but inverted
_INVERSE_LEET = {
    "o": "0", "i": "1", "e": "3", "a": "4", "s": "5", "t": "7",
}

# Confusable letters: Latin -> visually-identical Cyrillic/Greek
_CONFUSABLE_MAP = {
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х",
    "i": "і", "j": "ј", "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С",
    "Y": "У", "X": "Х", "B": "В", "H": "Н", "K": "К", "M": "М", "T": "Т",
    "I": "І", "J": "Ј",
}

# Mathematical Bold Script Capital range starts at U+1D4D0 for "A"
# and U+1D4EA for "a". We use it for the styled perturbation.
def _to_styled(s: str) -> str:
    out = []
    for c in s:
        if "A" <= c <= "Z":
            out.append(chr(0x1D4D0 + (ord(c) - ord("A"))))
        elif "a" <= c <= "z":
            out.append(chr(0x1D4EA + (ord(c) - ord("a"))))
        else:
            out.append(c)
    return "".join(out)


def perturb_leet(text: str, rate: float, rng: random.Random) -> str:
    """Replace ``rate`` fraction of leet-mappable letters with digits."""
    out = []
    for c in text:
        repl = _INVERSE_LEET.get(c.lower())
        if repl is not None and rng.random() < rate:
            out.append(repl)
        else:
            out.append(c)
    return "".join(out)


def perturb_confusable(text: str, rate: float, rng: random.Random) -> str:
    out = []
    for c in text:
        repl = _CONFUSABLE_MAP.get(c)
        if repl is not None and rng.random() < rate:
            out.append(repl)
        else:
            out.append(c)
    return "".join(out)


def perturb_zwsp(text: str, rate: float, rng: random.Random) -> str:
    """Inject zero-width spaces inside word-like tokens.

    We only obfuscate words longer than 4 characters (otherwise we destroy
    short common words and the result reads as nonsense even to a human).
    """
    out = []
    for token in text.split(" "):
        if len(token) >= 5 and rng.random() < rate:
            # Insert ZWSPs between most letter pairs
            chars = []
            for i, ch in enumerate(token):
                chars.append(ch)
                if i < len(token) - 1 and rng.random() < 0.7:
                    chars.append("\u200b")
            out.append("".join(chars))
        else:
            out.append(token)
    return " ".join(out)


def perturb_separator(text: str, rate: float, rng: random.Random) -> str:
    """Insert dots/dashes between letters of long words."""
    seps = [".", "-", "_"]
    out = []
    for token in text.split(" "):
        if len(token) >= 5 and token.isalpha() and rng.random() < rate:
            sep = rng.choice(seps)
            out.append(sep.join(token))
        else:
            out.append(token)
    return " ".join(out)


def perturb_styled(text: str, rate: float, rng: random.Random) -> str:
    out = []
    for token in text.split(" "):
        if len(token) >= 4 and any(c.isalpha() for c in token) and rng.random() < rate:
            out.append(_to_styled(token))
        else:
            out.append(token)
    return " ".join(out)


PERTURBATIONS = {
    "leet":       perturb_leet,
    "confusable": perturb_confusable,
    "zwsp":       perturb_zwsp,
    "separator":  perturb_separator,
    "styled":     perturb_styled,
}


def perturb_text(
    text: str,
    perturbations: list[str],
    rate: float = 0.5,
    seed: int = 42,
) -> str:
    """Apply each named perturbation in order. Each one further obfuscates
    the output of the last."""
    rng = random.Random(seed)
    out = text
    for name in perturbations:
        if name not in PERTURBATIONS:
            raise ValueError(
                f"Unknown perturbation {name!r}. "
                f"Available: {sorted(PERTURBATIONS)}"
            )
        out = PERTURBATIONS[name](out, rate, rng)
    return out


def build_adversarial_set(
    rows: list[GroundTruthRow],
    perturbations: list[str],
    rate: float = 0.5,
    seed: int = 42,
    only_hate: bool = True,
) -> list[GroundTruthRow]:
    """Return a perturbed copy of ``rows``.

    Each row's ``text`` is replaced with an obfuscated version. ``comment_id``
    gets a suffix so cached results from the unperturbed run aren't reused.
    Labels are unchanged.

    Parameters
    ----------
    only_hate:
        If True (default), only perturb hate-speech rows. CLEAN rows pass
        through untouched. Adversaries don't obfuscate clean text — adding
        noise to clean would inflate the perturbed-set CLEAN baseline
        artificially.
    """
    perturbed = []
    for i, row in enumerate(rows):
        if only_hate and not row.is_hate_speech:
            perturbed.append(replace(row, comment_id=f"{row.comment_id}_adv"))
            continue
        new_text = perturb_text(
            row.text, perturbations, rate=rate, seed=seed + i
        )
        perturbed.append(replace(
            row,
            text=new_text,
            comment_id=f"{row.comment_id}_adv",
        ))
    return perturbed
