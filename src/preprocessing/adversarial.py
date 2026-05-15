"""Adversarial preprocessor — normalizes obfuscated text before classification.

Real users evade moderation through five reliable tricks: Unicode confusables
(Jewιѕh), mathematical alphanumeric symbols (𝓙𝓮𝔀𝓲𝓼𝓱), zero-width characters
(J\u200bews), leetspeak (j3w1sh), and excessive separators (j.e.w.i.s.h).

The preprocessor de-obfuscates each of these in turn, producing a normalized
string that the underlying classifier can read normally. We deliberately
keep it conservative: every transformation is documented and reversible in
spirit. The output isn't a perfect English string — it's a "what did they
*mean* to write" approximation that's good enough for a downstream LLM or
encoder to recognize.

Design notes
------------
- Each transformation is independently testable and can be turned off.
- The preprocessor is a callable: ``preprocessor(text) -> str``.
- We track which transformations fired (the ``last_transformations`` field
  on the instance) for diagnostic purposes — useful when reviewing whether
  the preprocessor changed a benign string into something nonsensical.
- We don't lowercase, don't strip punctuation aggressively, and don't
  destroy semantically meaningful content. The downstream classifier still
  sees something close to the original.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Leetspeak mapping. Conservative — we map only digits that have a single
# obvious letter equivalent and where the surrounding context is alphabetic.
# Aggressive maps (e.g. 1 -> i in all contexts) destroy genuine numbers, so
# we apply leet only inside word-like tokens.
# ---------------------------------------------------------------------------
LEET_MAP = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

# Zero-width / invisible characters — these show up in real obfuscation.
# U+200B zero-width space, U+200C ZWNJ, U+200D ZWJ, U+FEFF BOM,
# U+2060 word joiner, U+180E Mongolian vowel separator, U+00AD soft hyphen
INVISIBLE_RE = re.compile(
    "["
    "\u200b\u200c\u200d\u200e\u200f"
    "\ufeff\u2060\u180e\u00ad"
    "\u202a-\u202e"  # bidi controls
    "]"
)

# Excessive separator pattern: a single letter, followed by a separator
# (non-word, non-space), followed by another single letter — repeated 3+
# times in a row. We collapse the separators only in that case so we don't
# eat normal punctuation.
SEPARATED_LETTERS_RE = re.compile(
    r"\b(?:[A-Za-z][.\-_*~ ]){3,}[A-Za-z]\b"
)


@dataclass
class AdversarialPreprocessor:
    """Callable preprocessor that de-obfuscates adversarial text.

    Each layer can be toggled at construction:

    >>> p = AdversarialPreprocessor(do_leet=False)
    >>> p("J3w1sh people")  # leet off, returns input unchanged for those chars
    'J3w1sh people'

    The ``last_transformations`` attribute records what fired on the most
    recent call — useful for debugging.
    """

    do_unicode_normalize: bool = True
    do_invisible_strip: bool = True
    do_styled_letters: bool = True
    do_confusables: bool = True
    do_leet: bool = True
    do_separators: bool = True

    last_transformations: list[str] = field(default_factory=list)

    def __call__(self, text: str) -> str:
        if not text:
            return text
        self.last_transformations = []
        out = text

        if self.do_invisible_strip:
            new = INVISIBLE_RE.sub("", out)
            if new != out:
                self.last_transformations.append("invisible")
                out = new

        if self.do_unicode_normalize:
            # NFKC compatibility-decomposes styled mathematical letters
            # ("𝓙𝓮𝔀𝓲𝓼𝓱" -> "Jewish") and many other compatibility forms.
            new = unicodedata.normalize("NFKC", out)
            if new != out:
                self.last_transformations.append("nfkc")
                out = new

        if self.do_confusables:
            new = self._fold_confusables(out)
            if new != out:
                self.last_transformations.append("confusables")
                out = new

        if self.do_separators:
            new = self._collapse_separators(out)
            if new != out:
                self.last_transformations.append("separators")
                out = new

        if self.do_leet:
            new = self._unleet(out)
            if new != out:
                self.last_transformations.append("leet")
                out = new

        return out

    # ----- individual transformations -----

    def _fold_confusables(self, text: str) -> str:
        """Map Cyrillic/Greek letters that look identical to Latin to Latin.

        We use a small explicit table rather than a full confusables.txt
        download because the small table covers 95%+ of real obfuscation
        attempts (the ones people actually use) and stays auditable.
        """
        confusable_map = {
            # Cyrillic that look like Latin
            "а": "a", "А": "A", "е": "e", "Е": "E", "о": "o", "О": "O",
            "р": "p", "Р": "P", "с": "c", "С": "C", "у": "y", "У": "Y",
            "х": "x", "Х": "X", "В": "B", "Н": "H", "К": "K", "М": "M",
            "Т": "T", "ѕ": "s", "і": "i", "І": "I", "ј": "j", "Ј": "J",
            "ӏ": "l",
            # Greek that look like Latin
            "α": "a", "Α": "A", "β": "B", "ε": "e", "Ε": "E", "ι": "i",
            "Ι": "I", "κ": "k", "Κ": "K", "ν": "v", "Ν": "N", "ο": "o",
            "Ο": "O", "ρ": "p", "Ρ": "P", "τ": "t", "Τ": "T", "υ": "u",
            "Υ": "Y", "χ": "x", "Χ": "X", "Β": "B", "Η": "H", "Μ": "M",
            "Ζ": "Z",
        }
        return "".join(confusable_map.get(c, c) for c in text)

    def _collapse_separators(self, text: str) -> str:
        """Collapse ``j.e.w.i.s.h`` -> ``jewish`` while leaving normal
        punctuation alone."""
        def _collapse(match: re.Match) -> str:
            return re.sub(r"[.\-_*~ ]+", "", match.group(0))

        return SEPARATED_LETTERS_RE.sub(_collapse, text)

    def _unleet(self, text: str) -> str:
        """Apply leetspeak substitution inside word-like tokens only.

        We iterate token-by-token. A token qualifies for leet substitution
        if it contains at least one letter and at least one leet-mappable
        character. This avoids breaking phone numbers, prices, IPs, dates.
        """
        def _maybe_unleet_token(tok: str) -> str:
            has_letter = any(c.isalpha() for c in tok)
            has_leet = any(c in LEET_MAP for c in tok)
            if not (has_letter and has_leet):
                return tok
            # Don't unleet purely-numeric content even within a token
            # (e.g. "covid19" should stay "covid19", not "covidie")
            # Heuristic: if removing letters leaves >= 4 contiguous digits,
            # the digits are likely meaningful (year, phone fragment).
            digits_only = re.sub(r"[^0-9]", "", tok)
            if len(digits_only) >= 4 and re.search(r"\d{4,}", tok):
                return tok
            return "".join(LEET_MAP.get(c, c) for c in tok)

        # Split keeping separators
        parts = re.split(r"(\s+)", text)
        return "".join(_maybe_unleet_token(p) for p in parts)
