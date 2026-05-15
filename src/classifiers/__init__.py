"""Classifier implementations.

The abstract ``Classifier`` base class is in ``base.py``. Each concrete
classifier (GPT, HuggingFace, keyword baseline, ensemble) implements the same
interface so they're interchangeable in eval, in the UI, and in the Discord bot.
"""

from src.classifiers.base import Classifier, ClassificationResult

__all__ = ["Classifier", "ClassificationResult"]
