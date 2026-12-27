"""Checking claims against passages."""

from groundgauge.verifiers.base import Verifier
from groundgauge.verifiers.overlap import WordOverlapVerifier

__all__ = ["Verifier", "WordOverlapVerifier"]
