"""Checking claims against passages."""

from groundgauge.verifiers.base import Verifier
from groundgauge.verifiers.nli import NLIVerifier
from groundgauge.verifiers.overlap import WordOverlapVerifier

__all__ = ["NLIVerifier", "Verifier", "WordOverlapVerifier"]
