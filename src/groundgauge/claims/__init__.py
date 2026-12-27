"""Turning answers into claims."""

from groundgauge.claims.base import ClaimExtractor
from groundgauge.claims.rules import RuleBasedClaimExtractor

__all__ = ["ClaimExtractor", "RuleBasedClaimExtractor"]
