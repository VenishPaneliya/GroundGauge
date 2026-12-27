"""Splitting context into passages and choosing which to check."""

from groundgauge.evidence.passages import SentenceWindowSplitter
from groundgauge.evidence.retrieval import EvidenceRetriever, LexicalRetriever

__all__ = ["EvidenceRetriever", "LexicalRetriever", "SentenceWindowSplitter"]
