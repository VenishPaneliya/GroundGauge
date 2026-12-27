"""Exceptions raised by GroundGauge."""


class GroundGaugeError(Exception):
    """Base class for all GroundGauge errors."""


class ExtractionError(GroundGaugeError):
    """Claims could not be extracted from an answer."""


class VerificationError(GroundGaugeError):
    """A claim could not be checked against its passages."""


class MissingDependencyError(GroundGaugeError, ImportError):
    """An optional dependency is not installed."""
