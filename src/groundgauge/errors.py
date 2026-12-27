"""Exceptions raised by GroundGauge."""


class GroundGaugeError(Exception):
    """Base class for all GroundGauge errors."""


class ExtractionError(GroundGaugeError):
    """Claims could not be extracted from an answer."""


class VerificationError(GroundGaugeError):
    """A claim could not be checked against its passages."""


class MissingDependencyError(GroundGaugeError, ImportError):
    """An optional dependency is not installed."""


class ProviderError(GroundGaugeError):
    """A request to a language model failed, or its reply was unusable."""


class ProviderSetupError(GroundGaugeError):
    """A language model service cannot be used until its settings are fixed.

    This is not a ``ProviderError``, so it stops an evaluation instead of marking every claim as
    failed.
    """
