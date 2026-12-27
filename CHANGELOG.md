# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses
[Semantic Versioning](https://semver.org/). Before 1.0, minor versions may change the public API.

## [Unreleased]

### Added

- Package skeleton, continuous integration and contributor documentation.
- Design document for version 0.1.0.
- Input and result models, and the metric definitions.
- Sentence splitting and rule-based claim extraction for English.
- Overlapping passages, word-based evidence ranking, the claim decision rule, and the `Evaluator`
  with batch support.
- `NLIVerifier`, the default verifier, which runs a local model (`nli` extra).
- `OpenAICompatibleProvider` (`openai` extra), `LLMClaimExtractor` and `LLMVerifier`.
- `groundgauge.validation`, which compares labels with human labels, and `Evaluator.check_claim`.

[Unreleased]: https://github.com/VenishPaneliya/GroundGauge/commits/main
