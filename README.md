# GroundGauge

[![CI](https://github.com/VenishPaneliya/GroundGauge/actions/workflows/ci.yml/badge.svg)](https://github.com/VenishPaneliya/GroundGauge/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A Python library, in early development, for checking whether an AI-generated answer is supported by
the context it was given, one claim at a time.

> **Status: planning.** The repository contains the package skeleton and the design. No evaluation
> features work yet, and nothing has been published to PyPI.

## The problem

Applications that answer questions from documents need to know whether each answer is backed by
those documents. A single score can hide what matters:

- **Contradicted and unsupported claims are different failures.** The first suggests the model
  misread its sources. The second often means the right source was never retrieved.
- **"Nothing to check" and "the check failed" are not scores.** Counting them as 0 or 1 distorts
  averages.
- **Checkers make mistakes.** Users need to know how often, preferably on their own data.

## What it will do

The first release, 0.1.0, is planned to:

- split an answer into claims;
- label each claim `SUPPORTED`, `CONTRADICTED` or `INSUFFICIENT_EVIDENCE`;
- link every label to the passages behind it;
- run locally by default, with optional support for OpenAI-compatible LLM endpoints;
- return no score, with a reason, when a score would be meaningless;
- compare its labels with human labels and report its error rates.

It will not check claims against the open web. `SUPPORTED` will mean that the supplied context
agrees with the claim, not that the claim is true.

## Planned API

This does **not** work yet, and may change:

```python
from groundgauge import Evaluator

evaluator = Evaluator()
result = evaluator.evaluate(
    question="What is the capital of France?",
    answer="The capital of France is Berlin.",
    context="France is a European country. Its capital is Paris.",
)

print(result.score)
print(result.claims)
print(result.explanation)
```

## How it is designed

```text
answer  -> claims ----+
                      +-> verification -> label per claim -> metrics -> result
context -> passages --+
```

Claim extraction, evidence retrieval and verification are separate, replaceable parts. The
[design document](docs/design.md) covers the methods, metric definitions and known limits.

## Roadmap

| Version | Goal |
|---|---|
| 0.1.0 alphas | Result models, metrics, claim extraction, local verification, LLM support |
| 0.1.0 | Human-labelled test set, first reproducible benchmark, user documentation |
| 0.2 | Dataset-level rates corrected using human labels |
| Later | Integrations with other frameworks, RAG and agent evaluation |

## Development setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```bash
git clone https://github.com/VenishPaneliya/GroundGauge.git
cd GroundGauge
uv sync
uv run pytest
```

## Contributing

Feedback on the design is the most useful contribution at this stage. See
[CONTRIBUTING.md](CONTRIBUTING.md), or start a
[discussion](https://github.com/VenishPaneliya/GroundGauge/discussions).

## Acknowledgements

The design draws on ideas from published work, including
[RefChecker](https://arxiv.org/abs/2405.14486), [MiniCheck](https://arxiv.org/abs/2404.10774),
[Claimify](https://arxiv.org/abs/2502.10855), [RT4CHART](https://arxiv.org/abs/2603.27752) and
[Verify with Caution](https://arxiv.org/abs/2501.14883). No code from these projects is included.

## License

[Apache License 2.0](LICENSE)
