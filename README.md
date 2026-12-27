# GroundGauge

[![CI](https://github.com/VenishPaneliya/GroundGauge/actions/workflows/ci.yml/badge.svg)](https://github.com/VenishPaneliya/GroundGauge/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A Python library, in early development, for checking whether an AI-generated answer is supported by
the context it was given, one claim at a time.

> **Status: pre-alpha.** The main pipeline works, but its accuracy has not been measured yet, so do
> not rely on its labels. The API may change. Nothing has been published to PyPI.

## The problem

Applications that answer questions from documents need to know whether each answer is backed by
those documents. A single score can hide what matters:

- **Contradicted and unsupported claims are different failures.** The first suggests the model
  misread its sources. The second often means the right source was never retrieved.
- **"Nothing to check" and "the check failed" are not scores.** Counting them as 0 or 1 distorts
  averages.
- **Checkers make mistakes.** Users need to know how often, preferably on their own data.

## What it does

- Splits an answer into claims.
- Labels each claim `SUPPORTED`, `CONTRADICTED` or `INSUFFICIENT_EVIDENCE`.
- Links every label to the passages behind it.
- Runs locally by default, without sending your text to any service.
- Can use an LLM instead, through any OpenAI-compatible API.
- Measures how often it agrees with human labels on your own data.
- Gives no score, with a reason, when a score would be meaningless.

It does not check claims against the open web. `SUPPORTED` means that the supplied context agrees
with the claim, not that the claim is true.

## Installation

Python 3.11 or later is required. Until the first release, install from GitHub:

```bash
pip install "groundgauge[nli] @ git+https://github.com/VenishPaneliya/GroundGauge.git"
```

The `nli` extra adds PyTorch and Transformers for the local model, which is about 0.9 GB and is
downloaded on first use. A GPU is optional but much faster.

## Quick start

```python
from groundgauge import Evaluator

evaluator = Evaluator()
result = evaluator.evaluate(
    question="What is the capital of France?",
    answer="The capital of France is Berlin.",
    context="France is a European country. Its capital is Paris.",
)

print(result.score)
print(result.claims[0].label)
print(result.claims[0].explanation)
```

Output:

```text
0.0
CONTRADICTED
Contradicted by document 1: "France is a European country. Its capital is Paris."
```

`result.model_dump_json()` returns everything, including text positions, scores and settings.

## Using an LLM

Install the `openai` extra instead of `nli`. An LLM can extract claims, verify them, or both. With a
hosted service, **the answer and context are sent to that service**.

```python
from groundgauge import Evaluator
from groundgauge.claims import LLMClaimExtractor
from groundgauge.providers import OpenAICompatibleProvider
from groundgauge.verifiers import LLMVerifier

# A local llama.cpp server. For OpenAI, leave out base_url and set OPENAI_API_KEY.
provider = OpenAICompatibleProvider("local-model", base_url="http://localhost:8080/v1")
evaluator = Evaluator(LLMVerifier(provider), extractor=LLMClaimExtractor(provider))
```

An LLM's labels are its judgement, not ground truth.

## Check it on your own data

Label some claims yourself, and see how often the evaluator agrees:

```python
from groundgauge import Evaluator, Label
from groundgauge.validation import LabelledClaim, validate

context = "The shop is open from 9 am to 5 pm."
examples = [
    LabelledClaim(claim="The shop opens at 9 am.", context=context, label=Label.SUPPORTED),
    LabelledClaim(claim="The shop closes at 8 pm.", context=context, label=Label.CONTRADICTED),
    # Add many more: a few examples say very little.
]
print(validate(Evaluator(), examples))
```

The report gives precision, recall, F1, false positive and false negative rates, with 95% confidence
intervals for the rates.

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

Add `--extra nli` to `uv sync` to work with the local model.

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
