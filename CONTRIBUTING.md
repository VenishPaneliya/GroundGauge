# Contributing

Thank you for your interest. By taking part, you agree to the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Where to start

- **Questions and early ideas:** open a
  [discussion](https://github.com/VenishPaneliya/GroundGauge/discussions).
- **Bugs, features and wrong verdicts:** open an
  [issue](https://github.com/VenishPaneliya/GroundGauge/issues/new/choose).
- **Security problems:** follow [SECURITY.md](SECURITY.md).

Please open an issue before starting a large change or adding a dependency, so we can agree on the
approach first. Small fixes can go straight to a pull request.

## Setup

Install [uv](https://docs.astral.sh/uv/), fork the repository, then run:

```bash
uv sync
```

## Checks

CI runs these on every pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv build
```

`uv run ruff format .` fixes formatting.

## Pull requests

1. Branch from `main`, using a name such as `feat/claim-splitter`, `fix/empty-answer` or
   `docs/metrics`.
2. Keep each pull request to one purpose.
3. Add tests. They must be repeatable, and need no network access or API keys.
4. Add type hints, and docstrings for public code.
5. Update the documentation and [CHANGELOG.md](CHANGELOG.md) if users will notice the change.

Reviews look at correctness first, then tests, public API and readability. Pull requests are
squash-merged once CI passes and the maintainer approves.

## Evaluation results and data

- Never report a number you did not measure. Include the command, versions and settings.
- Do not tune thresholds or prompts on test data.
- State the source and licence of any data, model or code you add. Some evaluation projects use
  licences that do not allow their code to be copied here.

## Licence

Contributions are accepted under the [Apache License 2.0](LICENSE), as described in its section 5.
