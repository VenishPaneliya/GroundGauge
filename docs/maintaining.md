# Maintainer guide

## Issues

Apply one type label (`bug`, `enhancement`, `documentation`, `evaluation-quality`) and close
duplicates with a link. Use `good first issue` only for real work with a clear goal, the relevant
files and a way to test it.

For a wrong verdict, find the responsible stage first: extraction, retrieval, verification or the
decision rule. Add accepted examples to development data, never to the test set.

## Pull requests

1. Check the purpose and scope before the details.
2. Require passing CI, and tests for changed behaviour.
3. Look closely at public API changes, new dependencies, licences and reported numbers.
4. Read changes to workflow files before approving a CI run from a new contributor.
5. Squash-merge, with a title that makes sense in the history.

## Versions

- **Before 1.0:** a minor version may break the API, with a changelog note. A patch version may not.
- **From 1.0:** semantic versioning, with a deprecation warning at least one minor version before a
  removal.
- A change to a default model, threshold or prompt can change scores. Treat it as at least a minor
  version, and describe the effect in the changelog.

## Releases

1. Open a pull request that sets `__version__` and dates the changelog section.
2. Merge it once CI passes.
3. Tag that commit as `vX.Y.Z`, and create a GitHub release from the changelog section.
4. Open a pull request that sets the next `.dev0` version.

Publishing to PyPI is not configured yet. When it is, use
[trusted publishing](https://docs.pypi.org/trusted-publishers/) rather than a stored token.
