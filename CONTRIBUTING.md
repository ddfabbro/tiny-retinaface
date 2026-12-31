# Contributing

Thanks for your interest in Tiny RetinaFace. Bug reports, fixes and
improvements are welcome.

For anything larger than a small fix, please
[open an issue](https://github.com/ddfabbro/tiny-retinaface/issues/new/choose)
first so we can agree on the approach. To report a vulnerability, follow the
[security policy](SECURITY.md) instead. For questions and ideas, use
[Discussions](https://github.com/ddfabbro/tiny-retinaface/discussions).

Everyone taking part is expected to follow the
[code of conduct](CODE_OF_CONDUCT.md).

## Development setup

Fork and clone the repository, then use [uv](https://docs.astral.sh/uv/) to
install the package with the development dependencies locked in `uv.lock`:

```
uv sync --extra dev
```

Optionally, install the [pre-commit](https://pre-commit.com) hooks to run ruff
and mypy on every commit:

```
uv run --extra dev pre-commit install
```

## Checks

CI runs these on every pull request:

```
uv run --extra dev ruff format --check .
uv run --extra dev ruff check .
uv run --extra dev mypy
uv run --extra dev pytest tests/ --cov=tiny_retinaface --cov-report term-missing --cov-fail-under=100
```

Run `uv run --extra dev ruff format .` to fix formatting. The tests also run on
Windows, and on macOS after merging. They don't need an internet connection.

## Documentation

The [docs page](https://ddfabbro.com/tiny-retinaface/) is `docs/index.md`, and its
API section comes from the docstrings. To preview it while you edit:

```
uv run --extra docs zensical serve
```

It is published when a pull request is merged.

## Dependencies

Python packages and GitHub Actions are pinned, and Dependabot updates them once
a month. To guard against compromised releases, both Dependabot and uv ignore
versions published in the last 14 days. After changing dependencies in
`pyproject.toml`, run `uv lock` and commit `uv.lock`.

## Pull requests

- Branch from `master` and keep each pull request to one change.
- Add tests for new behavior. Coverage must stay at 100%.
- Add user-facing changes to the `Unreleased` section of
  [CHANGELOG.md](CHANGELOG.md).

## Releasing

For maintainers:

1. In a pull request, update `version` in `pyproject.toml` and `__version__` in
   `tiny_retinaface/__init__.py`, run `uv lock`, and move the `Unreleased` entries in
   `CHANGELOG.md` under the new version and date.
2. After merging, tag that commit on `master` with the version, for example
   `0.2.0`, and push the tag. The release workflow publishes the package to
   PyPI and GitHub, and stops if the tag and the version differ.
