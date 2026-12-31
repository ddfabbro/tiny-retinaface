# Contributing

Thanks for your interest in Tiny RetinaFace. Bug reports, fixes and
improvements are welcome.

For anything larger than a small fix, please
[open an issue](https://github.com/ddfabbro/tiny-retinaface/issues/new/choose)
first so we can agree on the approach. To report a vulnerability, follow the
[security policy](SECURITY.md) instead.

## Development setup

Fork and clone the repository, then install the package in a virtual
environment with its development dependencies:

```
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

Optionally, install the [pre-commit](https://pre-commit.com) hooks to run ruff
on every commit:

```
pip install pre-commit
pre-commit install
```

## Checks

CI runs these on every pull request:

```
ruff format --check .
ruff check .
pytest tests/ --cov=retinaface --cov-report term-missing --cov-fail-under=100
```

Run `ruff format .` to fix formatting. The tests need an internet connection,
because one of them downloads an image.

## Pull requests

- Branch from `master` and keep each pull request to one change.
- Add tests for new behavior. Coverage must stay at 100%.
- Add user-facing changes to the `Unreleased` section of
  [CHANGELOG.md](CHANGELOG.md).

## Releasing

For maintainers:

1. In a pull request, update `version` in `pyproject.toml` and move the
   `Unreleased` entries in `CHANGELOG.md` under the new version and date.
2. After merging, tag that commit on `master` with the version, for example
   `0.2.0`, and push the tag. The release workflow publishes the package to
   PyPI and GitHub.
