# About this build

This documentation was built on **2026-12-28 16:37 UTC** from commit c3b5b0c on branch main, for **raglab 0.2.26** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.26) is ahead of the latest release on PyPI (0.2.25): these docs describe unreleased code.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | c3b5b0c6278e8bae5c3265b8e680847f6874ee1b |
| Branch              | main                                     |
| Tags at this commit | 0.2.26                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 52338276486                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 1e36306679f7618d7644bac656f59e65f03c9785 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #006688                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.2.25, older than the documented version (0.2.26).

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout c3b5b0c6278e8bae5c3265b8e680847f6874ee1b
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
