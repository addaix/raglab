# About this build

This documentation was built on **2026-12-25 20:08 UTC** from commit 382da61 on branch main, for **raglab 0.2.18** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.18) is behind the latest release on PyPI (0.2.19): `pip install raglab` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 382da61b0d65ed6003dbbe6cf949045c402118df |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 51841090983                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 382da61b0d65ed6003dbbe6cf949045c402118df (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.2.19, newer than the documented version (0.2.18).

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout 382da61b0d65ed6003dbbe6cf949045c402118df
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
