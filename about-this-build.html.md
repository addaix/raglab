# About this build

This documentation was built on **2026-12-26 00:50 UTC** from commit ec24e40 on branch main, for **raglab 0.2.20** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.20) is behind the latest release on PyPI (0.2.21): `pip install raglab` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | ec24e4018d9b822da1e470141d11828c1c2d18fb |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 51873187470                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | ec24e4018d9b822da1e470141d11828c1c2d18fb (in the history of the built commit) |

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

Latest release: 0.2.21, newer than the documented version (0.2.20).

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout ec24e4018d9b822da1e470141d11828c1c2d18fb
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
