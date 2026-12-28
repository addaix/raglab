# About this build

This documentation was built on **2026-12-28 16:21 UTC** from commit 66a316c on branch main, for **raglab 0.2.24** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.24) is behind the latest release on PyPI (0.2.25): `pip install raglab` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 66a316cb54da5b4752eedabd8ca03b6a4fdafa31 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 52335312502                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 66a316cb54da5b4752eedabd8ca03b6a4fdafa31 (in the history of the built commit) |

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

Latest release: 0.2.25, newer than the documented version (0.2.24).

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout 66a316cb54da5b4752eedabd8ca03b6a4fdafa31
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
