# About this build

This documentation was built on **2026-12-26 03:49 UTC** from commit f292481 on branch main, for **raglab 0.2.22** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.22) is behind the latest release on PyPI (0.2.23): `pip install raglab` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | f29248150dbf8bce34507d3b84c737f619edd4aa |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 51892513873                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | f29248150dbf8bce34507d3b84c737f619edd4aa (in the history of the built commit) |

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

Latest release: 0.2.23, newer than the documented version (0.2.22).

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout f29248150dbf8bce34507d3b84c737f619edd4aa
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
