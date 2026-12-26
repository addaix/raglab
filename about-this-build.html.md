# About this build

This documentation was built on **2026-12-26 00:26 UTC** from commit bb8d0ac on branch main, for **raglab 0.2.19** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | bb8d0ac4f95b167cfc8e73b2ce0c380c51348ed3 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 51870566400                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | bb8d0ac4f95b167cfc8e73b2ce0c380c51348ed3 (in the history of the built commit) |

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

Latest release: 0.2.19, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout bb8d0ac4f95b167cfc8e73b2ce0c380c51348ed3
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
