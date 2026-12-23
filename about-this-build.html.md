# About this build

This documentation was built on **2026-12-23 17:55 UTC** from commit 84e0057 on branch main, for **raglab 0.2.18** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 84e0057eca49efaa7a04be19bfae83bde485f89a |
| Branch              | main                                     |
| Tags at this commit | 0.2.18                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/raglab         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/raglab                                                                 |
| Run          | 51399111205                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | b7f8f18f34eaa5ddb21c887c2ab9e2447e50fd4e (in the history of the built commit) |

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

Latest release: 0.2.18, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/addaix/raglab && cd raglab
git checkout 84e0057eca49efaa7a04be19bfae83bde485f89a
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
