# Salt Lake Valley py

[![Tests](https://github.com/jmineau/slv/actions/workflows/tests.yml/badge.svg)](https://github.com/jmineau/slv/actions/workflows/tests.yml)
[![Documentation](https://github.com/jmineau/slv/actions/workflows/docs.yml/badge.svg)](https://github.com/jmineau/slv/actions/workflows/docs.yml)
[![Code Quality](https://github.com/jmineau/slv/actions/workflows/quality.yml/badge.svg)](https://github.com/jmineau/slv/actions/workflows/quality.yml)
[![codecov](https://codecov.io/gh/jmineau/slv/branch/main/graph/badge.svg)](https://codecov.io/gh/jmineau/slv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22258471.svg)](https://doi.org/10.5281/zenodo.22258471)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pyrefly](https://img.shields.io/badge/types-pyrefly-blue.svg)](https://pyrefly.org)

Salt Lake Valley python modules

## Installation

```bash
git clone https://github.com/jmineau/slv.git
cd slv
uv sync  # or: pip install -e ".[inversion]"
```

The [installation guide](https://jmineau.github.io/slv/stable/getting_started/installation.html) covers
the pixi environment (needed for the EPA and EDGAR priors) and the data locations.

## Usage

A map of the valley:

```python
from slv.basemap import SaltLake

m = (SaltLake(tiles="terrain")          # Stadia stamen_terrain; needs $STADIA_API_KEY
     .add_population()
     .add_trax(lines="RG")
     .add_sites(["wbb", "ldf", "hdp"], labels={"wbb": "UOU"})
     .add_mesowest()
     .add_legend().add_locator_map().add_north_arrow())
m.fig.savefig("slv.png", dpi=300)
```

The [quickstart](https://jmineau.github.io/slv/stable/getting_started/quickstart.html) runs without any
data, and the guides cover
[measurements](https://jmineau.github.io/slv/stable/guides/measurements.html),
[TRAX receptors](https://jmineau.github.io/slv/stable/guides/trax.html),
[running an inversion](https://jmineau.github.io/slv/stable/guides/inversion.html) and
[sweeps](https://jmineau.github.io/slv/stable/guides/sweeps.html).

## Documentation

Full documentation is available at [https://jmineau.github.io/slv/](https://jmineau.github.io/slv/)

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Use of AI coding agents

This project is developed with the help of AI coding agents, directed and
reviewed by the maintainer, who owns the design and the science.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

**James Mineau** - [jmineau](https://github.com/jmineau)
