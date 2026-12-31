"""oport: portfolio analytics - performance, attribution, risk, fixed income.

The version is read from the installed distribution rather than written here,
so there is one place to change it when releasing: pyproject.toml. A checkout
that was never installed has no distribution metadata to read, and says so
with "0.0.0.dev0" rather than failing an import that has nothing to do with
versions.
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("oport")
except PackageNotFoundError:  # a source tree, not an installed distribution
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
