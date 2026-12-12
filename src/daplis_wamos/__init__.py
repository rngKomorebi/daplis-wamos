"""DAPLIS-WAMOS: LinoSPAD2 cluster analysis workers for the wamos master app.

The analysis lives in standalone scripts under ``daplis_wamos/workers``: the
master app copies one script plus ``config.json`` to a node and runs it with
no arguments. The scripts are not imported by anything; this package only
makes them installable and lets you find them::

    from daplis_wamos import workers_dir
    workers_dir()   # folder holding the scripts and config.json
"""

from pathlib import Path

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("daplis_wamos")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"


def workers_dir() -> Path:
    """Return the folder that holds the worker scripts and config.json.

    Returns
    -------
    pathlib.Path
        Absolute path of ``daplis_wamos/workers``.
    """
    return Path(__file__).resolve().parent / "workers"
