"""Upstream example scenarios; ``load(name)`` imports one of these files as a module."""
import imp
import os.path as osp


def load(name):
    """Import ``scenarios/<name>`` from its file path and return the module.

    Uses the deprecated ``imp`` module (removed in Python 3.12).
    """
    pathname = osp.join(osp.dirname(__file__), name)
    return imp.load_source('', pathname)
