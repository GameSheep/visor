"""Compatibility import and CLI for the SuperTuxKart adapter."""

import sys

from .games.supertuxkart import driver

if __name__ == "__main__":
    raise SystemExit(driver.main())

sys.modules[__name__] = driver
