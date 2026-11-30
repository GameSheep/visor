"""Compatibility import for the SuperTuxKart route adapter."""

import sys

from .games.supertuxkart import route

sys.modules[__name__] = route
