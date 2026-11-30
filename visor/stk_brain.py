"""Compatibility import for the SuperTuxKart decision and learning adapter."""

import sys

from .games.supertuxkart import brain

sys.modules[__name__] = brain
