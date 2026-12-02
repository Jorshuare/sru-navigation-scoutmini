# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Custom robot configurations and assets for navigation tasks."""

import os

# Path to the local data directory containing robots and policies
ISAACLAB_NAV_TASKS_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
"""Path to the navigation tasks assets data directory."""

# Upstream (sru-navigation-sim) also exports the B2W and ANYmal-on-wheels configs here.
# This project is Scout-Mini-only, so only SCOUT_MINI_CFG is provided.
from .scout_mini import *

__all__ = ["ISAACLAB_NAV_TASKS_ASSETS_DIR", "SCOUT_MINI_CFG"]
