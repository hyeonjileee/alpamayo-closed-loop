"""Frozen route-text vocabulary used when the command-conditioned CoC was collected.

Derived from alpasim_jm/route_nav/alpamayo15.py. Detection happened upstream;
the D1-D4 pipeline reads each snapshot's stored nav_text and checks it here.
"""

import re

_NAV_TEXT_PATTERN = re.compile(
    r"(?:Continue straight|Turn (?:left|right) in (?:[5-9]|[12][0-9]|3[0-9]|40)m)"
)


def validate_navigation_text(nav_text: str) -> str:
    if _NAV_TEXT_PATTERN.fullmatch(nav_text) is None:
        raise ValueError(f"unsupported Alpamayo navigation text: {nav_text!r}")
    return nav_text
