"""Capacity-aware allocation: the anti-cobweb step.

Crops with room left under their limit come first, best score first. When none
has room, the least over-filled comes first.
"""

from __future__ import annotations


def order(items: list[dict]) -> list[dict]:
    """`items` need 'share_of_limit' (including the new area) and 'score'."""
    return sorted(
        items,
        key=lambda i: (i["share_of_limit"] > 1, i["share_of_limit"] if i["share_of_limit"] > 1 else 0, -i["score"]),
    )
