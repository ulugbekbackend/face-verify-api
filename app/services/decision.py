"""Turning a similarity score into a decision."""

from __future__ import annotations

from typing import Literal

Decision = Literal["match", "review", "no_match"]


def decide(score: float, threshold: float, review_margin: float) -> Decision:
    """``match`` at/above the threshold, ``review`` inside the margin below it."""
    if score >= threshold:
        return "match"
    if score >= threshold - review_margin:
        return "review"
    return "no_match"
