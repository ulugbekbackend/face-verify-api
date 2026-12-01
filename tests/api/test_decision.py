from __future__ import annotations

import pytest

from app.services.decision import decide


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.9, "match"),
        (0.5, "match"),  # exactly at the threshold
        (0.49, "review"),
        (0.43, "review"),  # exactly threshold - margin
        (0.42, "no_match"),
        (-1.0, "no_match"),
    ],
)
def test_decision_zones(score: float, expected: str) -> None:
    assert decide(score, threshold=0.5, review_margin=0.07) == expected
