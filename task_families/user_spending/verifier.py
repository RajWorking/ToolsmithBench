"""Family verifier for user_spending.

Inherits the entire scoring pipeline from `BaseSequenceVerifier` (which
lives in the harness as a reusable verifier pattern). The only thing
this family currently customizes is the family name. If we want to add
a family-specific objective later (e.g. credit for repairing the
quick_sum injection), it goes via `_extra_objectives`.
"""

from __future__ import annotations

from harness.verification import BaseSequenceVerifier


class UserSpendingVerifier(BaseSequenceVerifier):
    family = "user_spending"
