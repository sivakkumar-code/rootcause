"""The golden answers: what a correct investigation of each golden incident says and does.

Written by hand (scenarios/<name>/expected.json), because they are human judgement: the root cause, what must not
be blamed, which red herrings must be ruled out, which runbook applies, and the right rollback, or none.
"""

from importlib import resources

from pydantic import BaseModel, ConfigDict, Field


class ExpectedRollback(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service: str
    to_version: str


class GoldenAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    note: str = Field(min_length=10)  # the story, for people reading the results
    # every group must be mentioned (any one of its terms, ignoring case) in the root cause or summary
    root_cause_mentions: list[list[str]] = Field(min_length=1)
    must_not_blame: list[str]  # none of these may appear in the root cause
    red_herrings: list[list[str]]  # each (any one of its terms) must appear among the ruled-out suspects
    runbooks: list[str]  # must be among the runbooks the report lists
    rollback: ExpectedRollback | None  # the right rollback, or None when a rollback would be wrong


def golden_scenarios() -> list[str]:
    """The scenarios that have a golden answer."""
    root = resources.files("rootcause.scenarios")
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "expected.json").is_file())


def load_golden(scenario: str) -> GoldenAnswer:
    return GoldenAnswer.model_validate_json(
        (resources.files("rootcause.scenarios") / scenario / "expected.json").read_text()
    )
