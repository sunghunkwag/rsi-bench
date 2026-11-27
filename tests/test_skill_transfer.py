import json
from pathlib import Path

import pytest

from rsi_bench.skill_transfer import evaluate_skill_transfer


pytest.importorskip("rsi_v4", reason="requires the optional gated v4 source tree")


def test_learned_program_predicts_hidden_examples():
    path = Path(__file__).resolve().parents[1] / "examples" / "list_transfer_case.json"
    case = json.loads(path.read_text())
    result = evaluate_skill_transfer(case)["arms"]
    assert result["learned"]["passed"] == [True, True]
    assert result["learned"]["library"] == (("sort", "diff"),)
    assert not result["reset"]["solved"]
    case["holdout"][0][1] = [222]
    changed = evaluate_skill_transfer(case)["arms"]["learned"]
    assert changed["program"] == result["learned"]["program"]
    assert changed["passed"] == [False, True]
    assert not changed["solved"]


def test_holdout_inputs_must_be_new():
    with pytest.raises(ValueError, match="distinct"):
        evaluate_skill_transfer({"examples": [[[1], [2]]], "holdout": [[[1], [2]]]})
