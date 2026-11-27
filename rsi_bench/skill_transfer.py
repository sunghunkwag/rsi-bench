"""Fit the optional gated v4 learner and check transfer on an external fixture."""
import argparse
import json
from pathlib import Path


def evaluate_skill_transfer(case, budget=3000):
    """Fit with and without a skill library; score both on withheld answers."""
    from rsi_v4.solve_task import examples, predict

    checks = examples(case["holdout"])
    public = examples(case["examples"])
    public_inputs = {tuple(x) for x, _ in public}
    if any(tuple(x) in public_inputs for x, _ in checks):
        raise ValueError("holdout inputs must be distinct from the public examples")
    request = {"examples": public, "inputs": [x for x, _ in checks]}
    expected = [y for _, y in checks]
    results = {}
    for arm in ("reset", "learned"):
        if arm == "learned":
            request.update(training=case.get("training", []), validation=case.get("validation", []))
        result = predict(request, budget)
        outputs = result["outputs"]
        if outputs is not None and len(outputs) != len(checks):
            raise ValueError("prediction count differs from holdout size")
        passed = [False] * len(checks) if outputs is None else [
            observed == wanted for observed, wanted in zip(outputs, expected)
        ]
        results[arm] = dict(result, passed=passed, solved=all(passed))
    return {"budget_per_search": budget, "holdout_inputs": len(checks), "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--budget", type=int, default=3000)
    args = parser.parse_args()
    try:
        case = json.loads(args.case.read_text(encoding="utf-8-sig"))
        report = evaluate_skill_transfer(case, args.budget)
    except ModuleNotFoundError as error:
        if error.name != "rsi_v4":
            raise
        parser.error("add gated-self-improvement/src to PYTHONPATH (see README)")
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
