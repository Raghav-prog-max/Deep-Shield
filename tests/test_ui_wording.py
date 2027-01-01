"""Every value the engines can return needs plain words in frontend/lib/wording.ts."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from deep_shield.api.checks import CHECKS
from deep_shield.engines.deepfake.config import ALL_TASKS as M02_TASKS, SPECS
from deep_shield.engines.forensics.engine import ALL_TASKS as M04_TASKS
from deep_shield.engines.threat.detector import CLASS_NAMES
from deep_shield.engines.threat.engine import ALL_TASKS as M01_TASKS
from deep_shield.engines.video_events.engine import ALL_TASKS as M03_TASKS

ROOT = Path(__file__).resolve().parents[1]
WORDING = (ROOT / "frontend/lib/wording.ts").read_text(encoding="utf-8")


def _keys(name: str) -> set[str]:
    block = WORDING.split(f"export const {name}", 1)[1].split("\n};", 1)[0]
    return set(re.findall(r"^  (\w+):", block, re.M))


def _strings(node: ast.AST) -> set[str]:
    """Text a value can take. The condition of an if-expression is not one of its values."""
    if isinstance(node, ast.IfExp):
        return _strings(node.body) | _strings(node.orelse)
    return {node.value} if isinstance(node, ast.Constant) and isinstance(node.value, str) else set()


def _values_in_engine_code() -> set[str]:
    values: set[str] = set()
    for path in (ROOT / "deep_shield/engines").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.keyword) and node.arg == "classification":
                values |= _strings(node.value)
            elif isinstance(node, ast.Assign):
                target = node.targets[0]
                if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                    pairs = list(zip(target.elts, node.value.elts))
                else:
                    pairs = [(target, node.value)]
                for name, value in pairs:
                    if isinstance(name, ast.Name) and name.id == "classification":
                        values |= _strings(value)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "RuleEvent" and node.args:
                values |= _strings(node.args[0])
    return values


def test_every_result_has_wording():
    values = _values_in_engine_code()
    assert {"copy_move_candidate", "running_candidate", "zones_not_configured",
            "normal_kinematic_trajectory"} <= values            # the scan itself works
    values |= {verdict for spec in SPECS.values() for verdict in spec.verdicts}
    values |= {f"{label}_detected" for label in CLASS_NAMES.values()}
    assert values - _keys("RESULTS") == set()


def test_every_task_has_wording():
    assert {*M01_TASKS, *M02_TASKS, *M03_TASKS, *M04_TASKS} - _keys("TASKS") == set()


def test_every_check_can_be_chosen_by_name():
    block = WORDING.split("export const CHECKS", 1)[1]
    assert set(re.findall(r'\{ name: "(\w+)"', block)) == set(CHECKS)


def test_nothing_found_never_claims_the_file_is_genuine():
    for line in WORDING.splitlines():
        if "nothing(" in line and "genuine" in line:
            assert "does not prove" in line
