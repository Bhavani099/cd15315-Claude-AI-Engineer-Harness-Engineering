"""Anti-pattern audit.

Verifies through static AST analysis that the agentic loop:

1. Does not use string-membership tests against assistant text.
2. Does not use hardcoded integer iteration limits.
3. Uses stop_reason to control loop termination.
4. Does not branch on claim_type equality outside exempt files.
"""

from __future__ import annotations

import ast
from pathlib import Path


PKG = Path(__file__).resolve().parents[1] / "claims_intake"
LOOP_PY = PKG / "loop.py"


def _parse(path: Path) -> ast.Module:
    """Parse a Python file into an AST."""
    return ast.parse(
        path.read_text(encoding="utf-8"),
        filename=str(path),
    )


# ============================================================
# TEST 1: NO STRING MEMBERSHIP AGAINST ASSISTANT TEXT
# ============================================================

def test_no_string_membership_against_text_in_loop() -> None:
    """Reject string-literal membership tests in loop.py."""

    tree = _parse(LOOP_PY)
    offenders = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Compare):
            continue

        has_in_operator = any(
            isinstance(op, ast.In)
            for op in node.ops
        )

        left_is_string = (
            isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
        )

        if has_in_operator and left_is_string:
            offenders.append(ast.unparse(node))

    assert not offenders, (
        "String-membership checks must not control the agentic loop. "
        f"Offending expressions: {offenders}"
    )


# ============================================================
# TEST 2: NO HARDCODED ITERATION LIMIT
# ============================================================

def test_no_integer_literal_iteration_cap_in_loop() -> None:
    """Reject hardcoded iteration caps in loop.py."""

    tree = _parse(LOOP_PY)
    offenders = []

    for node in ast.walk(tree):

        # Detect for ... in range(integer_literal)
        if isinstance(node, ast.For):

            iterator = node.iter

            if (
                isinstance(iterator, ast.Call)
                and isinstance(iterator.func, ast.Name)
                and iterator.func.id == "range"
            ):

                has_integer_literal = any(
                    isinstance(arg, ast.Constant)
                    and type(arg.value) is int
                    for arg in iterator.args
                )

                if has_integer_literal:
                    offenders.append(ast.unparse(node))

        # Detect while variable < integer_literal
        if isinstance(node, ast.While):

            condition = node.test

            if isinstance(condition, ast.Compare):

                has_integer_literal = any(
                    isinstance(comp, ast.Constant)
                    and type(comp.value) is int
                    for comp in condition.comparators
                )

                if has_integer_literal:
                    offenders.append(ast.unparse(condition))

    assert not offenders, (
        "Hardcoded iteration limits are not allowed. "
        "Use a Budget instead. "
        f"Offending expressions: {offenders}"
    )


# ============================================================
# TEST 3: STOP_REASON CONTROLS LOOP TERMINATION
# ============================================================

def test_stop_reason_is_loop_control() -> None:
    """Verify stop_reason participates in loop termination."""

    tree = _parse(LOOP_PY)

    has_stop_reason = any(
        (
            isinstance(node, ast.Attribute)
            and node.attr == "stop_reason"
        )
        or (
            isinstance(node, ast.Name)
            and node.id == "stop_reason"
        )
        for node in ast.walk(tree)
    )

    assert has_stop_reason, (
        "loop.py must reference stop_reason."
    )

    loop_controls_exit = False

    for node in ast.walk(tree):

        if not isinstance(node, ast.While):
            continue

        body_source = "\n".join(
            ast.unparse(statement)
            for statement in node.body
        )

        has_stop_reason_in_body = (
            "stop_reason" in body_source
        )

        has_exit = (
            "return" in body_source
            or "raise" in body_source
        )

        if has_stop_reason_in_body and has_exit:
            loop_controls_exit = True
            break

    assert loop_controls_exit, (
        "At least one while loop must use stop_reason "
        "and exit using return or raise."
    )


# ============================================================
# TEST 4: NO CLAIM_TYPE EQUALITY BRANCHING
# ============================================================

def test_no_claim_type_equality_branching_in_package() -> None:
    """Reject claim_type equality branching outside exempt files."""

    offenders = []

    excluded_files = {
        "tools.py",
        "pricing.py",
        "__init__.py",
    }

    for path in PKG.rglob("*.py"):

        if path.name in excluded_files:
            continue

        tree = _parse(path)

        for node in ast.walk(tree):

            if not isinstance(node, ast.Compare):
                continue

            has_equality = any(
                isinstance(op, ast.Eq)
                for op in node.ops
            )

            if not has_equality:
                continue

            left_is_claim_type = (
                isinstance(node.left, ast.Name)
                and node.left.id == "claim_type"
            ) or (
                isinstance(node.left, ast.Attribute)
                and node.left.attr == "claim_type"
            )

            if not left_is_claim_type:
                continue

            compares_to_string = any(
                isinstance(comp, ast.Constant)
                and isinstance(comp.value, str)
                for comp in node.comparators
            )

            if compares_to_string:
                offenders.append(
                    f"{path.name}:{node.lineno}: "
                    f"{ast.unparse(node)}"
                )

    assert not offenders, (
        "Claim-type decisions must be made by the model "
        "through tool calls, not Python equality branches. "
        f"Offending expressions: {offenders}"
    )