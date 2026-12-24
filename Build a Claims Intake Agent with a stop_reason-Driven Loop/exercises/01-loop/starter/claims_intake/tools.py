"""Tool schemas and dispatcher for the Claims Intake Agent.

Seven tools registered with Anthropic tool-use schemas.
Tool results are serialized JSON strings.
Errors are returned gracefully instead of being raised.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from claims_intake.session import ClaimSession


CLAIM_TYPES = ["property_damage", "theft", "liability", "auto"]
SEVERITIES = ["low", "medium", "high"]


# ============================================================
# TOOL SCHEMAS
# ============================================================

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_policy",
        "description": (
            "Look up an insurance policy early in the claims process "
            "to verify policy details and coverage."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "policy_id": {"type": "string"},
            },
            "required": ["policy_id"],
        },
    },
    {
        "name": "record_claim_fact",
        "description": (
            "Record one distinct claim fact such as incident date, "
            "location, or damaged property."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["field", "value"],
        },
    },
    {
        "name": "classify_claim",
        "description": (
            "Classify the claim exactly once using the available facts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "claim_type": {
                    "type": "string",
                    "enum": CLAIM_TYPES,
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
                "rationale": {"type": "string"},
            },
            "required": [
                "claim_type",
                "confidence",
                "rationale",
            ],
        },
    },
    {
        "name": "assess_severity",
        "description": (
            "Assess claim severity exactly once using damage, "
            "injury, and financial information."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "severity": {
                    "type": "string",
                    "enum": SEVERITIES,
                },
                "rationale": {"type": "string"},
            },
            "required": ["severity", "rationale"],
        },
    },
    {
        "name": "request_clarification",
        "description": (
            "Ask one clarification question when the claim type "
            "is genuinely ambiguous."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "ambiguity_between": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": CLAIM_TYPES,
                    },
                    "minItems": 2,
                },
            },
            "required": [
                "question",
                "ambiguity_between",
            ],
        },
    },
    {
        "name": "route_to_adjuster",
        "description": (
            "Route a classified and severity-assessed claim "
            "to the appropriate adjuster queue."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "queue": {
                    "type": "string",
                    "enum": CLAIM_TYPES,
                },
                "claim_summary": {"type": "string"},
            },
            "required": ["queue", "claim_summary"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": (
            "Escalate an ambiguous or unsafe claim to a human adjuster."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "structured_summary": {
                    "type": "object",
                    "properties": {
                        "policy_id": {"type": "string"},
                        "root_cause": {"type": "string"},
                        "candidate_claim_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": CLAIM_TYPES,
                            },
                        },
                        "case_facts": {"type": "object"},
                        "recommended_action": {"type": "string"},
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                    },
                    "required": [
                        "policy_id",
                        "root_cause",
                        "candidate_claim_types",
                        "case_facts",
                        "recommended_action",
                        "confidence",
                    ],
                },
            },
            "required": ["reason", "structured_summary"],
        },
    },
]


# ============================================================
# JSON RESPONSE HELPERS
# ============================================================

def _err(category: str, retryable: bool, message: str) -> str:
    return json.dumps({
        "is_error": True,
        "error_category": category,
        "is_retryable": retryable,
        "message": message,
    })


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps(payload)


# ============================================================
# TOOL IMPLEMENTATIONS
# ============================================================

def _t_lookup_policy(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    policy_id = inp.get("policy_id")

    if not isinstance(policy_id, str):
        return _err(
            "permanent",
            False,
            "policy_id must be a string",
        )

    policy = session.policies.get(policy_id)

    if policy is None:
        return _err(
            "permanent",
            False,
            f"Policy {policy_id} not found",
        )

    return _ok(policy)


def _t_record_claim_fact(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    field = inp.get("field")
    value = inp.get("value")

    if not isinstance(field, str):
        return _err(
            "permanent",
            False,
            "field must be a string",
        )

    if not isinstance(value, str):
        return _err(
            "permanent",
            False,
            "value must be a string",
        )

    session.case_facts[field] = value

    return _ok({
        "recorded": True,
        "field": field,
        "case_facts_count": len(session.case_facts),
    })


def _t_classify_claim(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    claim_type = inp.get("claim_type")
    confidence = inp.get("confidence")
    rationale = inp.get("rationale")

    if claim_type not in CLAIM_TYPES:
        return _err(
            "permanent",
            False,
            "Invalid claim_type",
        )

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        return _err(
            "permanent",
            False,
            "confidence must be between 0 and 1",
        )

    if not isinstance(rationale, str):
        return _err(
            "permanent",
            False,
            "rationale must be a string",
        )

    if session.classification is not None:
        return _err(
            "permanent",
            False,
            "classify_claim already called",
        )

    session.classification = {
        "claim_type": claim_type,
        "confidence": confidence,
        "rationale": rationale,
    }

    return _ok({
        "recorded": True,
        **session.classification,
    })


def _t_assess_severity(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    severity = inp.get("severity")
    rationale = inp.get("rationale")

    if severity not in SEVERITIES:
        return _err(
            "permanent",
            False,
            "Invalid severity",
        )

    if not isinstance(rationale, str):
        return _err(
            "permanent",
            False,
            "rationale must be a string",
        )

    if session.severity is not None:
        return _err(
            "permanent",
            False,
            "assess_severity already called",
        )

    session.severity = {
        "severity": severity,
        "rationale": rationale,
    }

    return _ok({
        "recorded": True,
        **session.severity,
    })


def _t_request_clarification(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    question = inp.get("question")
    ambiguity_between = inp.get("ambiguity_between")

    if not isinstance(question, str):
        return _err(
            "permanent",
            False,
            "question must be a string",
        )

    if (
        not isinstance(ambiguity_between, list)
        or len(ambiguity_between) < 2
        or any(
            not isinstance(item, str)
            for item in ambiguity_between
        )
    ):
        return _err(
            "permanent",
            False,
            "ambiguity_between must contain at least two strings",
        )

    session.clarifications_asked.append({
        "question": question,
        "ambiguity_between": ambiguity_between,
    })

    question_lower = question.lower()

    for key, reply in session.clarification_responses.items():
        if key.lower() in question_lower:
            return _ok({
                "claimant_reply": reply,
            })

    return _ok({
        "claimant_reply": "NO_RESPONSE",
    })


def _t_route_to_adjuster(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    if session.terminal_called:
        return _err(
            "permanent",
            False,
            "Terminal tool already called",
        )

    queue = inp.get("queue")
    claim_summary = inp.get("claim_summary")

    if queue not in CLAIM_TYPES:
        return _err(
            "permanent",
            False,
            "Invalid adjuster queue",
        )

    if not isinstance(claim_summary, str):
        return _err(
            "permanent",
            False,
            "claim_summary must be a string",
        )

    if session.classification is None:
        return _err(
            "permanent",
            False,
            "classify_claim must be called before routing",
        )

    if session.severity is None:
        return _err(
            "permanent",
            False,
            "assess_severity must be called before routing",
        )

    classification = session.classification
    severity = session.severity

    if queue != classification["claim_type"]:
        return _err(
            "permanent",
            False,
            "queue must match the classified claim type",
        )

    record = {
        "claim_id": session.claim_id,
        "policy_id": session.policy_id,
        "claim_type": classification["claim_type"],
        "severity": severity["severity"],
        "confidence": classification["confidence"],
        "rationale": classification["rationale"],
        "claim_summary": claim_summary,
        "case_facts": dict(session.case_facts),
    }

    queue_file = (
        session.run_dir
        / "queues"
        / f"{queue}.jsonl"
    )

    _append_jsonl(queue_file, record)

    # Update session state.
    # terminal_called and outcome are computed properties.
    session.routing = record

    return _ok({
        "routed": True,
        "queue": queue,
    })


def _t_escalate_to_human(
    session: ClaimSession,
    inp: dict[str, Any],
) -> str:

    if session.terminal_called:
        return _err(
            "permanent",
            False,
            "Terminal tool already called",
        )

    reason = inp.get("reason")
    summary = inp.get("structured_summary")

    if not isinstance(reason, str):
        return _err(
            "permanent",
            False,
            "reason must be a string",
        )

    if not isinstance(summary, dict):
        return _err(
            "permanent",
            False,
            "structured_summary must be an object",
        )

    required_fields = [
        "policy_id",
        "root_cause",
        "candidate_claim_types",
        "case_facts",
        "recommended_action",
        "confidence",
    ]

    missing = [
        field
        for field in required_fields
        if field not in summary
    ]

    if missing:
        return _err(
            "permanent",
            False,
            f"Missing required fields: {', '.join(missing)}",
        )

    record = {
        "claim_id": session.claim_id,
        "policy_id": session.policy_id,
        "reason": reason,
        **summary,
        "case_facts_at_escalation": dict(session.case_facts),
    }

    escalation_file = session.run_dir / "escalations.jsonl"

    _append_jsonl(escalation_file, record)

    # Update session state.
    # terminal_called and outcome are computed properties.
    session.escalation = record

    return _ok({
        "escalated": True,
    })


# ============================================================
# DISPATCHER
# ============================================================

_DISPATCH = {
    "lookup_policy": _t_lookup_policy,
    "record_claim_fact": _t_record_claim_fact,
    "classify_claim": _t_classify_claim,
    "assess_severity": _t_assess_severity,
    "request_clarification": _t_request_clarification,
    "route_to_adjuster": _t_route_to_adjuster,
    "escalate_to_human": _t_escalate_to_human,
}


Executor = Callable[[str, dict[str, Any]], str]


def make_executor(session: ClaimSession) -> Executor:
    """Return a tool executor bound to the current session."""

    def execute(
        name: str,
        tool_input: dict[str, Any],
    ) -> str:

        handler = _DISPATCH.get(name)

        if handler is None:
            return _err(
                "permanent",
                False,
                f"unknown tool: {name}",
            )

        try:
            return handler(session, tool_input)

        except Exception as exc:
            return _err(
                "transient",
                True,
                f"{type(exc).__name__}: {exc}",
            )

    return execute


# ============================================================
# JSONL FILE WRITER
# ============================================================

def _append_jsonl(
    path: Path,
    record: dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as fh:
        fh.write(
            json.dumps(
                record,
                ensure_ascii=False,
            ) + "\n"
        )