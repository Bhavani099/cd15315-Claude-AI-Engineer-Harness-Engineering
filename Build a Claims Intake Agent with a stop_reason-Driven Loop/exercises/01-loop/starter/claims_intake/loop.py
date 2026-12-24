"""The agentic loop.

The defining contract:
- Control flow is driven by response.stop_reason.
- Loop continues iff stop_reason == "tool_use".
- Loop returns iff stop_reason == "end_turn".
- Any other stop_reason raises UnexpectedStopReason.

No string-membership tests against assistant text drive control flow.
No hardcoded iteration cap is used.

Budget is the safety mechanism and raises BudgetExceeded
when its configured limits are reached.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from claims_intake.budget import Budget
from claims_intake.tracer import Tracer


class UnexpectedStopReason(Exception):
    """Raised when the model returns an unsupported stop reason."""
    pass


ToolExecutor = Callable[[str, dict[str, Any]], str]


class MessagesClient(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


@dataclass
class FinalState:
    messages: list[dict[str, Any]]
    total_input_tokens: int
    total_output_tokens: int
    turn_count: int
    final_content: list[Any] = field(default_factory=list)


def run(
    *,
    client: Any,
    model: str,
    system: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    tool_executor: ToolExecutor,
    budget: Budget,
    tracer: Tracer,
    max_tokens: int = 4096,
) -> FinalState:
    """Run the agentic loop until stop_reason is end_turn."""

    working_messages = list(messages)

    turn = 0
    total_input = 0
    total_output = 0

    while True:
        turn += 1
        budget.check()
        t0 = time.monotonic()
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=working_messages,
        )
        latency_ms = (time.monotonic() - t0) * 1000.0

        input_tokens = int(response.usage.input_tokens)
        output_tokens = int(response.usage.output_tokens)
        total_input += input_tokens
        total_output += output_tokens
        budget.record_input_tokens(input_tokens)

        # Collect tool calls for tracing
        tool_calls = []

        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "input": dict(block.input),
                })

        # Write trace record
        record = {
            "turn": turn,
            "stop_reason": response.stop_reason,
            "tool_calls": tool_calls,
            "latency_ms": round(latency_ms, 1),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

        tracer.write(record)

        # Case 1: Model completed the response
        if response.stop_reason == "end_turn":
            working_messages.append({
                "role": "assistant",
                "content": response.content,
            })

            return FinalState(
                messages=working_messages,
                total_input_tokens=total_input,
                total_output_tokens=total_output,
                turn_count=turn,
                final_content=response.content,
            )

        # Case 2: Model requested tool execution
        elif response.stop_reason == "tool_use":
            working_messages.append({
                "role": "assistant",
                "content": response.content,
            })

            tool_results = []

            for block in response.content:
                if block.type == "tool_use":
                    result = tool_executor(
                        block.name,
                        dict(block.input),
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            # Add all tool results in one user message
            working_messages.append({
                "role": "user",
                "content": tool_results,
            })

            continue

        # Case 3: Unexpected stop reason
        else:
            raise UnexpectedStopReason(
                f"Turn {turn}: unexpected stop_reason "
                f"{response.stop_reason!r}"
            )