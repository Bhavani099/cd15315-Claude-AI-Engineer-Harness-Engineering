"""Hot-state schema and atomic disk I/O."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

MAX_RECENT_HASHES = 20
HOT_STATE_BYTE_BUDGET = 5_120


class HotState(BaseModel):
    """In-context shift state. Kept under ~5 KB so it fits in every prompt."""

    model_config = ConfigDict(frozen=True)

    recent_defect_hashes: list[str] = Field(...,max_length=MAX_RECENT_HASHES)
    current_shift_summary: str = ""
    active_alerts: list[str] = Field(default_factory=list)
    threshold_statuses: dict[str, str] = Field(default_factory=dict)

    def to_json_bytes(self) -> bytes:
        """Serialize the model to UTF-8 JSON bytes."""

        return self.model_dump_json().encode("utf-8")

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> Self:
        """Deserialize JSON bytes into a HotState instance."""

        return cls.model_validate_json(payload)

    @classmethod
    def from_path(cls, path: Path) -> Self:
        """Load a HotState instance from a JSON file."""

        return cls.from_json_bytes(path.read_bytes())

    def write_atomic(self, path: Path) -> None:
        """Atomically write HotState to disk."""

        # Ensure the destination directory exists
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Serialize state
        payload = self.to_json_bytes()

        # Enforce byte budget
        if len(payload) > HOT_STATE_BYTE_BUDGET:
            raise ValueError(
                f"Hot state size {len(payload)} bytes exceeds "
                f"{HOT_STATE_BYTE_BUDGET}-byte budget"
            )

        # Create temporary file in the destination directory
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=".hot_state_",
                suffix=".tmp",
                delete=False,
            ) as temp_file:

                temp_path = Path(temp_file.name)

                # Write serialized state
                temp_file.write(payload)

                # Flush Python buffers
                temp_file.flush()

                # Flush operating system buffers
                os.fsync(temp_file.fileno())

            # Atomically replace destination
            os.replace(temp_path, path)

        finally:
            # Remove temporary file if an error occurred
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()