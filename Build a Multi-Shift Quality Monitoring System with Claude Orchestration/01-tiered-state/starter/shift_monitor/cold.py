"""Cold tier: monthly Markdown summaries derived deterministically from the warm tier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .warm import WarmStore


@dataclass
class ColdStore:
    store: WarmStore
    cold_dir: Path

    def write_monthly_summary(self, year: int, month: int) -> Path:
        # TODO: Produce a Markdown file at `self.cold_dir / "YYYY-MM.md"` with:
        #   - A heading `# YYYY-MM`
        month_key= f"{year:04d}-{month:02d}"
        self.cold_dir.mkdir(parents=True,exist_ok=True)
        total_defects = self.store.count_for_month(year, month)
        top_components=self.store.top_components_for_month(year,month)
        lines = [
        f"# {month_key}",
        "",
        f"Total defects: {total_defects}",
        "",
        "## Top components",
        ]

        # Add component counts
        for component, count in top_components[:3]:
            lines.append(f"- {component}: {count} defects")

        # Create output file path
        output_path = self.cold_dir / f"{month_key}.md"

        # Write Markdown file
        output_path.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

        return output_path