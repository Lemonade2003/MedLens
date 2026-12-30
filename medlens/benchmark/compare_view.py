"""Build the offline retrieval development set comparison from saved results."""

import json
from pathlib import Path


def render(folder: Path) -> None:
    """Embed the per-question results without requiring a server or a live index."""
    rows = json.loads((folder / "comparison.json").read_text(encoding="utf-8-sig"))["rows"]
    if not rows or len({row["qid"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty comparison with unique question IDs")
    for row in rows:
        probes = row["probes"]
        if len({probe["chunk_id"] for probe in probes}) != len(probes):
            raise ValueError(f"Duplicate probe for {row['qid']}")

    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # A literal </script> would end the data block, even with type="application/json".
    html = template.replace("@DATA@", payload.replace("<", r"\u003c"))
    (folder / "index.html").write_text(html, encoding="utf-8", newline="\n")
