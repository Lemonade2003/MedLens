"""Pilot stages. Keep frozen judgments usable without API credentials."""

import argparse

from .files import OUT

ONLINE = {"calibrate", "generate", "screen", "plans", "label", "audit"}


def main():
    p = argparse.ArgumentParser(description="MedLens retrieval pilot v1")
    p.add_argument(
        "stage", choices=sorted(ONLINE | {"select", "pool", "inspect", "finalize", "check", "preview"})
    )
    p.add_argument("--online", action="store_true", help="Allow API requests with public examples")
    p.add_argument(
        "--rebuild", action="store_true", help="Permit replacing files in the frozen pilot directory"
    )
    args = p.parse_args()
    s = args.stage
    if s in ONLINE and not args.online:
        p.error("API stage requires explicit --online")
    if (
        s not in {"check", "inspect", "preview"}
        and (OUT / "manifest.json").exists()
        and not args.rebuild
    ):
        p.error("Pilot already published. Use check, or archive this snapshot before using --rebuild.")
    if s in {"select", "plans", "pool", "screen"}:
        from . import selection

        getattr(selection, s)()
    elif s in {"label", "audit", "calibrate"}:
        from . import judging

        getattr(judging, s)()
    elif s == "generate":
        from .generation import generate

        generate()
    elif s == "preview":
        from .files import records

        for q in records("beir/queries.jsonl"):
            print(q["_id"], q["text"])
    else:
        from .release import build, inspect

        if s == "inspect":
            inspect()
        else:
            build(check=s == "check")


if __name__ == "__main__":
    main()
