"""MedLens matched re-pooling of the 20 development topics."""

import argparse

from . import grade2, pilot2, publish2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = {
        "prepare": pilot2.prepare,
        "screen": pilot2.screen,
        "plans": pilot2.plans,
        "control": pilot2.control,
        "expand": pilot2.expand_pool,
        "grade": grade2.run,
        "inspect": publish2.inspect,
        "publish": publish2.publish,
        "check": lambda: publish2.publish(check=True),
    }
    cli.add_argument("stage", choices=sorted(stages))
    cli.add_argument("--online", action="store_true", help="Allow API requests for public materials")
    cli.add_argument("--rebuild", action="store_true", help="Allow replacing the frozen v2 snapshot")
    args = cli.parse_args()
    if args.stage in {"screen", "plans", "grade"} and not args.online:
        cli.error("Use --online for API")
    if (
        args.stage not in {"check", "inspect"}
        and (pilot2.ROOT / "manifest.json").exists()
        and not args.rebuild
    ):
        cli.error("Frozen v2. Archive before an intentional --rebuild.")
    stages[args.stage]()


if __name__ == "__main__":
    main()
