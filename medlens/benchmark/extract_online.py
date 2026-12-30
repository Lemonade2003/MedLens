"""API run limited to the six public examples. Each arm is cached separately."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from medlens.llm import MODEL
from medlens.loading.base import read_json, require
from medlens.qa.evidence import bind, generate, request_hash
from medlens.qa.extract import message

from .extract_run import GROUPS, SIX, WORK, context, frozen, inputs
from .files import save


def answer_file(q, arm):
    return WORK / "answers" / f"{q}_{arm}.json"


def verify_answer(ctx, row):
    require(row["model"] == MODEL and row["request_sha256"] == request_hash(ctx), "Stale generation")
    answer = bind(row["raw"], ctx)
    require(all(row[k] == v for k, v in answer.items()), "Changed citations")
    return row


def run():
    batch = frozen()
    questions = {q["id"]: q["question"] for q in inputs()["topics"]}

    def one(task):
        key, arm = task
        ctx = context(batch, key, arm)
        require(
            questions[key] == ctx["question"]
            and ctx["prompt"] == message(questions[key], ctx["sources"]),
            "Invalid prompt",
        )
        file = answer_file(key, arm)
        if not file.exists():
            try:
                result = generate(ctx)
            except RuntimeError:
                print(key, arm, "failed, retry separately", flush=True)
                return False
            save(file, verify_answer(ctx, result))
        row = verify_answer(ctx, read_json(file))
        print(key, arm, row["status"], len(row["claims"]), row["usage"], row["elapsed_s"], flush=True)
        return True

    with ThreadPoolExecutor(max_workers=3) as executor:
        done = list(executor.map(one, [(key, arm) for key in SIX for arm in GROUPS]))
    require(all(done), "Only validated results were retained. Some requests failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", required=True)
    parser.parse_args()
    run()
