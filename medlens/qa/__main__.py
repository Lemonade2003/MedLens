"""One public question online, or a local replay with no API traffic."""

import argparse
import sys

from openai import OpenAIError

from medlens.loading.base import encode, read_json

from .demo import ROOT, generate_samples, plans, retrieve
from .evidence import ask_evidence
from .generation import ask
from .publish import publish


def display(row):
    print(row["question"])
    print({"answered": "已作答", "partial": "部分有据", "insufficient": "证据不足"}[row["status"]])
    used = {}
    for claim in row["claims"]:
        print(claim["text"], " ".join(f"[{c['ref']}]" for c in claim["citations"]))
        for c in claim["citations"]:
            used.setdefault(c["ref"], []).append(c["quote"])
    if row["gap"]:
        print("本次资料未充分覆盖问题，请勿据此推断。")
        print("模型缺口说明（未核验）", row["gap"])
    for source in row["sources"]:
        spans = source.get("spans", [{"ref": source["ref"]}])
        for span in spans:
            ref = span["ref"]
            if ref not in used:
                continue
            print(f"\n[{ref}] {source['source']} · {source['title']} · {source['locator']}")
            for quote in dict.fromkeys(used[ref]):
                print("  “" + quote + "”")
            if "start" in span:
                print(
                    f"  Chunk 正文 [{span['start']}, {span['end']}) · 加载文本 [{span['loaded_start']}, {span['loaded_end']})"
                )
            print(source["id"], source["url"])
    print("\n供检验知识学习，不能代替个体诊疗。")


def main():
    cli = argparse.ArgumentParser(
        description="MedLens 检验知识问答。联网仅可使用公开问题，请使用可信的模型服务。"
    )
    cmds = cli.add_subparsers(dest="cmd", required=True)
    query = cmds.add_parser("ask", help="输入一个公开问题")
    query.add_argument("question")
    query.add_argument(
        "--compress", action="store_true", help="对长块做抽取式压缩，按本次证据编号还原引文"
    )
    query.add_argument(
        "--mmr-lambda", type=float, help="重排后用 MMR 选段，范围 0 到 1。省略时使用原始重排顺序。"
    )
    online = cmds.add_parser("demo", help="重放六题，复用已完成的查询解析和生成")
    show = cmds.add_parser("show", help="离线阅读一个样例")
    show.add_argument("id", type=str.upper)
    for sub in (query, online):
        sub.add_argument(
            "--online", action="store_true", required=True, help="允许向模型服务发送公开问题及证据"
        )
    for sub in (show, query):
        sub.add_argument("--json", action="store_true")
    cmds.add_parser("publish", help="离线构建页面")
    cmds.add_parser("check", help="离线复核引文、上下文和页面")
    args = cli.parse_args()
    if args.cmd in {"show", "ask"}:
        if args.cmd == "show":
            data = read_json(ROOT / "answers.json")
            row = next((q for q in data["examples"] if q["id"] == args.id), None)
            if row is None:
                cli.error("没有此题，请查看 " + str(ROOT / "index.html"))
        else:
            row = (ask_evidence if args.compress else ask)(args.question, mmr_lambda=args.mmr_lambda)
        if args.json:
            print(encode(row))
        else:
            display(row)
        return
    if args.cmd == "demo":
        plans()
        retrieve()
        generate_samples()
    publish(check=args.cmd == "check")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, OpenAIError) as exc:
        print(
            f"MedLens 操作未完成（{type(exc).__name__}）。请检查本地索引、问答文件或模型服务。未输出未经验证的回答。",
            file=sys.stderr,
        )
        sys.exit(1)
