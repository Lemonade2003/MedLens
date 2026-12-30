"""Shared file integrity checks and parent document contract."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
INPUT = DATA / "knowledge"
OUTPUT = DATA / "loaded"
NAMES = {
    "medlineplus": "MedlinePlus",
    "health3": "Health3",
    "china_pdf": "国内手册与标准",
    "china_web": "国内网页",
    "international_web": "国际机构网页",
    "ai_curated": "AI 整理稿",
}
DIMS = {"definition": "指标定义", "physiology": "生理意义", "purpose": "检测用途"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    return sha(path.read_bytes())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def require(cond, msg):
    if not cond:
        raise ValueError(str(msg))


def under(root, relative):
    p = (root / relative).resolve(strict=True)
    require(p.is_relative_to(root.resolve()) and p.is_file(), relative)
    return p


def clean(value):
    return re.sub(r"\s+", " ", value or "").strip()


class Inventory:
    """Only allow listed sources. Many Health3 logical records share one physical file."""

    def __init__(self, root=INPUT):
        self.root = Path(root).resolve()
        self.groups = defaultdict(list)
        self.hashes = {}
        self.pages = []
        self.issues = []
        self.seen = set()
        self.pdf_tables = []
        self.aux = {}
        for record in jsonl(self.root / "sources.jsonl"):
            group = record["collection"]
            name = record["path"]
            require(group in NAMES and group != "ai_curated" and name.startswith(group + "/raw/"), name)
            require(record["doc_id"] not in self.seen, record["doc_id"])
            self.seen.add(record["doc_id"])
            self.verify(name, record["original_sha256"])
            self.groups[group].append(record)
        for row in jsonl(self.root / "health3/manifest.jsonl"):
            self.verify("health3/" + row["path"], row["sha256"])

    def verify(self, name, digest):
        if name not in self.hashes:
            self.hashes[name] = checksum(under(self.root, name))
        require(self.hashes[name] == digest, "Source hash mismatch: " + name)

    def issue(self, ref, loc, reason):
        self.issues.append({"source": ref, "locator": loc, "reason": reason})


class SourceLoader(BaseLoader):
    def __init__(self, inv):
        self.inv = inv
        self.root = inv.root

    def document(self, record, key, body, *, heading, kind, locator, parser, flags=(), **metadata):
        body = body.strip()
        require(body and "\ufffd" not in body, (record["doc_id"], key, "empty or garbled text"))
        base = {
            k: record[k]
            for k in (
                "doc_id",
                "collection",
                "source",
                "organization",
                "title",
                "source_url",
                "language",
                "path",
                "original_sha256",
                "usage",
                "medical_review",
                "attribution",
                "page_updated",
                "publication",
            )
            if k in record
        }
        base.update(
            kind=kind,
            heading=clean(heading),
            locator=locator,
            parser=parser,
            review_flags=sorted(set(flags)),
            text_sha256=sha(body.encode()),
            is_translation=False,
            **metadata,
        )
        return Document(id=f"{record['doc_id']}:{key}", page_content=body, metadata=base)
