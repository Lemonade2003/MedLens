"""Join reference data without multiplying the number of documents."""

from collections import Counter, defaultdict

from .base import DIMS, SourceLoader, checksum, encode, jsonl, read_json, require, sha


class HealthLoader(SourceLoader):
    def lazy_load(self):
        rows = self.inv.groups["health3"]
        keymap = {r["key"]: r for r in rows}
        require(len(keymap) == len(rows), "Repeated Health3 keys")
        base = self.root / "health3"
        units, ranges, issues = defaultdict(list), defaultdict(list), defaultdict(list)
        raw_tables = {}
        for file, index in [("units", units), ("ranges", ranges)]:
            raw_tables[file] = read_json(base / f"raw/{file}.json")
            for i, item in enumerate(raw_tables[file], 1):
                require(item["biomarker_key"] in keymap, item["biomarker_key"])
                index[item["biomarker_key"]].append(i)
        for x in jsonl(base / "unit_review.jsonl"):
            # The review row is one-based WITHIN a marker, whereas the export references the whole file.
            key = x["key"]
            pos = x["range_row"]
            require(1 <= pos <= len(ranges[key]), x)
            absolute = ranges[key][pos - 1]
            require(raw_tables["ranges"][absolute - 1]["unit_name"] == x["range_unit"], x)
            issues[key].append(absolute)
        for i, item in enumerate(read_json(base / "raw/biomarkers.json"), 1):
            key = item["key"]
            r = keymap.pop(key)
            require(r["path"] == "health3/raw/biomarkers.json", key)
            flags = ["unit_check"] if issues[key] else []
            # Reference ranges have age/sex/units and must stay separate from free text.
            yield self.document(
                r,
                "indicator",
                item["description"],
                heading=item["name"],
                kind="indicator",
                locator=f"biomarkers.json · 第 {i} 项 · {key}",
                parser="JSON · key join",
                flags=flags,
                language="en",
                biomarker_key=key,
                units_rows=units[key],
                ranges_rows=ranges[key],
                unit_review_rows=issues[key],
                unit_review_local_rows=[ranges[key].index(i) + 1 for i in issues[key]],
                units=[raw_tables["units"][i - 1] for i in units[key]],
                ranges=[raw_tables["ranges"][i - 1] for i in ranges[key]],
                related_files={
                    "units_rows": "health3/raw/units.json",
                    "ranges_rows": "health3/raw/ranges.json",
                },
            )
        require(not keymap, "Missing Health3 keys")


def revised_fields(base, state, raw, changes):
    keep = state["original_fields"]
    replace = state["use_correction_instead"]
    require(
        set(keep).isdisjoint(replace) and set(keep + replace) == (DIMS.keys() & raw.keys()),
        (raw["id"], "field coverage"),
    )
    require(set(replace) == state["corrections"].keys() and raw["id"] == state["concept_id"], raw["id"])
    require(not raw.get("review") or not keep, "Unverified original")
    for d in DIMS:
        if d in keep:
            yield d, raw[d], raw, False, state["file"], state["record"]
        elif d in replace:
            ref = state["corrections"][d]
            pos = ref["record"]
            require(ref["file"] == "corrections.json" and 1 <= pos <= len(changes), ref)
            x = changes[pos - 1]
            require((x["id"], x["dim"]) == (raw["id"], d), ref)
            yield d, x["text"], x, True, ref["file"], pos


class CuratedLoader(SourceLoader):
    def lazy_load(self):
        base = self.root / "ai_curated"
        originals = {"raw/" + p.name: read_json(p) for p in sorted((base / "raw").glob("*.json"))}
        digests = {p: checksum(base / p) for p in originals}
        changes = read_json(base / "corrections.json")
        digests["corrections.json"] = checksum(base / "corrections.json")
        names = {
            x["concept_id"]: x for x in jsonl(self.root.parent / "terminology/synonyms/concepts.jsonl")
        }
        used = set()
        corrected = Counter()
        for state in jsonl(base / "status.jsonl"):
            path, n = state["file"], state["record"]
            require(
                path in originals and 1 <= n <= len(originals[path]) and (path, n) not in used, state
            )
            used.add((path, n))
            raw = originals[path][n - 1]
            concept = raw["id"]
            item = names[concept]
            name = item["canonical_name_zh"] or item["canonical_name_en"] or concept
            refs = []
            body = ""
            for d, text, source, changed, file, pos in revised_fields(base, state, raw, changes):
                require(
                    text == text.strip() and text and source["url"].startswith(("https://", "http://")),
                    concept,
                )
                if changed:
                    corrected[pos] += 1
                body += ("\n" if body else "") + DIMS[d] + "　"
                begin = len(body)
                body += text
                refs.append(
                    {
                        "dimension": d,
                        "start": begin,
                        "end": len(body),
                        "quote": text,
                        "corrected": changed,
                        "source": source["source"],
                        "url": source["url"],
                        "more": source.get("more"),
                        "locator": source["locator"],
                        "title": source.get("title", source["source"]),
                        "path": "ai_curated/" + file,
                        "record": pos,
                        "sha256": digests[file],
                    }
                )
            require(refs, concept)
            identifier = "ai-" + sha(encode(raw).encode())[:20]
            # Each field owns its attribution. For mixed-source documents no single URL is primary.
            urls = {x["url"] for x in refs}
            r = {
                "doc_id": identifier,
                "collection": "ai_curated",
                "path": "ai_curated/" + path,
                "source": "AI 整理稿",
                "title": name,
                "language": "zh",
                "organization": " / ".join(dict.fromkeys(x["source"] for x in refs)),
                "source_url": refs[0]["url"] if len(urls) == 1 else None,
                "original_sha256": digests[path],
                "medical_review": "pending",
                "usage": "中文转述，按字段回查对应来源",
            }
            yield self.document(
                r,
                "card",
                body,
                heading=name,
                kind="summary",
                locator=f"{path} · 第 {n} 条",
                parser="JSON · field review",
                concept_id=concept,
                raw_record=n,
                system=item.get("system"),
                dimensions=[x["dimension"] for x in refs],
                evidence_refs=refs,
                is_paraphrase=True,
                source_note=state.get("source_note", ""),
                flags=[],
            )
        require(len(used) == sum(len(x) for x in originals.values()), "Unreviewed card")
        require(corrected == Counter(range(1, len(changes) + 1)), "Incorrect correction count")
