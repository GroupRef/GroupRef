from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
from vlm.runner import client


def validate_graph(z, src):
    assert set(z) == {"Action", "Relations", "IF", "Review"}, "keys"
    expected = sorted(set(map(int, re.findall("@Image\\s*(\\d+)", src))))
    actual = []
    ids = set()
    for row in z["Action"]:
        n = int(re.fullmatch("@Image (\\d+)", row["person"]).group(1))
        actual.append(n)
        seen = set()
        for a in row["actions"]:
            assert (
                set(a) == {"id", "text", "evidence"}
                and a["evidence"]
                and (a["evidence"] in src)
            ), "action evidence"
            assert re.fullmatch(f"A{n}_[0-9]+", a["id"]) and a["id"] not in ids, "id"
            t = re.sub("\\W", "", a["text"].lower())
            assert t not in seen, "duplicate action"
            seen.add(t)
            ids.add(a["id"])
    assert actual == expected, ("actors", expected, actual)
    for rel in z["Relations"]:
        assert set(rel) == {"type", "groups", "evidence"} and rel["type"] in [
            "overlap",
            "before",
        ], "relation schema"
        groups = rel["groups"]
        flat = [a for g in groups for a in g]
        assert (
            len(groups) >= 2
            and all(groups)
            and (len(flat) == len(set(flat)))
            and (set(flat) <= ids)
        ), "relation groups"
        assert rel["evidence"] and rel["evidence"] in src, "relation evidence"
    for x in z["IF"] + z["Review"]:
        assert x["evidence"] and x["evidence"] in src, "other evidence"
    seen_if = set()
    for x in z["IF"]:
        assert set(x) == {"text", "evidence"}, "IF schema"
        t = re.sub("\\W", "", x["text"].lower())
        assert t not in seen_if, "duplicate IF"
        seen_if.add(t)
        assert not re.search(
            "\\b(face[s]?|facial)\\b.{0,50}\\b(visible|clear|identity|reference)\\b|\\b(no other|no additional|only the|exactly)\\b.{0,50}\\b(people|persons|bystanders|participants)\\b",
            x["text"],
            re.I,
        ), "excluded IF"
    seen_rel = set()
    for rel in z["Relations"]:
        g = tuple((tuple(sorted(x)) for x in rel["groups"]))
        g = tuple(sorted(g)) if rel["type"] == "overlap" else g
        key = (rel["type"], g)
        assert key not in seen_rel, "duplicate relation"
        seen_rel.add(key)
    return True


def add_coverage_review(z, src):
    z["Review"] = [
        x
        for x in z["Review"]
        if not x["reason"].startswith("Unlinked temporal wording:")
    ]
    covered = [x["evidence"] for x in z["Relations"] + z["Review"]]
    covered += [
        a["evidence"]
        for row in z["Action"]
        for a in row["actions"]
        if re.search(
            "\\b(while|simultaneously|at the same time|then|before|after)\\b",
            a["text"],
            re.I,
        )
    ]
    for m in re.finditer(
        "\\b(while|simultaneously|at the same time|then|before|after)\\b", src, re.I
    ):
        if any(
            (
                any(
                    (
                        v.start() <= m.start() < v.end()
                        for v in re.finditer(re.escape(e), src)
                    )
                )
                for e in covered
            )
        ):
            continue
        left = max(src.rfind(".", 0, m.start()), src.rfind("\n", 0, m.start())) + 1
        right = src.find(".", m.end())
        right = len(src) if right < 0 else right + 1
        evidence = src[left:right].strip()
        if evidence not in [x["evidence"] for x in z["Review"]]:
            z["Review"].append(
                {
                    "evidence": evidence,
                    "reason": "Unlinked temporal wording: may be backstory or an omitted relation. Do not invent actions or score this separately; inspect source scope.",
                }
            )
    return z


def convert(graph):
    actions = []
    idmap = {}
    lookup = {}
    for row in graph["Action"]:
        n = int(re.fullmatch("@Image (\\d+)", row["person"]).group(1))
        texts = []
        for i, item in enumerate(row["actions"], 1):
            newid = f"A{n}.{i}"
            idmap[item["id"]] = newid
            lookup[item["id"]] = {
                "id": newid,
                "person": row["person"],
                "text": item["text"],
            }
            texts.append(item["text"])
        actions.append({"person": row["person"], "actions": texts})
    converted = {"Action": actions, "IF": [x["text"] for x in graph["IF"]]}
    relations = []
    for rel in graph["Relations"]:
        groups = [[lookup[x] for x in g] for g in rel["groups"]]
        relations.append(
            {"type": rel["type"], "groups": groups, "evidence": rel["evidence"]}
        )
    return {
        "checklist": converted,
        "temporal_context": relations,
        "unresolved": graph["Review"],
        "id_map": idmap,
        "protocol": "groupref-checklist-v1_graph_adapter_v1",
    }


def validate(value, k):
    if (
        not isinstance(value, dict)
        or not {"Action", "IF"} <= set(value)
        or set(value)
        - {"Action", "IF", "temporal_context", "unresolved", "id_map", "protocol"}
    ):
        raise ValueError("Expected exactly Action and IF")
    if not isinstance(value["Action"], list) or not isinstance(value["IF"], list):
        raise ValueError("Both fields must be lists")
    ids = []
    for row in value["Action"]:
        if not isinstance(row, dict) or set(row) != {"person", "actions"}:
            raise ValueError("Invalid Action row")
        match = re.fullmatch("@Image (\\d+)", row["person"])
        if not match or not 1 <= int(match[1]) <= k:
            raise ValueError("Invalid person reference")
        ids.append(int(match[1]))
        if not isinstance(row["actions"], list) or not all(
            (isinstance(s, str) and s.strip() for s in row["actions"])
        ):
            raise ValueError("Invalid actions")
    if ids != sorted(set(ids)):
        raise ValueError("Repeated or unordered references")
    if not all((isinstance(s, str) and s.strip() for s in value["IF"])):
        raise ValueError("Invalid IF statements")
    return value


def generate(text, k, output):
    root = Path(__file__).resolve().parent
    prompt = (root / "checklist_prompt.txt").read_text()
    text = re.sub(
        "\\n\\s*Only the \\d+ people corresponding to the reference images appear in the scene\\.\\s*No additional people or bystanders are present\\.\\s*Keep the participants[’'] faces reasonably visible to the camera as they perform their actions\\.\\s*$",
        "",
        text,
        flags=re.I,
    ).rstrip()
    config = json.loads((root / "runner/config.json").read_text())
    client.configure(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (raw, _, _) = client.chat(
        config["model"],
        [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
        max_tokens=config["max_tokens"],
        record_dir=output / "request",
        response_format={"type": "json_object"},
    )
    graph = json.loads(raw)
    validate_graph(graph, text)
    add_coverage_review(graph, text)
    converted = convert(graph)
    value = converted["checklist"]
    value.update(
        {
            key: converted[key]
            for key in ("temporal_context", "unresolved", "id_map", "protocol")
        }
    )
    validate(value, k)
    (output / "checklist_graph.json").write_text(
        json.dumps(graph, indent=2, ensure_ascii=False)
    )
    (output / "checklist.json").write_text(
        json.dumps(value, indent=2, ensure_ascii=False)
    )
    (output / "PROVENANCE.json").write_text(
        json.dumps(
            {
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "input_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "k": k,
                "model": config["model"],
                "reasoning_effort": config["reasoning_effort"],
                "kind": "checklist_generation_not_video_assessment",
            },
            indent=2,
        )
    )
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    generate(a.text.read_text(), a.k, a.output)
