from functools import lru_cache
from pathlib import Path
import collections
import hashlib
import json
import re


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def items(checklist, metric):
    if metric == "IF":
        return [
            {"id": f"I{i}", "text": text} for (i, text) in enumerate(checklist["IF"], 1)
        ]
    return [
        {
            "id": f"A{int(p['person'].split()[-1])}.{i}",
            "person": p["person"],
            "text": text,
        }
        for p in checklist["Action"]
        for (i, text) in enumerate(p["actions"], 1)
    ]


def targets(item):
    references = set()
    for text in [
        item.get("person", ""),
        item["text"],
        *item.get("context_references", []),
    ]:
        for match in re.finditer(
            "@Image\\s+(\\d+)(?:\\s*(?:[-–—]|to|through)\\s*(?:@Image\\s+)?(\\d+))?",
            text,
        ):
            first = int(match[1])
            last = int(match[2]) if match[2] else first
            if first < 1 or last < first:
                raise ValueError("Invalid reference range")
            references.update(range(first, last + 1))
    return references


def parse_rating_json(raw):
    decoder = json.JSONDecoder()
    matches = {}
    for pos, c in enumerate(raw):
        if c != "{":
            continue
        try:
            (data, _) = decoder.raw_decode(raw[pos:])
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("ratings"), list):
            matches[json.dumps(data, sort_keys=True, ensure_ascii=False)] = data
    if len(matches) != 1:
        raise ValueError(
            "Return one unambiguous complete ratings JSON object, with no alternative answers"
        )
    return next(iter(matches.values()))


def validate_output(data, required, metric, evidence):
    if (
        not isinstance(data, dict)
        or set(data) != {"ratings"}
        or (not isinstance(data["ratings"], list))
    ):
        raise ValueError("Expected ratings list only")
    rows = data["ratings"]
    by = {i["id"]: i for i in required}
    if len(rows) != len(by) or {r.get("id") for r in rows} != set(by):
        raise ValueError("Return each supplied item ID exactly once")
    frames = {
        f["frame"]: {b["reference"] for b in f["boxes"]} for f in evidence["frames"]
    }
    for r in rows:
        if set(r) != {"id", "score", "observed", "missing", "evidence_frames"}:
            raise ValueError("Incorrect rating fields")
        s = r["score"]
        fs = r["evidence_frames"]
        if s is not None and (type(s) != int or s not in range(1, 6)):
            raise ValueError("Score must be an integer from 1 through 5, or null")
        if any(
            (
                not isinstance(r[k], str) or not r[k].strip()
                for k in ["observed", "missing"]
            )
        ):
            raise ValueError("Explain observed and missing")
        if (
            not isinstance(fs, list)
            or any((type(f) != int or f not in frames for f in fs))
            or len(fs) != len(set(fs))
        ):
            raise ValueError("Use unique supplied frame IDs")
        if s is not None:
            if not fs:
                raise ValueError("Numeric scores require frame evidence")
            if any(
                (not any((t in frames[f] for f in fs)) for t in targets(by[r["id"]]))
            ):
                raise ValueError(
                    "Cited frames do not establish required target bindings; inspect evidence and use null if unresolved"
                )
    return data


def aggregate(checklist, action, other):
    people = [p for p in checklist["Action"] if p["actions"]]
    weighted = (
        {
            f"A{int(p['person'].split()[-1])}.{i}": 1 / len(people) / len(p["actions"])
            for p in people
            for i in range(1, len(p["actions"]) + 1)
        }
        if people
        else {}
    )
    iw = {f"I{i}": 1 / len(checklist["IF"]) for i in range(1, len(checklist["IF"]) + 1)}
    result = {}
    for m, rows, weights in [
        ("Action", action["ratings"], weighted),
        ("IF", other["ratings"], iw),
    ]:
        if {r["id"] for r in rows} != set(weights):
            raise ValueError("Cannot aggregate incomplete item coverage")
        judged = [r for r in rows if r["score"] is not None]
        coverage = sum((weights[r["id"]] for r in judged))
        result[m] = {
            "score": (
                sum((weights[r["id"]] * r["score"] for r in judged)) / coverage
                if coverage
                else None
            ),
            "coverage": coverage,
            "judged_items": len(judged),
            "total_items": len(rows),
            "unknown_items": len(rows) - len(judged),
            "weights": weights,
        }
    return result


def guarded_batches(required, evidence, limit=4):
    visible = {
        box["reference"] for frame in evidence["frames"] for box in frame["boxes"]
    }
    people = collections.OrderedDict()
    for item in required:
        people.setdefault(item["person"], []).append(item)
    guarded = []
    for rows in people.values():
        for start in range(0, len(rows), limit):
            batch = rows[start : start + limit]
            missing = [sorted(targets(item) - visible) for item in batch]
            if all(missing):
                guarded.extend(zip(batch, missing))
    return guarded


def partitions(batches):
    n = len(batches)

    @lru_cache(None)
    def solve(start, count):
        if count == 0:
            return (0, ()) if start == n else None
        best = None
        for end in range(start + 1, n - count + 2):
            tail = solve(end, count - 1)
            if tail is None:
                continue
            cost = 0 if end == start + 1 else sum((len(b) for b in batches[start:end]))
            proposal = (cost + tail[0], (end,) + tail[1])
            if best is None or proposal < best:
                best = proposal
        return best

    out = {}
    for count in range(n + 1):
        solution = solve(0, count)
        if solution is None:
            continue
        (cost, ends) = solution
        (start, groups) = (0, [])
        for end in ends:
            groups.append([row for batch in batches[start:end] for row in batch])
            start = end
        out[count] = (cost, groups)
    return out


def plan_calls(checklist, evidence, limit=4, call_cap=7):
    action = items(checklist, "Action")
    guarded = {r["id"] for (r, refs) in guarded_batches(action, evidence, limit)}
    people = collections.OrderedDict()
    for row in action:
        people.setdefault(row["person"], []).append(row)
    original_action = [
        rows[i : i + limit]
        for rows in people.values()
        for i in range(0, len(rows), limit)
    ]
    kept_action = [
        batch
        for batch in original_action
        if not all((r["id"] in guarded for r in batch))
    ]
    other = items(checklist, "IF")
    original_if = [other[i : i + limit] for i in range(0, len(other), limit)]
    if len(kept_action) + len(original_if) <= call_cap:
        return {"Action": kept_action, "IF": original_if}
    (a_options, i_options) = (partitions(kept_action), partitions(original_if))
    best = None
    for na, (ca, ga) in a_options.items():
        for ni, (ci, gi) in i_options.items():
            if na + ni > call_cap:
                continue
            key = (ca + ci, ca, -(na + ni), na, ni)
            if best is None or key < best[0]:
                best = (key, {"Action": ga, "IF": gi})
    if best is None:
        raise ValueError("Call cap cannot accommodate both nonempty metrics")
    return best[1]
