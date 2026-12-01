from pathlib import Path
import base64
import collections
import copy
import hashlib
import importlib.util
import json
import re
import socket
import sys
import time
import urllib.error

ROOT = Path(__file__).resolve().parent
BATCH = ROOT.parent
from vlm.runner.protocol import items
from vlm.runner.protocol import targets
from vlm.runner.protocol import validate_output
from vlm.runner.protocol import aggregate
from vlm.runner.protocol import guarded_batches
from vlm.runner.protocol import plan_calls

spec = importlib.util.spec_from_file_location(
    "structured_transport", ROOT / "client.py"
)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def configure():
    config = read(ROOT / "config.json")
    client.configure(config)
    return config


def schema(required):
    row = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string", "enum": [r["id"] for r in required]},
            "score": {"type": ["integer", "null"], "enum": [1, 2, 3, 4, 5, None]},
            "observed": {"type": "string"},
            "missing": {"type": "string"},
            "evidence_frames": {
                "type": "array",
                "items": {"type": "integer", "enum": list(range(16))},
            },
        },
        "required": ["id", "score", "observed", "missing", "evidence_frames"],
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "checklist_ratings",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"ratings": {"type": "array", "items": row}},
                "required": ["ratings"],
            },
        },
    }


def candidate_rows(raw):
    decoder = json.JSONDecoder()
    documents = {}
    for position, char in enumerate(raw):
        if char != "{":
            continue
        try:
            (value, _) = decoder.raw_decode(raw[position:])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("ratings"), list):
            documents[json.dumps(value, sort_keys=True, ensure_ascii=False)] = value
    rows = []
    if documents:
        for document in documents.values():
            counts = collections.Counter(
                (str(r.get("id")) for r in document["ratings"] if isinstance(r, dict))
            )
            for row in document["ratings"]:
                if isinstance(row, dict):
                    rows.append((row, counts[str(row.get("id"))] > 1))
    else:
        for match in re.finditer('"ratings"\\s*:\\s*\\[', raw):
            position = match.end()
            partial = []
            while position < len(raw):
                while position < len(raw) and raw[position] in " \t\r\n,":
                    position += 1
                try:
                    (value, end) = decoder.raw_decode(raw, position)
                except ValueError:
                    break
                if not isinstance(value, dict):
                    break
                partial.append(value)
                position = end
            counts = collections.Counter((str(r.get("id")) for r in partial))
            rows += [(r, counts[str(r.get("id"))] > 1) for r in partial]
    candidates = collections.defaultdict(dict)
    duplicates = set()
    for row, duplicate in rows:
        item_id = row.get("id")
        if not isinstance(item_id, str):
            continue
        candidates[item_id][json.dumps(row, sort_keys=True, ensure_ascii=False)] = row
        if duplicate:
            duplicates.add(item_id)
    return (candidates, duplicates)


def validate_row(row, item, metric, evidence, policy="strict"):
    request = item
    if (
        policy == "actor_failure_pilot"
        and metric == "Action"
        and (row.get("score") == 1)
    ):
        request = {**item, "text": ""}
    validate_output({"ratings": [row]}, [request], metric, evidence)


def accept_rows(raw, required, metric, evidence, accepted, source, policy="strict"):
    (candidates, duplicates) = candidate_rows(raw)
    problems = {}
    for item in required:
        item_id = item["id"]
        if item_id in accepted:
            continue
        alternatives = candidates.get(item_id, {})
        if item_id in duplicates or len(alternatives) != 1:
            problems[item_id] = (
                "Missing item, repeated ID, or conflicting candidate answers"
            )
            continue
        row = next(iter(alternatives.values()))
        try:
            validate_row(row, item, metric, evidence, policy)
        except (ValueError, TypeError, KeyError) as error:
            references = targets(item)
            problems[item_id] = {
                "error": str(error),
                "required_references": sorted(references),
                "available_binding_frames": {
                    str(ref): [
                        f["frame"]
                        for f in evidence["frames"]
                        if any((b["reference"] == ref for b in f["boxes"]))
                    ]
                    for ref in sorted(references)
                },
            }
            continue
        accepted[item_id] = {
            "rating": row,
            "status": "unjudgeable" if row["score"] is None else "rated",
            "source": copy.deepcopy(source),
        }
    return problems


def request_messages(required, context, metric, evidence, problems, policy):
    parts = []
    for frame in evidence["frames"]:
        frame_bytes = Path(frame["path"]).read_bytes()
        assert hashlib.sha256(frame_bytes).hexdigest() == frame["sent_sha256"]
        parts += [
            {
                "type": "text",
                "text": f"TIMELINE frame {frame['frame']}, time {frame['seconds']:.4f}s. Full frame with reference-bound boxes.",
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,"
                    + base64.b64encode(frame_bytes).decode()
                },
            },
        ]
    availability = [
        {
            "person": f"@Image {i}",
            "label": f"R{i}",
            "visible_frames": [
                f["frame"]
                for f in evidence["frames"]
                if any((b["reference"] == i for b in f["boxes"]))
            ],
        }
        for i in range(1, evidence["k"] + 1)
    ]
    payload = {
        "metric": metric,
        "items": required,
        "context_items": context,
        "frame_ids": [f["frame"] for f in evidence["frames"]],
        "binding_availability": availability,
        "validation_feedback": {
            i["id"]: problems[i["id"]] for i in required if i["id"] in problems
        },
    }
    parts.append({"type": "text", "text": json.dumps(payload, ensure_ascii=False)})
    prompt = (
        ROOT / ("action_prompt.txt" if metric == "Action" else "if_prompt.txt")
    ).read_text()
    prompt += "\nRate only payload.items. context_items are background. Return only schema JSON, with one short sentence each for observed and missing.\n"
    if policy == "actor_failure_pilot":
        prompt += "Diagnostic binding-policy exception: for Action score 1 only, an unresolved interaction recipient does not prevent a failure judgment if the identified actor and relevant behavior are adequately visible and independently contradict the requested action. State the concrete actor-only contradiction. Mere non-observation, a missed transition or uncertainty is not a contradiction and still requires null. Scores 2 through 5 and IF retain all original binding requirements.\n"
    return (
        [{"role": "system", "content": prompt}, {"role": "user", "content": parts}],
        payload,
    )


def request_with_retry(messages, required, destination, config):
    failures = []
    for attempt in range(1, config["transport_attempts"] + 1):
        call = destination / f"transport_{attempt}"
        if (call / "http_1_response.json").exists():
            data = read(call / "http_1_response.json")
            raw = data["choices"][0]["message"].get("content", "")
            if isinstance(raw, str) and raw:
                return (raw, call)
        if (call / "http_1_request.json").exists():
            failures.append(
                {"attempt": attempt, "kind": "previous_failed_or_interrupted_attempt"}
            )
            continue
        try:
            (raw, _, _) = client.chat(
                config["model"],
                messages,
                temperature=0,
                max_tokens=config["max_tokens"],
                record_dir=call,
                response_format=schema(required),
            )
            (call / "response.txt").write_text(raw)
            return (raw, call)
        except (
            client.APIError,
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
        ) as error:
            retryable = getattr(error, "retryable", True)
            failures.append(
                {
                    "attempt": attempt,
                    "kind": type(error).__name__,
                    "retryable": retryable,
                }
            )
            write(call / "failure.json", failures[-1])
            if not retryable:
                break
            if attempt < config["transport_attempts"]:
                time.sleep(2**attempt)
    write(destination / "transport_failure.json", failures)
    raise RuntimeError("Transport did not return a usable response; no score inferred")
