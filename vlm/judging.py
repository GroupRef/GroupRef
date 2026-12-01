from pathlib import Path
import argparse
import json
import sys
import time
from vlm.runner import engine
from vlm.runner.engine import read
from vlm.runner.engine import write
from vlm.runner.engine import sha
from vlm.runner.protocol import guarded_batches

ROOT = Path(__file__).resolve().parent


def score_once(prepared, metric, destination, client=None):
    client = client or engine.client
    (prepared, destination) = (Path(prepared), Path(destination))
    (evidence, checklist) = (
        read(prepared / "evidence.json"),
        read(prepared / "checklist.json"),
    )
    required = engine.items(checklist, metric)
    config = read(ROOT / "runner/config.json")
    protocol = {
        "metric": metric,
        "required_ids": [r["id"] for r in required],
        "evidence_sha256": sha(prepared / "evidence.json"),
        "checklist_sha256": sha(prepared / "checklist.json"),
        "once_sha256": sha(__file__),
        "engine_sha256": sha(engine.__file__),
        "config_sha256": sha(ROOT / "runner/config.json"),
        "rubric_sha256": sha(
            ROOT
            / "runner"
            / ("action_prompt.txt" if metric == "Action" else "if_prompt.txt")
        ),
        "maximum_http_attempts": 1,
        "binding_guard": "unchanged_v5_whole_original_groups",
    }
    if (destination / "protocol.json").exists():
        assert read(destination / "protocol.json") == protocol, "Protocol changed"
    else:
        write(destination / "protocol.json", protocol)
    accepted = {}
    if metric == "Action":
        for item, missing_refs in guarded_batches(
            required, evidence, config["max_items_per_request"]
        ):
            row = {
                "id": item["id"],
                "score": None,
                "observed": "No reference-bound box for "
                + ", ".join(("R" + str(r) for r in missing_refs))
                + " occurs in the supplied frame metadata.",
                "missing": "Required identity binding is unresolved; this does not establish that the person is absent.",
                "evidence_frames": [],
            }
            engine.validate_row(row, item, metric, evidence)
            accepted[item["id"]] = {
                "rating": row,
                "status": "unjudgeable",
                "source": {
                    "type": "deterministic_binding_guard",
                    "missing_references": missing_refs,
                    "rule_sha256": sha(ROOT / "runner/protocol.py"),
                    "vlm_call": False,
                },
            }
    pending = [r for r in required if r["id"] not in accepted]
    call = destination / "request"
    (errors, transport_error) = ({}, None)
    if pending:
        raw = None
        response = call / "http_1_response.json"
        if response.exists():
            body = read(response)
            try:
                raw = body["choices"][0]["message"]["content"]
                assert isinstance(raw, str) and raw
            except (KeyError, IndexError, AssertionError):
                transport_error = "Recorded response has no usable content"
        elif (call / "reserved.json").exists() or (
            call / "http_1_request.json"
        ).exists():
            transport_error = "Previously reserved or failed attempt; strict one-call policy forbids retry"
        else:
            (messages, payload) = engine.request_messages(
                pending, required, metric, evidence, {}, "strict"
            )
            write(call / "payload.json", payload)
            write(call / "reserved.json", {"time": time.time(), "maximum_attempts": 1})
            try:
                (raw, _, _) = client.chat(
                    config["model"],
                    messages,
                    temperature=0,
                    max_tokens=config["max_tokens"],
                    record_dir=call,
                    response_format=engine.schema(pending),
                )
                (call / "response.txt").write_text(raw)
            except Exception as error:
                transport_error = type(error).__name__ + ": " + str(error)[:300]
                write(call / "failure.json", {"error": transport_error})
        if raw is not None:
            errors = engine.accept_rows(
                raw,
                pending,
                metric,
                evidence,
                accepted,
                {
                    "type": "single_http_response",
                    "path": str(response),
                    "sha256": sha(response),
                },
            )
    missing = [r["id"] for r in required if r["id"] not in accepted]
    status = {
        "status": "technical_failure" if missing else "complete",
        "technical_error_ids": missing,
        "validation_errors": errors,
        "transport_error": transport_error,
        "total_items": len(required),
        "guarded_items": len(required) - len(pending),
        "http_attempts": int((call / "http_1_request.json").exists()),
        "reserved_attempts": int((call / "reserved.json").exists()),
    }
    write(destination / "items.json", {"accepted": accepted, "problems": errors})
    write(destination / "status.json", status)
    if missing:
        return None
    output = {"ratings": [accepted[r["id"]]["rating"] for r in required]}
    engine.validate_output(output, required, metric, evidence)
    write(destination / "output.json", output)
    return output


def aggregate_metric(checklist, metric, output):

    def unknown(m):
        return {
            "ratings": [
                {"id": r["id"], "score": None} for r in engine.items(checklist, m)
            ]
        }

    action = output if metric == "Action" else unknown("Action")
    other = output if metric == "IF" else unknown("IF")
    return engine.aggregate(checklist, action, other)[metric]


def build(prepared):
    prepared = Path(prepared)
    (ev, check) = (read(prepared / "evidence.json"), read(prepared / "checklist.json"))
    required = {m: engine.items(check, m) for m in ["Action", "IF"]}
    relations = check.get("temporal_context", [])
    byid = {item["id"]: item for item in required["Action"]}
    for relation in relations:
        members = [entry for group in relation["groups"] for entry in group]
        people = sorted({entry["person"] for entry in members})
        for entry in members:
            if entry["id"] in byid:
                item = byid[entry["id"]]
                item["context_references"] = sorted(
                    set(item.get("context_references", [])) | set(people)
                )
    accepted = {m: {} for m in required}
    config = read(ROOT / "runner/config.json")
    for item, missing in guarded_batches(
        required["Action"], ev, config["max_items_per_request"]
    ):
        row = {
            "id": item["id"],
            "score": None,
            "observed": "No reference-bound box for "
            + ", ".join(("R" + str(r) for r in missing))
            + " occurs in the supplied frame metadata.",
            "missing": "Required identity binding is unresolved; this does not establish that the person is absent.",
            "evidence_frames": [],
        }
        engine.validate_row(row, item, "Action", ev)
        accepted["Action"][item["id"]] = {
            "rating": row,
            "status": "unjudgeable",
            "source": {
                "type": "deterministic_binding_guard",
                "missing_references": missing,
                "vlm_call": False,
            },
        }
    available = {b["reference"] for f in ev["frames"] for b in f["boxes"]}
    for item in required["IF"]:
        missing = sorted(engine.targets(item) - available)
        if not missing:
            continue
        row = {
            "id": item["id"],
            "score": None,
            "observed": "No reference-bound box for "
            + ", ".join(("R" + str(r) for r in missing))
            + " occurs in the supplied frame metadata.",
            "missing": "The named spatial relation cannot be assigned to all required identities; an unbound person is not assumed absent.",
            "evidence_frames": [],
        }
        engine.validate_row(row, item, "IF", ev)
        accepted["IF"][item["id"]] = {
            "rating": row,
            "status": "unjudgeable",
            "source": {
                "type": "deterministic_IF_binding_guard",
                "missing_references": missing,
                "vlm_call": False,
            },
        }
    pending = {
        m: [r for r in required[m] if r["id"] not in accepted[m]] for m in required
    }
    (messages, action) = engine.request_messages(
        pending["Action"], required["Action"], "Action", ev, {}, "strict"
    )
    other = {
        **action,
        "metric": "IF",
        "items": pending["IF"],
        "context_items": required["IF"],
    }
    payload = {
        "metric": "Action+IF",
        "Action": action,
        "IF": other,
        "temporal_context": check.get("temporal_context", []),
        "unresolved_source_constraints": check.get("unresolved", []),
    }
    messages = [
        {"role": "system", "content": (ROOT / "combined_prompt.txt").read_text()},
        {
            "role": "user",
            "content": messages[1]["content"][:-1]
            + [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        },
    ]
    return (ev, check, required, pending, accepted, messages, payload)


def score_joint(prepared, destination, client=None):
    client = client or engine.client
    (prepared, destination) = (Path(prepared), Path(destination))
    config = read(ROOT / "runner/config.json")
    (ev, check, required, pending, accepted, messages, payload) = build(prepared)
    protocol = {
        "mode": "Action_IF_single_HTTP",
        "maximum_http_attempts": 1,
        "evidence_sha256": sha(prepared / "evidence.json"),
        "checklist_sha256": sha(prepared / "checklist.json"),
        "code_sha256": sha(__file__),
        "prompt_sha256": sha(ROOT / "combined_prompt.txt"),
        "config_sha256": sha(ROOT / "runner/config.json"),
        "guard_sha256": sha(ROOT / "runner/protocol.py"),
        "engine_sha256": sha(engine.__file__),
        "required_ids": {m: [i["id"] for i in required[m]] for m in required},
    }
    if (destination / "joint_protocol.json").exists():
        assert read(destination / "joint_protocol.json") == protocol, "Protocol changed"
    else:
        write(destination / "joint_protocol.json", protocol)
    call = destination / "Combined/request"
    raw = None
    transport_error = None
    all_pending = pending["Action"] + pending["IF"]
    if all_pending:
        if (call / "http_1_response.json").exists():
            try:
                raw = read(call / "http_1_response.json")["choices"][0]["message"][
                    "content"
                ]
                assert isinstance(raw, str) and raw
            except (ValueError, KeyError, IndexError, AssertionError):
                transport_error = "Recorded response has no usable content"
        elif (call / "reserved.json").exists() or (
            call / "http_1_request.json"
        ).exists():
            transport_error = "Previously reserved or failed attempt; strict one-call policy forbids retry"
        else:
            call.mkdir(parents=True, exist_ok=True)
            try:
                with (call / "reserved.json").open("x") as reservation:
                    json.dump({"time": time.time(), "maximum_attempts": 1}, reservation)
            except FileExistsError:
                transport_error = (
                    "Another process reserved the single HTTP attempt; no request sent"
                )
            else:
                write(call / "payload.json", payload)
                try:
                    (raw, _, _) = client.chat(
                        config["model"],
                        messages,
                        temperature=0,
                        max_tokens=config["max_tokens"],
                        record_dir=call,
                        response_format=engine.schema(all_pending),
                    )
                    (call / "response.txt").write_text(raw)
                except Exception as error:
                    transport_error = type(error).__name__ + ": " + str(error)[:300]
                    write(call / "failure.json", {"error": transport_error})
    (outputs, statuses) = ({}, {})
    for metric in required:
        errors = {}
        if raw is not None:
            errors = engine.accept_rows(
                raw,
                pending[metric],
                metric,
                ev,
                accepted[metric],
                {
                    "type": "single_combined_HTTP",
                    "path": str(call / "http_1_response.json"),
                    "sha256": sha(call / "http_1_response.json"),
                },
            )
        missing = [i["id"] for i in required[metric] if i["id"] not in accepted[metric]]
        statuses[metric] = {
            "status": "technical_failure" if missing else "complete",
            "technical_error_ids": missing,
            "validation_errors": errors,
            "transport_error": transport_error,
            "total_items": len(required[metric]),
            "guarded_items": len(required[metric]) - len(pending[metric]),
            "shared_http_stage": "Combined",
        }
        write(
            destination / metric / "items.json",
            {"accepted": accepted[metric], "problems": errors},
        )
        write(destination / metric / "status.json", statuses[metric])
        if not missing:
            output = {
                "ratings": [
                    accepted[metric][i["id"]]["rating"] for i in required[metric]
                ]
            }
            engine.validate_output(output, required[metric], metric, ev)
            write(destination / metric / "output.json", output)
            outputs[metric] = output
    return (outputs, statuses, int((call / "http_1_request.json").exists()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine.configure()
    (_, statuses, _) = score_joint(args.prepared, args.output)
    for metric, value in statuses.items():
        print(metric, value["status"])
    raise SystemExit(
        0 if all((value["status"] == "complete" for value in statuses.values())) else 2
    )
