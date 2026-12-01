from pathlib import Path
import argparse
import json
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(prog="groupref-eval")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("aggregate")
    p.add_argument("records", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("validate-inputs")
    p.add_argument("manifest", type=Path)
    p = commands.add_parser("checklist")
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("judge")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser(
        "run", help="Run full GroupRefBench evaluation from raw video to nine metrics"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--allow-api",
        action="store_true",
        help="Allow sending marked frames and prompt text to the configured API",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Compute seven metrics and prepare available checklists without video assessment",
    )
    a = parser.parse_args()
    if a.command == "aggregate":
        rows = json.loads(a.records.read_text())
        save(a.output, aggregate(rows))
    elif a.command == "validate-inputs":
        print(json.dumps({"valid_samples": len(read_manifest(a.manifest))}))
    elif a.command in ("judge", "checklist"):
        module = "vlm.judging" if a.command == "judge" else "vlm.checklist"
        args = (
            ["--prepared", str(a.prepared)]
            if a.command == "judge"
            else ["--text", str(a.text), "--k", str(a.k)]
        )
        subprocess.run(
            [sys.executable, "-m", module, *args, "--output", str(a.output)], check=True
        )
    elif a.command == "run":
        from evaluation.pipeline import run

        report = run(
            a.manifest,
            a.models,
            a.output,
            font=a.font,
            device=a.device,
            allow_api=a.allow_api,
            prepare_only=a.prepare_only,
            resume=a.resume,
        )
        print(json.dumps(report, indent=2))
    return 0


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_manifest(path, require_files=True):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get("schema") != "evaluation-input-v1":
        raise ValueError("Unsupported input schema")
    rows = data.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("samples must be a nonempty list")
    seen = set()
    out = []
    for row in rows:
        row = dict(row)
        for field in ("model", "sample_id"):
            if (
                not isinstance(row.get(field), str)
                or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", row[field])
                or "__" in row[field]
            ):
                raise ValueError("Invalid " + field)
        key = (row["model"], row["sample_id"])
        if key in seen:
            raise ValueError("Duplicate model/sample_id")
        seen.add(key)
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("prompt must be nonempty")
        refs = row.get("references")
        if (
            not isinstance(refs, list)
            or not refs
            or (not all((isinstance(r, str) and r for r in refs)))
        ):
            raise ValueError("references must be an ordered list of image paths")
        for field in ["video", "checklist"]:
            if field not in row and field == "checklist":
                continue
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError("Missing " + field)
            p = Path(row[field])
            p = p if p.is_absolute() else path.parent / p
            if require_files and (not p.is_file()):
                raise FileNotFoundError(p)
            row[field] = str(p.resolve())
        paths = []
        for value in refs:
            p = Path(value)
            p = p if p.is_absolute() else path.parent / p
            if require_files and (not p.is_file()):
                raise FileNotFoundError(p)
            paths.append(str(p.resolve()))
        row["references"] = paths
        row["k"] = len(paths)
        if "k" in rows[len(out)] and rows[len(out)]["k"] != row["k"]:
            raise ValueError("Declared k differs from reference list length")
        if any(
            (
                int(k) < 1 or int(k) > row["k"]
                for k in re.findall("@Image\\s+(\\d+)", row["prompt"])
            )
        ):
            raise ValueError("Prompt reference index out of range")
        out.append(row)
    return out


from evaluation.metrics import aggregate