from pathlib import Path
import hashlib
import json
import os
import time


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    )
    temporary.replace(path)


from evaluation import digest


def files_under(directory):
    return {
        str(p.relative_to(directory)): digest(p)
        for p in sorted(Path(directory).rglob("*"))
        if p.is_file()
    }


def signature(samples, models, font):
    root = Path(__file__).resolve().parents[1]
    files = {Path(models).resolve(), Path(font).resolve()}
    for sample in samples:
        files.update((Path(p) for p in [sample["video"], *sample["references"]]))
        if "checklist" in sample:
            files.add(Path(sample["checklist"]))
    code = {
        str(p.relative_to(root)): digest(p)
        for directory in ("evaluation", "vlm")
        for p in sorted((root / directory).rglob("*"))
        if p.is_file() and p.suffix in (".py", ".json", ".txt")
    }
    return dict(
        samples=samples, files={str(p): digest(p) for p in sorted(files)}, code=code
    )


class Models:

    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.assets = load_assets(
            config, required=tuple(dict.fromkeys(DETECTION_REQUIRED + REQUIRED))
        )

    def raw(self, video, output):
        from evaluation.detection.pipeline import run

        return str(run(video, self.assets, output, self.device))

    def base(self, source, output):
        from evaluation.detection.refinement import run
        from evaluation.detection.appearance import Dinov3Associator
        from evaluation.models import Runtime
        from evaluation.models import isolated_precision

        with isolated_precision(full=True):
            runtime = Runtime(self.assets, self.device)
            body = Dinov3Associator(str(self.assets["dino_body"]), self.device)
            return str(run(source, runtime, body, output))

    def count(self, source, output):
        from evaluation.entities.pipeline import run

        return run(Path(source) / "observations.json", self.config, output, self.device)

    def seven(self, sample, regions, output, cache):
        from evaluation.measurements.video_features import extract

        return extract(sample, regions, self.config, output, cache, self.device)

    def checklist(self, sample, output):
        from vlm.checklist import generate

        return generate(sample["prompt"], sample["k"], output)

    def prepare(self, sample, observations, metrics, checklist, font, output):
        from evaluation.prepare import prepare

        return prepare(sample, observations, metrics, checklist, font, output)

    def judge(self, prepared, output):
        from vlm.judging import engine
        from vlm.judging import score_joint

        engine.configure()
        (outputs, statuses, attempts) = score_joint(prepared, output)
        if any((row["status"] != "complete" for row in statuses.values())):
            raise RuntimeError(
                "VLM technical failure; inspect judgment status files; no automatic API retry"
            )
        scores = engine.aggregate(
            read(Path(prepared) / "checklist.json"), outputs["Action"], outputs["IF"]
        )
        return dict(
            Action=scores["Action"],
            Other=scores["IF"],
            statuses=statuses,
            http_attempts=attempts,
        )


def contribution(value, weight):
    score = value.get("score")
    return weight * value["coverage"] * (score - 1) / 4 if score is not None else None


def metric_record(sample, seven, judgment):
    if seven["protocol"] != "groupref-v1":
        raise ValueError("Nine metrics require final entities")
    return dict(
        model=sample["model"],
        sample_id=sample["sample_id"],
        Face=seven["Face"]["conditional"],
        Garment=seven["Garment"]["conditional"],
        IDCov=seven["IDCov"],
        CountErr=seven["Count"]["relative_error"],
        TempID=seven["TempID"]["person_equal_conditional"],
        IQ=seven["IQ"],
        Aes=seven["Aes"],
        Action=contribution(judgment["Action"], 20),
        Other=contribution(judgment["Other"], 10),
    )


def run(
    manifest,
    models,
    output,
    *,
    font,
    device="cuda:0",
    allow_api=False,
    prepare_only=False,
    resume=False,
    backend=None
):
    samples = read_manifest(manifest)
    from vlm.checklist import validate

    for sample in samples:
        if "checklist" in sample:
            validate(read(sample["checklist"]), sample["k"])
    font = Path(font).resolve()
    if not font.is_file():
        raise FileNotFoundError(font)
    if backend is None:
        from PIL import ImageFont

        ImageFont.truetype(str(font), 18)
    if not prepare_only and (not allow_api):
        raise ValueError(
            "Nine-metric execution sends marked video frames and text to EVAL_API_URL; pass --allow-api or use --prepare-only"
        )
    if allow_api and backend is None:
        if not os.environ.get("EVAL_API_URL", "").startswith(
            "https://"
        ) or not os.environ.get("EVAL_API_KEY"):
            raise ValueError(
                "Set HTTPS EVAL_API_URL and EVAL_API_KEY before allowing API requests"
            )
    injected = backend is not None
    backend = backend or Models(models, device)
    job = signature(samples, models, font)
    if not injected:
        job["assets"] = {
            name: dict(
                path=str(path),
                hashes=files_under(path) if path.is_dir() else digest(path),
            )
            for (name, path) in backend.assets.items()
        }
    out = Path(output).resolve()
    job.update(
        device=device,
        evidence_mode="injected" if injected else "models",
        output_root=str(out),
    )
    if out.exists():
        if not resume:
            raise FileExistsError(
                "Use a new output directory or --resume with identical inputs"
            )
        if read(out / "INPUT.json") != job:
            raise ValueError(
                "Resume inputs, output location, device, code or configuration changed"
            )
        if prepare_only and (out / "COMPLETE.json").exists():
            raise ValueError(
                "Run is already complete; resume without --prepare-only to verify its nine metrics"
            )
    else:
        if resume:
            raise FileNotFoundError("Cannot resume an output that does not exist")
        out.mkdir(parents=True)
        save(out / "INPUT.json", job)
    state = dict(state="running", stage="input")
    records = []
    prepared_cases = []

    def status(stage, sample):
        state.update(
            state="running",
            stage=stage,
            model=sample["model"],
            sample_id=sample["sample_id"],
        )
        save(out / "STATUS.json", state)

    def step(case, name, function, api_once=False):
        receipt = case / (name + ".json")
        if receipt.exists():
            stored = read(receipt)
            directory = Path(stored["directory"])
            if not directory.is_dir() or files_under(directory) != stored["files"]:
                raise ValueError("Completed stage artifacts changed: " + name)
            return (stored["result"], directory)
        if api_once:
            directory = case / name
            if (directory / "RESERVED.json").exists():
                raise RuntimeError(
                    "Checklist attempt already reserved; refusing automatic API retry"
                )
            directory.mkdir(parents=True, exist_ok=False)
            save(directory / "RESERVED.json", dict(maximum_attempts=1))
        elif name == "judgment":
            directory = case / name
        else:
            attempt = 1
            directory = case / name
            while directory.exists():
                attempt += 1
                directory = case / (name + "_" + str(attempt))
        value = function(directory)
        if not injected:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        save(
            receipt,
            dict(directory=str(directory), result=value, files=files_under(directory)),
        )
        return (value, directory)

    import fcntl

    lock = (out / "RUN.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(
            "Another process is already running this output directory"
        ) from None
    try:
        for sample in samples:
            case = out / sample["model"] / sample["sample_id"]
            case.mkdir(parents=True, exist_ok=True)
            status("raw", sample)
            (base, _) = step(case, "raw", lambda d: backend.raw(sample["video"], d))
            status("base_refinement", sample)
            (refined, _) = step(
                case, "base_refinement", lambda d: backend.base(base, d)
            )
            status("final", sample)
            (count, _) = step(
                case, "count_recovery", lambda d: backend.count(refined, d)
            )
            if count["state"] != "complete":
                raise ValueError("final did not complete")
            regions = count["final_regions"]
            observations = read(Path(regions) / "observations.json")
            if observations.get("algorithm_version") != "final-regions":
                raise ValueError("Expected final-regions entities")
            if "shot_boundary_seeds" not in observations:
                raise ValueError(
                    "Raw pipeline did not preserve measured shot boundaries"
                )
            status("seven", sample)
            (seven, _) = step(
                case,
                "seven",
                lambda d: backend.seven(sample, regions, d, out / "reference_cache"),
            )
            if (
                seven["protocol"] != "groupref-v1"
                or seven["count"] != len(observations["persons"])
                or seven["k"] != sample["k"]
            ):
                raise ValueError(
                    "Seven metrics did not use the supplied final entities and ordered references"
                )
            status("checklist", sample)
            if "checklist" in sample:
                checklist = validate(read(sample["checklist"]), sample["k"])
            elif (case / "checklist.json").exists() or allow_api:
                (checklist, _) = step(
                    case,
                    "checklist",
                    lambda d: backend.checklist(sample, d),
                    api_once=True,
                )
            else:
                prepared_cases.append(
                    dict(
                        model=sample["model"],
                        sample_id=sample["sample_id"],
                        state="awaiting_checklist",
                        final_regions=regions,
                    )
                )
                continue
            status("prepare", sample)
            (_, prepared) = step(
                case,
                "prepared",
                lambda d: backend.prepare(
                    sample, observations, seven, checklist, font, d
                ),
            )
            prepared_cases.append(
                dict(
                    model=sample["model"],
                    sample_id=sample["sample_id"],
                    state="prepared",
                    prepared=str(prepared),
                    final_regions=regions,
                )
            )
            if prepare_only:
                continue
            status("judgment", sample)
            (judgment, _) = step(case, "judgment", lambda d: backend.judge(prepared, d))
            record = metric_record(sample, seven, judgment)
            result = dict(
                protocol="groupref-v1",
                seven=seven,
                vlm=judgment,
                record=record,
                aggregate=aggregate([record])[0],
            )
            save(case / "nine.json", result)
            records.append(record)
        for name in ("FAILED.json", "PREPARED.json"):
            marker = out / name
            if marker.exists():
                history = out / "history"
                history.mkdir(exist_ok=True)
                marker.replace(
                    history / (marker.stem + "." + str(time.time_ns()) + ".json")
                )
        if prepare_only:
            report = dict(
                state="prepared",
                version="final",
                nine_metrics_complete=False,
                cases=prepared_cases,
                full_raw_video_pipeline=not injected,
                fresh_evidence=not injected,
                evidence_mode=job["evidence_mode"],
            )
            save(out / "PREPARED.json", report)
        else:
            report = dict(
                state="complete",
                version="final",
                nine_metrics_complete=True,
                full_raw_video_pipeline=not injected,
                fresh_evidence=not injected,
                evidence_mode=job["evidence_mode"],
                records=records,
                aggregate=aggregate(records),
            )
            save(out / "records.json", records)
            save(out / "aggregate.json", report["aggregate"])
            save(out / "COMPLETE.json", report)
        save(
            out / "STATUS.json",
            dict(
                state=report["state"], stage="nine" if not prepare_only else "prepared"
            ),
        )
        return report
    except Exception as error:
        state.update(state="failed", error_type=type(error).__name__, error=str(error))
        save(out / "FAILED.json", state)
        save(out / "STATUS.json", state)
        if (out / "COMPLETE.json").exists():
            (out / "COMPLETE.json").unlink()
        raise
    finally:
        lock.close()


from evaluation.metrics import aggregate
from evaluation.models import DETECTION_REQUIRED
from evaluation.models import REQUIRED
from evaluation.models import load_assets
from evaluation.cli import read_manifest
