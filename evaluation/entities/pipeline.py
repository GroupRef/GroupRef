from pathlib import Path
from scipy.optimize import linear_sum_assignment
import copy
import itertools
import json
import numpy as np
import time


def area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def finish(o, ps, acts, revision):
    o["persons"] = list(ps.values())
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    o["algorithm_version"] = revision
    o.setdefault("final_actions", []).extend(acts)
    return o


def short_nested(observations, scan, dense):
    o = copy.deepcopy(observations)
    ps = {p["person_id"]: p for p in o["persons"]}
    acts = []
    cand = [
        r
        for r in scan
        if r["na"] <= 8
        and r["na"] / r["nb"] < 0.1
        and (r["containment"] >= 0.95)
        and (r["coverage"] >= 0.95)
    ]
    if cand:
        for e in cand:
            (a, b) = (ps[e["a"]], ps[e["b"]])
            if a.get("role", "main") != "main" or not dense:
                continue
            checked = 0
            head = 0
            for r in dense["frames"]:
                box = a["frames"].get(str(r["frame"]))
                if not box:
                    continue
                checked += 1
                for face in r["faces"]:
                    fb = face["box"]
                    cx = (fb[0] + fb[2]) / 2
                    cy = (fb[1] + fb[3]) / 2
                    if (
                        inter(fb, box) / max(1, area(fb)) > 0.8
                        and cy < box[1] + 0.55 * (box[3] - box[1])
                        and (face.get("det", 0) > 0.7)
                    ):
                        head += 1
            if checked < 1 or head:
                continue
            o.setdefault("final_archive", []).append(copy.deepcopy(a))
            a["role"] = "duplicate_observation"
            a["alias_target"] = b["person_id"]
            acts.append(
                dict(
                    type="short_nested_region_without_independent_head",
                    evidence=e,
                    face_frames_checked=checked,
                )
            )
    return finish(o, ps, acts, "nested_dedup")


def semantic_ownership(observations, ev):
    o = copy.deepcopy(observations)
    ps = {p["person_id"]: p for p in o["persons"]}
    acts = []
    if ev is None:
        return finish(o, ps, acts, "semantic_ownership")
    for strpid, times in ev["targets"].items():
        pid = int(strpid)
        a = ps[pid]
        if a.get("role", "main") != "main":
            continue
        evidence = []
        for fr in ev["frames"]:
            if fr["frame"] not in times:
                continue
            parts = fr["parts"]
            sup = lambda m, p: next(
                (x for x in m["supports"] if x["pid"] == p),
                {"coverage": 0, "inside": 0},
            )
            snow = max([sup(m, pid)["coverage"] for m in parts["snowman"]] + [0])
            person = max([sup(m, pid)["coverage"] for m in parts["person"]] + [0])
            longs = [
                p
                for p in ps.values()
                if p["person_id"] != pid
                and p.get("role", "main") == "main"
                and (len(p["frames"]) >= max(25, 3 * len(a["frames"])))
                and (str(fr["frame"]) in p["frames"])
            ]
            heads = parts["head"]
            cost = np.full((len(longs), len(heads)), 10000.0)
            for i, p in enumerate(longs):
                b = p["frames"][str(fr["frame"])]
                for j, h in enumerate(heads):
                    hb = h["box"]
                    cx = (hb[0] + hb[2]) / 2
                    cy = (hb[1] + hb[3]) / 2
                    if sup(h, p["person_id"])["inside"] >= 0.8 and cy < b[1] + 0.6 * (
                        b[3] - b[1]
                    ):
                        cost[i, j] = abs(cx - (b[0] + b[2]) / 2) / max(
                            1, b[2] - b[0]
                        ) + abs(cy - b[1]) / max(1, b[3] - b[1])
            owned = {}
            if cost.size:
                (ii, jj) = linear_sum_assignment(cost)
                owned = {
                    int(j): longs[i]["person_id"]
                    for (i, j) in zip(ii, jj)
                    if cost[i, j] < 1000.0
                }
            mine = [
                j
                for (j, h) in enumerate(heads)
                if sup(h, pid)["inside"] >= 0.8 and sup(h, pid)["coverage"] > 0.015
            ]
            significant = [m for m in parts["person"] if sup(m, pid)["coverage"] > 0.15]
            explained = bool(significant) and all(
                (
                    any((sup(m, p["person_id"])["inside"] >= 0.65 for p in longs))
                    for m in significant
                )
            )
            evidence.append(
                dict(
                    frame=fr["frame"],
                    snow=snow,
                    person=person,
                    head_count=len(mine),
                    unclaimed=[j for j in mine if j not in owned],
                    owners=[owned[j] for j in mine if j in owned],
                    masks_explained=explained,
                )
            )
        if not evidence:
            continue
        pass
        role = None
        if len(evidence) >= 2 and all(
            (e["snow"] >= 0.6 and e["person"] < 0.2 for e in evidence)
        ):
            role = "nonphysical_snowman"
        elif (
            max(map(int, a["frames"])) - min(map(int, a["frames"])) <= 30
            and len(evidence) >= 2
            and all((e["masks_explained"] and (not e["unclaimed"]) for e in evidence))
            and any((e["head_count"] for e in evidence))
        ):
            role = "duplicate_observation"
        if role:
            o.setdefault("final_archive", []).append(copy.deepcopy(a))
            a["role"] = role
            acts.append(
                dict(
                    type="semantic_region_ownership",
                    pid=pid,
                    role=role,
                    evidence=evidence,
                )
            )
    return finish(o, ps, acts, "semantic_ownership")


def reentry(observations, pairs, dd):
    o = copy.deepcopy(observations)
    ps = {p["person_id"]: p for p in o["persons"]}
    acts = []
    for e in pairs:
        if e["kind"] != "reentry" or e["face"] < 0.6 or e["gap"] > 8:
            continue
        if dd is None:
            continue
        if any((x.get("pixel_change", 0) > 40 for x in dd["frames"])):
            continue
        if e["a"] not in ps or e["b"] not in ps:
            continue
        (a, b) = (ps[e["a"]], ps[e["b"]])
        if (
            a.get("role", "main") != "main"
            or b.get("role", "main") != "main"
            or set(a["frames"]) & set(b["frames"])
        ):
            continue
        o.setdefault("final_archive", []).append(copy.deepcopy(a))
        idx = o["candidate_region_index"]
        for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
            if isinstance(a.get(field), dict):
                b.setdefault(field, {}).update(a[field])
        for f in a["frames"]:
            if f"{a['person_id']}/{f}" in idx:
                idx[f"{b['person_id']}/{f}"] = idx.pop(f"{a['person_id']}/{f}")
        del ps[a["person_id"]]
        acts.append(
            dict(
                type="single_shot_face_supported_reentry",
                evidence=e,
                cut_guard="no abrupt frame transitions",
            )
        )
    return finish(o, ps, acts, "reentry")


def pair_scan(observations):
    rows = []
    ps = [p for p in observations["persons"] if p.get("role", "main") == "main"]
    for a, b in itertools.combinations(ps, 2):
        (a, b) = sorted([a, b], key=lambda p: len(p["frames"]))
        common = set(a["frames"]) & set(b["frames"])
        if len(common) < max(1, 0.8 * len(a["frames"])):
            continue
        ios = [
            inter(a["frames"][f], b["frames"][f]) / max(1, area(a["frames"][f]))
            for f in common
        ]
        ious = [
            inter(a["frames"][f], b["frames"][f])
            / max(
                1,
                area(a["frames"][f])
                + area(b["frames"][f])
                - inter(a["frames"][f], b["frames"][f]),
            )
            for f in common
        ]
        if np.median(ios) < 0.85:
            continue
        rows.append(
            dict(
                a=a["person_id"],
                b=b["person_id"],
                na=len(a["frames"]),
                nb=len(b["frames"]),
                coverage=len(common) / len(a["frames"]),
                containment=float(np.median(ios)),
                iou=float(np.median(ious)),
            )
        )
    return rows


def face_pairs(observations, dense):
    rows = []
    ps = [p for p in observations["persons"] if p.get("role", "main") == "main"]
    fe = {p["person_id"]: {} for p in ps}
    for fr in dense["frames"]:
        for p in ps:
            b = p["frames"].get(str(fr["frame"]))
            if not b:
                continue
            cand = [
                (i, x)
                for (i, x) in enumerate(fr["faces"])
                if x.get("det", 0) > 0.7
                and inter(x["box"], b) / max(1, area(x["box"])) > 0.8
                and ((x["box"][1] + x["box"][3]) / 2 < b[1] + 0.55 * (b[3] - b[1]))
            ]
            if len(cand) == 1:
                fe[p["person_id"]][fr["frame"]] = cand[0]
    for a, b in itertools.combinations(ps, 2):
        (a, b) = sorted([a, b], key=lambda p: len(p["frames"]))
        fa = fe[a["person_id"]]
        fb = fe[b["person_id"]]
        common = set(a["frames"]) & set(b["frames"])
        shared = set(fa) & set(fb)
        if common and shared:
            same = sum((fa[i][0] == fb[i][0] for i in shared))
            if same >= 2:
                rows.append(
                    dict(
                        a=a["person_id"],
                        b=b["person_id"],
                        kind="shared_head",
                        nshared=len(shared),
                        same=same,
                        na=len(a["frames"]),
                        nb=len(b["frames"]),
                        coverage=len(common) / len(a["frames"]),
                        fa=len(fa),
                        fb=len(fb),
                        containment=float(
                            np.median(
                                [
                                    inter(a["frames"][i], b["frames"][i])
                                    / max(1, area(a["frames"][i]))
                                    for i in common
                                ]
                            )
                        ),
                    )
                )
        elif not common and len(fa) >= 2 and (len(fb) >= 2):
            aa = np.array([v[1]["vector"] for v in fa.values()])
            bb = np.array([v[1]["vector"] for v in fb.values()])
            sim = float(np.median(aa @ bb.T))
            gap = min((abs(int(x) - int(y)) for x in a["frames"] for y in b["frames"]))
            if sim > 0.4 and gap < 15:
                rows.append(
                    dict(
                        a=a["person_id"],
                        b=b["person_id"],
                        kind="reentry",
                        face=sim,
                        gap=gap,
                    )
                )
    return rows


def restoration_candidates(observations, e):
    out = []
    active = {
        p["person_id"]
        for p in observations["persons"]
        if p.get("role", "main") == "main"
    }
    for pid, times in e["targets"].items():
        pid = int(pid)
        votes = []
        for fr in e["frames"]:
            if fr["frame"] not in times:
                continue
            good = []
            for h in fr["parts"]["head"]:
                own = next((s["inside"] for s in h["supports"] if s["pid"] == pid), 0)
                others = max(
                    [s["inside"] for s in h["supports"] if s["pid"] in active] + [0]
                )
                if own >= 0.8 and others < 0.3:
                    good.append(dict(box=h["box"], own=own, others=others))
            votes.append(dict(frame=fr["frame"], unexplained_heads=good))
        if len(votes) >= 3 and all((len(v["unexplained_heads"]) == 1 for v in votes)):
            out.append(dict(pid=pid, evidence=votes))
    return out


def apply(
    observations,
    *,
    pairs,
    dense_original,
    semantic_evidence,
    face_pairs,
    dense_current,
    restore_evidence,
    restore_directory,
    canonical,
    headlinks,
    dense_directory,
    missing_tasks,
    missing_evidence,
    missing_directory,
    output,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Preserve existing output; choose a new directory")
    output.mkdir(parents=True)
    stage = "nested_dedup"

    def write(name, value):
        (output / name).write_text(json.dumps(value, allow_nan=False, indent=2))

    try:
        o = short_nested(observations, pairs, dense_original)
        stage = "semantic_ownership"
        o = semantic_ownership(o, semantic_evidence)
        stage = "reentry"
        o = reentry(o, face_pairs, dense_current)
        stage = "restore"
        accepts = (
            restoration_candidates(o, restore_evidence) if restore_evidence else []
        )
        o = restore(
            o, accepts, restore_evidence, restore_directory, output / "restored"
        )
        stage = "refine"
        if (canonical is None) != (headlinks is None):
            raise ValueError(
                "Canonical tracks and head evidence must be supplied together"
            )
        if canonical is not None:
            o = refine(o, canonical, headlinks, dense_directory, output / "refined")
        stage = "recover"
        if missing_tasks:
            if missing_evidence is None:
                raise ValueError("Missing required region-recovery evidence")
            o = recover(
                o,
                missing_tasks,
                missing_evidence,
                missing_directory,
                output / "recovered",
            )
        o["algorithm_version"] = "final-regions"
        write("observations.json", o)
        write(
            "COMPLETE.json",
            dict(
                stage="final_delta",
                base_required="base_refined",
                count=o["person_count"],
                fresh_evidence=False,
            ),
        )
        return o
    except Exception as error:
        write(
            "FAILED.json",
            dict(stage=stage, error_type=type(error).__name__, message=str(error)),
        )
        raise


def upgrade(observations, evidence, output):
    path = Path(evidence).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "count_recovery-evidence-v1":
        raise ValueError("Unsupported evidence manifest")

    def resolve(value):
        p = Path(value)
        return p if p.is_absolute() else path.parent / p

    def file(name, optional=False):
        if name not in manifest:
            raise ValueError("Missing explicit evidence entry: " + name)
        value = manifest[name]
        if value is None and optional:
            return None
        if not isinstance(value, str):
            raise ValueError("Expected file path: " + name)
        return json.loads(resolve(value).read_text())

    def folder(name):
        value = manifest.get(name)
        if value is None:
            return None
        p = resolve(value)
        if not p.is_dir():
            raise FileNotFoundError(p)
        return p

    return apply(
        json.loads(Path(observations).read_text()),
        pairs=file("pairs"),
        dense_original=file("dense_original", True),
        semantic_evidence=file("semantic", True),
        face_pairs=file("face_pairs"),
        dense_current=file("dense_current", True),
        restore_evidence=file("restore", True),
        restore_directory=folder("restore_directory"),
        canonical=file("canonical", True),
        headlinks=file("headlinks", True),
        dense_directory=folder("dense_directory"),
        missing_tasks=manifest.get("missing_tasks", {}),
        missing_evidence=file("missing", True),
        missing_directory=folder("missing_directory"),
        output=output,
    )


class ModelEvidence:

    def __init__(self, models, device):
        from evaluation.models import load_assets
        from evaluation.models import Runtime

        self.runtime = Runtime(
            load_assets(models, required=("scrfd", "adaface", "sam31")), device
        )

    def dense(self, observations, output):
        from evaluation.video import dense_frame_indices, face_evidence, frames
        from evaluation.models import isolated_precision

        n = observations["frame_count"]
        with isolated_precision(full=True):
            models = self.runtime.face_models()
            result = face_evidence(
                frames(observations["video"], dense_frame_indices(n), n),
                models["det"],
                models["ada"],
            )
        Path(output).write_text(json.dumps(result, allow_nan=False))
        return result

    def semantic(self, observations, targets, prompts, output):
        from evaluation.detection.segmentation import semantic

        return semantic(
            observations["video"], observations, targets, prompts, self.runtime, output
        )


def sample_targets(persons, count=3):
    targets = {}
    for person in persons:
        frames = sorted(map(int, person["frames"]))
        if frames:
            indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(
                int
            )
            targets[str(person["person_id"])] = [frames[i] for i in indices]
    return targets


def restoration_input(observations):
    current = copy.deepcopy(observations)
    active = {p["person_id"] for p in current["persons"]}
    retired = {
        a["person"]
        for a in current.get("standard_actions", [])
        if a.get("type") == "retire" and a.get("reason") == "mixed_duplicate"
    }
    archived = [
        p
        for p in current.get("before_mixed_region_archive", [])
        if p["person_id"] not in active
        and p["person_id"] in retired
        and (len(p["frames"]) >= 3)
    ]
    current["persons"].extend((dict(p, role="archive_candidate") for p in archived))
    return (current, archived)


def dense_region_reasons(observations, semantic, dense, evidence_dir):
    candidates = _Candidates(copy.deepcopy(observations))
    main = {
        p["person_id"]: p
        for p in observations["persons"]
        if p.get("role", "main") == "main"
    }
    if not main:
        return []

    def region(pid, frame):
        if str(frame) not in main[pid]["frames"]:
            return None
        loaded = candidates.get(f"{pid}/{frame}")
        return loaded[0] if loaded is not None else None

    reasons = []
    for pair in pair_scan(observations):
        (a, b) = (pair["a"], pair["b"])
        pixels = []
        for f in sorted(set(main[a]["frames"]) & set(main[b]["frames"]), key=int):
            (ma, mb) = (region(a, f), region(b, f))
            if ma is None or mb is None:
                continue
            n = int((ma & mb).sum())
            pixels.append(
                dict(
                    frame=int(f),
                    intersection_pixels=n,
                    region_pixels=int(ma.sum()),
                    containment=n / int(ma.sum()),
                )
            )
        coverage = len(pixels) / len(main[a]["frames"])
        if (
            coverage >= 0.8
            and pixels
            and (np.median([p["containment"] for p in pixels]) >= 0.85)
        ):
            reasons.append(
                dict(
                    kind="nested_region_pair",
                    evidence=pair,
                    actual_coverage=coverage,
                    pixel_evidence=pixels,
                )
            )
    for pair in face_pairs(observations, dense):
        if pair["kind"] != "shared_head":
            continue
        pixels = {}
        for row in dense["frames"]:
            f = row["frame"]
            masks = [region(pid, f) for pid in (pair["a"], pair["b"])]
            if any((m is None for m in masks)):
                continue
            if "shape" in row and tuple(row["shape"]) != candidates.shape:
                raise ValueError("Dense face dimensions differ from actual regions")
            nominated = []
            for pid in (pair["a"], pair["b"]):
                box = main[pid]["frames"][str(f)]
                nominated.append(
                    [
                        i
                        for (i, face) in enumerate(row["faces"])
                        if face.get("det", 0) > 0.7
                        and inter(face["box"], box) / max(1, area(face["box"])) > 0.8
                        and (
                            (face["box"][1] + face["box"][3]) / 2
                            < box[1] + 0.55 * (box[3] - box[1])
                        )
                    ]
                )
            if len(nominated[0]) != 1 or nominated[0] != nominated[1]:
                continue
            face_index = nominated[0][0]
            (x, y, right, bottom) = map(int, np.rint(row["faces"][face_index]["box"]))
            (h, w) = candidates.shape
            face_pixels = max(0, right - x) * max(0, bottom - y)
            overlap = [
                (
                    int(m[max(0, y) : min(h, bottom), max(0, x) : min(w, right)].sum())
                    if min(h, bottom) > max(0, y) and min(w, right) > max(0, x)
                    else 0
                )
                for m in masks
            ]
            if face_pixels and all((n / face_pixels > 0.8 for n in overlap)):
                pixels[f] = dict(
                    frame=f,
                    face=face_index,
                    face_pixels=face_pixels,
                    intersection_pixels=overlap,
                    inside=[n / face_pixels for n in overlap],
                )
        if len(pixels) >= 2:
            reasons.append(
                dict(
                    kind="shared_face_observation",
                    evidence=pair,
                    pixel_evidence=list(pixels.values()),
                )
            )
    for frame in semantic["frames"]:
        f = frame["frame"]
        head_source = dict(
            frame_count=observations["frame_count"],
            candidate_region_bundle=str(Path(evidence_dir) / f"{f}_head.npz"),
            candidate_region_index={
                f"{h['mask']}/{f}": dict(row=h["mask"]) for h in frame["parts"]["head"]
            },
        )
        if candidates.shape is not None:
            head_source["shape"] = candidates.shape
        heads = _Candidates(head_source)
        for pid in main:
            mask = region(pid, f)
            if mask is None:
                continue
            supported = []
            for head in frame["parts"]["head"]:
                hm = heads.get(f"{head['mask']}/{f}")[0]
                n = int((mask & hm).sum())
                (head_pixels, region_pixels) = (int(hm.sum()), int(mask.sum()))
                if n / head_pixels > 0.8 and n / region_pixels > 0.015:
                    supported.append(
                        dict(
                            mask=head["mask"],
                            intersection_pixels=n,
                            head_pixels=head_pixels,
                            region_pixels=region_pixels,
                            inside=n / head_pixels,
                            coverage=n / region_pixels,
                        )
                    )
            if len(supported) > 1:
                reasons.append(
                    dict(
                        kind="multiple_heads_in_region",
                        person=pid,
                        frame=f,
                        heads=[h["mask"] for h in supported],
                        pixel_evidence=supported,
                    )
                )
    return reasons


def replacement_evidence(observations, proposed, semantic):
    before = {
        p["person_id"]
        for p in observations["persons"]
        if p.get("role", "main") == "main"
    }
    after = {
        p["person_id"] for p in proposed["persons"] if p.get("role", "main") == "main"
    }
    owners = {}
    for key, entry in proposed["candidate_region_index"].items():
        frame = int(key.split("/")[1])
        mask = int(entry["source_key"].split("/")[-1])
        owners.setdefault(frame, set()).add(mask)
    frames = {f["frame"]: f for f in semantic["frames"]}
    checks = []
    for person in observations["persons"]:
        if person["person_id"] not in before - after:
            continue
        unexplained = []
        for sf in person["frames"]:
            f = int(sf)
            significant = [
                m
                for m in frames[f]["parts"]["person"]
                if any(
                    (
                        s["pid"] == person["person_id"] and s["coverage"] > 0.15
                        for s in m["supports"]
                    )
                )
            ]
            if not significant or any(
                (m["mask"] not in owners.get(f, set()) for m in significant)
            ):
                unexplained.append(f)
        checks.append(
            dict(
                person=person["person_id"],
                frames_checked=len(person["frames"]),
                unexplained_frames=sorted(unexplained),
            )
        )
    return dict(
        accepted=not after - before
        and all((not c["unexplained_frames"] for c in checks)),
        introduced_ids=sorted(after - before),
        replaced_observations=checks,
    )


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _semantic(backend, observations, targets, prompts, destination):
    if not targets:
        return dict(targets={}, frames=[])
    result = backend.semantic(observations, targets, prompts, destination)
    expected = {f for times in targets.values() for f in times}
    found = [r["frame"] for r in result["frames"]]
    if set(found) != expected or len(found) != len(expected):
        raise ValueError("Semantic evidence has missing, extra or duplicate frames")
    if {str(k): list(v) for (k, v) in result["targets"].items()} != targets:
        raise ValueError("Semantic evidence targets differ from the scheduled tasks")
    for row in result["frames"]:
        if set(row["parts"]) != set(prompts):
            raise ValueError("Semantic evidence lacks a requested prompt")
        for prompt in prompts:
            if not (destination / f"{row['frame']}_{prompt}.npz").is_file():
                raise FileNotFoundError("Semantic evidence lacks actual masks")
    return result


def run(observations, models, output, device="cuda:0", backend=None):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    stage = "input"
    schedule = dict(
        schema="count_recovery-auto-v1", policy="mask_supported_ambiguity_v3", stages=[]
    )
    injected = backend is not None

    def begin(name, tasks=None):
        nonlocal stage
        stage = name
        _save(out / "STATUS.json", dict(state="running", stage=name))
        if tasks is not None:
            _save(out / (name + "_TASKS.json"), tasks)

    def finish(o, **details):
        schedule["stages"].append(dict(stage=stage, count=o["person_count"], **details))
        _save(out / (stage + "_observations.json"), o)
        _save(out / "SCHEDULE.json", schedule)

    try:
        source = Path(observations).resolve()
        original = validate_source(json.loads(source.read_text()), source)
        _save(out / "INPUT.json", original)
        backend = backend if injected else ModelEvidence(models, device)
        begin("dense_faces")
        dense = backend.dense(original, out / "DENSE_FACES.json")
        expected = set(range(0, original["frame_count"], 2)) | {
            original["frame_count"] - 1
        }
        found = [r["frame"] for r in dense["frames"]]
        if set(found) != expected or len(found) != len(expected):
            raise ValueError(
                "Dense face evidence does not cover the frozen sample frames"
            )
        _save(out / "DENSE_FACES.json", dense)
        pairs = pair_scan(original)
        begin("nested_dedup", dict(pairs=pairs))
        o = short_nested(original, pairs, dense)
        finish(o, candidate_pairs=len(pairs))
        targets = sample_targets(
            [p for p in o["persons"] if p.get("role", "main") == "main"]
        )
        begin("semantic_ownership", dict(targets=targets, prompts=["person", "head", "snowman"]))
        sem = _semantic(
            backend, o, targets, ["person", "head", "snowman"], out / "semantic"
        )
        o = semantic_ownership(o, sem)
        finish(o, target_people=len(targets))
        pairs = face_pairs(o, dense)
        begin("reentry", dict(pairs=pairs))
        o = reentry(o, pairs, dense)
        finish(o, candidate_pairs=len(pairs))
        (current, archived) = restoration_input(o)
        targets = sample_targets(archived)
        begin("restore", dict(targets=targets, prompts=["person", "head"]))
        probe = _semantic(
            backend, current, targets, ["person", "head"], out / "restore_probe"
        )
        candidates = restoration_candidates(o, probe)
        accepted_ids = {c["pid"] for c in candidates}
        full_targets = {
            str(p["person_id"]): sorted(map(int, p["frames"]))
            for p in archived
            if p["person_id"] in accepted_ids
        }
        full = _semantic(
            backend, current, full_targets, ["person", "head"], out / "restore_full"
        )
        accepted = restoration_candidates(o, full)
        o = restore(o, accepted, full, out / "restore_full", out / "restored")
        finish(
            o,
            sampled_candidates=candidates,
            full_frame_accepted=accepted,
            full_targets=full_targets,
        )
        targets = sample_targets(
            [p for p in o["persons"] if p.get("role", "main") == "main"]
        )
        begin("refine_probe", dict(targets=targets, prompts=["person", "head"]))
        probe = _semantic(backend, o, targets, ["person", "head"], out / "region_probe")
        reasons = dense_region_reasons(o, probe, dense, out / "region_probe")
        cuts = [r["frame"] for r in dense["frames"] if r.get("pixel_change", 0) > 40]
        begin("refine", dict(reasons=reasons, abrupt_frames=cuts))
        if reasons and cuts:
            finish(
                o,
                applied=False,
                reason="shot_transition_requires_identity_evidence",
                abrupt_frames=cuts,
                reasons=reasons,
            )
        elif reasons:
            targets = {
                str(p["person_id"]): list(range(o["frame_count"]))
                for p in o["persons"]
                if p.get("role", "main") == "main"
            }
            directory = out / "dense_semantic"
            sem = _semantic(backend, o, targets, ["person", "head"], directory)
            mask_tracks = tracks.mask_tracks(o, directory)
            canonical = tracks.canonical_tracks(o, mask_tracks, sem, directory)
            headlinks = tracks.head_links(canonical["tracks"], sem, directory)
            _save(out / "MASK_TRACKS.json", mask_tracks)
            _save(out / "CANONICAL.json", canonical)
            _save(out / "HEAD_LINKS.json", headlinks)
            try:
                proposed = refine(o, canonical, headlinks, directory, out / "refined")
            except NoStableTracks:
                finish(
                    o,
                    applied=False,
                    reason="no_stable_canonical_tracks",
                    reasons=reasons,
                )
            else:
                proof = replacement_evidence(o, proposed, sem)
                _save(out / "REPLACEMENT_EVIDENCE.json", proof)
                if not proof["accepted"]:
                    finish(
                        o,
                        applied=False,
                        reason="unexplained_observations",
                        replacement=proof,
                        reasons=reasons,
                    )
                else:
                    o = proposed
                    finish(o, applied=True, replacement=proof, reasons=reasons)
        else:
            finish(o, applied=False, reason="no_geometry_or_head_ambiguity")
        original_missing = missing_regions(o)
        (proofs, availability) = ({}, None)
        begin("recover")
        if original_missing and "ledger_path" in o:
            from evaluation.regions import resolve_current_regions

            (o, proofs, availability) = resolve_current_regions(
                o, out / "current_region_availability"
            )
        tasks = {
            pid: [frame for frame in frames if f"{pid}/{frame}" not in proofs]
            for (pid, frames) in missing_regions(o).items()
        }
        tasks = {pid: frames for (pid, frames) in tasks.items() if frames}
        begin("recover", dict(targets=tasks, prompts=["person"]))
        if tasks:
            sem = _semantic(backend, o, tasks, ["person"], out / "missing_semantic")
            o = recover(o, tasks, sem, out / "missing_semantic", out / "recovered")
        remaining = {
            f"{pid}/{frame}"
            for (pid, frames) in missing_regions(o).items()
            for frame in frames
        }
        if remaining != set(proofs):
            raise ValueError(
                "Final observations still have missing actual region indices"
            )
        o["algorithm_version"] = "final-regions"
        if proofs:
            o["unavailable_regions"] = copy.deepcopy(proofs)
        finish(
            o,
            repaired_frames=sum(map(len, tasks.values())),
            recovered_mask_count=(
                availability["recovered_mask_count"] if availability else 0
            ),
            proven_absent_count=len(proofs),
            current_region_availability=availability,
        )
        begin("export")
        exported = export_final(o, out / "final_regions", unavailable_regions=proofs)
        _save(out / "observations.json", o)
        receipt = dict(
            state="complete",
            stage="count_recovery",
            base_required="base_refined",
            count=o["person_count"],
            final_regions=str(out / "final_regions"),
            export=exported,
            seconds=time.monotonic() - started,
            fresh_evidence=not injected,
            evidence_mode="injected" if injected else "models",
            policy=schedule["policy"],
            full_raw_video_pipeline=False,
            source=str(source),
            reference_used=False,
            labels_used=False,
            target_count_used=False,
            current_region_availability=availability,
            recovered_mask_count=(
                availability["recovered_mask_count"] if availability else 0
            ),
            proven_absent_count=len(proofs),
            repaired_frames=sum(map(len, tasks.values())),
        )
        _save(out / "COMPLETE.json", receipt)
        _save(out / "STATUS.json", dict(state="complete", stage="count_recovery"))
        return receipt
    except Exception as error:
        _save(
            out / "FAILED.json",
            dict(
                state="failed",
                stage=stage,
                error_type=type(error).__name__,
                error=str(error),
            ),
        )
        _save(out / "STATUS.json", dict(state="failed", stage=stage))
        raise


from evaluation.entities.regions import restore
from evaluation.entities.regions import refine
from evaluation.entities.regions import recover

from evaluation.entities import regions as tracks
from evaluation.entities.regions import NoStableTracks
from evaluation.entities.regions import _Candidates
from evaluation.entities.regions import validate_source
from evaluation.entities.regions import missing_regions
from evaluation.entities.regions import export_final
