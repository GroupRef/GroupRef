from collections import defaultdict
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import json
import math
import numpy as np


def source_pairs(person):
    routes = person.get("frame_sources")
    if routes is not None:
        if set(routes) != set(person["frames"]):
            raise ValueError("Incomplete source routes")
        return {
            (int(r["source_person"]), int(f))
            for (f, rows) in routes.items()
            for r in rows
        }
    return {
        (int(person.get("source_person_id", person["person_id"])), int(f))
        for f in person["frames"]
    }


def route_evidence(person, parent_query, face_frames, clothing_records):
    pairs = source_pairs(person)
    ff = np.asarray(face_frames)
    selected = []
    for parent, frame in sorted(pairs):
        q = parent_query.get(parent)
        if q is not None:
            selected.extend(ff[(ff[:, 0] == q) & (ff[:, 1] == frame)])
    rows = np.asarray(selected).reshape(-1, ff.shape[1]).copy()
    if len(set(rows[:, 1])) != len(rows):
        raise ValueError("Duplicate simultaneous faces need explicit resolution")
    clothes = sorted(
        (r for r in clothing_records if (int(r["track"]), int(r["frame"])) in pairs),
        key=lambda r: r["frame"],
    )
    if len({r["frame"] for r in clothes}) != len(clothes):
        raise ValueError("Duplicate simultaneous clothing needs explicit resolution")
    return (rows, clothes)


def face_vector(
    person, rows, parent_query, all_frames, queries, min_frames=3, min_px=20, soft_px=80
):
    if len(rows) < min_frames or rows[:, 3].max() < min_px:
        return None
    parents = {p for (p, f) in source_pairs(person)}
    if len(parents) == 1:
        q = parent_query.get(next(iter(parents)))
        if q is not None and len(rows) == len(all_frames[all_frames[:, 0] == q]):
            return queries[q].copy()
    w = rows[:, 4] * np.minimum(1.0, rows[:, 3] / soft_px)
    v = (rows[:, 5:] * w[:, None]).sum(0)
    norm = np.linalg.norm(v)
    if not np.isfinite(v).all() or norm <= 1e-12:
        raise ValueError("Invalid face aggregate")
    return v / norm


def assign(F, C):
    (n, k) = F.shape
    w = 0.25 * np.isfinite(F) + 0.75 * np.isfinite(C)
    S = np.divide(
        0.25 * np.nan_to_num(F) + 0.75 * np.nan_to_num(C),
        w,
        out=np.full_like(F, np.nan),
        where=w > 0,
    )
    bonus = 2 * k + 1
    A = np.concatenate(
        [np.where(np.isfinite(S), bonus + S, -1000000000.0).T, np.zeros((k, k))], axis=1
    )
    (ii, jj) = linear_sum_assignment(-A)
    mp = [-1] * k
    for i, j in zip(ii, jj):
        if j < n and np.isfinite(S[j, i]):
            mp[i] = int(j)
    return (mp, S)


def temporal(rows, total, delta):
    good = rows[(rows[:, 3] >= 20) & (rows[:, 4] >= 0.5)]
    out = {
        "observations": len(rows),
        "quality_frames": len(good),
        "value": None,
        "p10": None,
        "pair_count": 0,
        "reason": None,
    }
    if len(good) < 3:
        out["reason"] = "few_quality_frames"
        return out
    span = float(np.ptp(good[:, 1])) / max(1, total - 1)
    out["span_fraction"] = span
    if span < 0.4:
        out["reason"] = "short_span"
        return out
    vec = good[:, 5:]
    norm = np.linalg.norm(vec, axis=1)
    if not np.isfinite(vec).all() or (norm <= 1e-12).any():
        raise ValueError("Invalid vector")
    vec = vec / norm[:, None]
    (i, j) = np.triu_indices(len(good), 1)
    mask = abs(good[i, 1] - good[j, 1]) >= delta * max(1, total - 1)
    (i, j) = (i[mask], j[mask])
    out["pair_count"] = len(i)
    if len(i) < 3:
        out["reason"] = "few_long_gap_pairs"
        return out
    sims = np.einsum("ij,ij->i", vec[i], vec[j])
    out.update(value=float(sims.mean()), p10=float(np.quantile(sims, 0.1)))
    return out


WEIGHTS = dict(
    Face=20,
    IDCov=9,
    Count=10,
    TempID=10,
    Garment=5,
    IQ=0.08,
    Aes=0.8,
    Action=1,
    Other=1,
)


def aggregate(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["model"]].append(row)
    outputs = []
    for model, rows in sorted(groups.items()):
        result = {"model": model, "N": len(rows)}
        for metric in WEIGHTS:
            key = "CountErr" if metric == "Count" else metric
            values = [r[key] for r in rows if r.get(key) is not None]
            if any(
                (
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or (not math.isfinite(v))
                    for v in values
                )
            ):
                raise ValueError("Metrics must be finite numbers or null")
            if metric == "Count" and any((v < 0 for v in values)):
                raise ValueError("CountErr cannot be negative")
            value = sum(values) / len(values) if values else None
            result[metric] = (
                1 / (1 + value) if metric == "Count" and value is not None else value
            )
            result[metric + "_n"] = len(values)
        result["Total"] = (
            sum((result[k] * w for (k, w) in WEIGHTS.items()))
            if all((result[k] is not None for k in WEIGHTS))
            else None
        )
        outputs.append(result)
    return outputs


def score_features(case, reference_npz, quality_json):
    case = Path(case)
    read = lambda p: json.loads(Path(p).read_text())
    obs = read(case / "observations.json")
    people = obs["persons"]
    if any((p.get("role", "main") != "main" for p in people)):
        raise ValueError("Expected final main entities only")
    meta = read(case / "features/meta.json")
    records = read(case / "clothing.json")["records"]
    pq = {
        int(x["tids"][0]): int(x["q_index"])
        for x in meta["slot_rows"]
        if x["q_index"] is not None
    }
    with np.load(case / "features/identity.npz", allow_pickle=False) as z:
        ff = z["frames"]
        queries = z["queries"]
        refs = z["refs"]
    with np.load(reference_npz, allow_pickle=False) as z:
        rv = z["vectors"]
        valid = z["valid"]
    k = len(refs)
    if (
        not k
        or rv.ndim != 2
        or len(rv) != k
        or (valid.shape != (k,))
        or (valid.dtype != np.bool_)
    ):
        raise ValueError("Invalid ordered reference arrays")
    if not np.isfinite(rv).all() or not np.allclose(
        np.linalg.norm(rv[valid], axis=1), 1, atol=0.001
    ):
        raise ValueError("Invalid reference vectors")
    face = np.full((len(people), k), np.nan)
    gar = face.copy()
    times = []
    for i, p in enumerate(people):
        (fr, cr) = route_evidence(p, pq, ff, records)
        v = face_vector(p, fr, pq, ff, queries)
        if v is not None:
            face[i] = v @ refs.T
        if cr:
            gar[i] = np.median([np.asarray(x["descriptor"]) @ rv.T for x in cr], axis=0)
        times.append(
            dict(person_id=p["person_id"], **temporal(fr, obs["frame_count"], 0.2))
        )
    gar[:, ~valid] = np.nan
    (mapping, _) = assign(face, gar)

    def scored(a):
        values = [
            float(a[q, j]) if q >= 0 and np.isfinite(a[q, j]) else None
            for (j, q) in enumerate(mapping)
        ]
        good = [x for x in values if x is not None]
        return dict(
            per_reference=values,
            conditional=float(np.mean(good)) if good else None,
            coverage=len(good) / k,
            measured=len(good),
            slots=k,
        )

    (fs, gs) = (scored(face), scored(gar))
    values = [x["value"] for x in times if x["value"] is not None]
    n = len(people)
    err = abs(n - k) / k
    quality = read(quality_json)
    for field in ["MUSIQ", "AesCrop"]:
        if (
            isinstance(quality.get(field), bool)
            or not isinstance(quality.get(field), (int, float))
            or (not np.isfinite(quality[field]))
        ):
            raise ValueError("Missing or invalid quality measurement: " + field)
    return dict(
        protocol=(
            "groupref-v1"
            if str(obs.get("algorithm_version", "")).startswith("final")
            else "base_refined+C2"
        ),
        count=n,
        k=k,
        person_for_ref=[people[q]["person_id"] if q >= 0 else None for q in mapping],
        Face=fs,
        Garment=gs,
        IDCov=sum((v is not None and v >= 0.1 for v in fs["per_reference"])) / k,
        Count=dict(
            status="valid",
            count=n,
            target=k,
            scope="legacy_main",
            signed_error=n - k,
            absolute_error=abs(n - k),
            relative_error=err,
            exact=int(n == k),
            over_count=max(n - k, 0),
            under_count=max(k - n, 0),
        ),
        TempID=dict(
            person_equal_conditional=float(np.mean(values)) if values else None,
            coverage=len(values) / len(people) if people else None,
            entities=times,
            protocol="intra_entity_gap_0.2",
        ),
        IQ=quality["MUSIQ"],
        Aes=quality["AesCrop"],
    )


def export_feature_case(case, reference_npz, quality_json, destination):
    import os
    import shutil
    import tempfile

    case = Path(case)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    baseline = score_features(case, reference_npz, quality_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".features-", dir=destination.parent))
    read = lambda p: json.loads(Path(p).read_text())
    write = lambda p, v: p.write_text(json.dumps(v, allow_nan=False))
    try:
        (stage / "features").mkdir()
        obs = read(case / "observations.json")
        persons = [
            {
                k: p[k]
                for k in [
                    "person_id",
                    "role",
                    "frames",
                    "source_person_id",
                    "frame_sources",
                ]
                if k in p
            }
            for p in obs["persons"]
        ]
        write(
            stage / "observations.json",
            dict(persons=persons, frame_count=obs["frame_count"]),
        )
        write(
            stage / "features/meta.json",
            dict(
                slot_rows=[
                    {k: r[k] for k in ["tids", "q_index"]}
                    for r in read(case / "features/meta.json")["slot_rows"]
                ]
            ),
        )
        write(
            stage / "clothing.json",
            dict(
                records=[
                    {k: r[k] for k in ["track", "frame", "descriptor"]}
                    for r in read(case / "clothing.json")["records"]
                ]
            ),
        )
        with np.load(case / "features/identity.npz", allow_pickle=False) as z:
            np.savez_compressed(
                stage / "features/identity.npz",
                **{k: z[k] for k in ["frames", "queries", "refs"]}
            )
        with np.load(reference_npz, allow_pickle=False) as z:
            np.savez_compressed(
                stage / "references.npz", vectors=z["vectors"], valid=z["valid"]
            )
        q = read(quality_json)
        write(stage / "quality.json", {k: q[k] for k in ["MUSIQ", "AesCrop"]})
        current = score_features(
            stage, stage / "references.npz", stage / "quality.json"
        )
        if baseline != current:
            raise ValueError("Exported evidence changed metric values")
        write(
            stage / "EXPORT_VALIDATED.json",
            dict(
                schema="feature-case-v1",
                exact_score_parity=True,
                contains_quality_measurements=True,
                performs_extraction=False,
            ),
        )
        os.rename(stage, destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return current

