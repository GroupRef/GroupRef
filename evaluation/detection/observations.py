from collections import Counter
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import copy
import hashlib
import json
import math
import numpy as np


from evaluation import digest as sha


def validate_override(o, loaded, video_sha256):
    ev = o["region_override"]["evidence"]
    for path, hashkey in [
        ("run_rows_path", "run_rows_sha256"),
        ("observed_full_mask_file", "observed_full_mask_sha256"),
        ("feature_file", "feature_file_sha256"),
    ]:
        assert sha(ev[path]) == ev[hashkey]
    rows = json.loads(Path(ev["run_rows_path"]).read_text())
    rr = [
        r
        for r in rows
        if str(r["observation_id"]) == o["id"] and r["frame"] == o["frame"]
    ]
    assert len(rr) == 1
    r = rr[0]
    assert r["accepted_for_association"] and r["feature_index"] == ev["feature_index"]
    assert r["mask_file"] == ev["observed_full_mask_file"]
    assert r["mask_bbox"] == o["visible_region"]["crop_box"]
    assert r["video_sha256"] == video_sha256
    with np.load(r["mask_file"], allow_pickle=False) as z:
        (h, w) = map(int, z["shape"])
        full = np.unpackbits(z["packed"], axis=-1)[:, :w].reshape(h, w).astype(bool)
    (current, box) = loaded
    (x, y, X, Y) = box
    assert np.array_equal(current, full[y:Y, x:X])
    assert int(full.sum()) == int(current.sum())
    return dict(
        current_mask_matches_actual_feature_source=True,
        feature_file=ev["feature_file"],
        feature_index=r["feature_index"],
        source_rows_sha256=ev["run_rows_sha256"],
    )


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def observation_contract_sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    t.replace(p)


def build(
    result,
    regions,
    raw_ledger,
    graph,
    detail,
    feature_rows_path,
    feature_vectors_path,
    mask_root,
    face_root,
):
    (r, reg, raw) = (deepcopy(result), regions, raw_ledger)
    paths = dict(
        feature_rows=Path(feature_rows_path), feature_vectors=Path(feature_vectors_path)
    )
    root = Path(mask_root)
    spec = dict(
        model="current",
        sample_id="current",
        cohort="raw_video",
        video_sha256=r["video_sha256"],
    )
    face = resolve(r, graph, detail, reg, verify_files=True)
    rr = read(paths["feature_rows"])
    rr = rr["rows"] if isinstance(rr, dict) else rr
    features = {str(row["observation_id"]): row for row in rr}
    regionmap = {str(o["observation_id"]): o for o in reg["observations"]}
    anchors = {str(o["index"]): o for o in graph["body_anchors"]}
    detections = {}
    rawrows = []
    for i, x in enumerate(raw["observation_ledger"]):
        oid = (
            str(x["body_observation_index"])
            if x["role"] == "primary"
            else (
                f"S:{x['frame']}:{x['source_index']}"
                if x["role"] == "unconfirmed_secondary"
                else None
            )
        )
        if oid is not None:
            assert oid not in detections
            detections[oid] = x
        rawrows.append(
            dict(
                id=f"D:{x['frame']}:{x['source_index']}:{i}",
                canonical_observation_id=oid,
                source_row=i,
                source=deepcopy(x),
            )
        )
    primary = {str(i): int(e["id"]) for e in r["entities"] for i in e["observations"]}
    secondary = {
        str(i): int(e["id"])
        for e in r["entities"]
        for i in e.get("secondary_observations", [])
    }
    assert primary == r["body_observation_to_entity"] and secondary == r.get(
        "secondary_observation_to_entity", {}
    )
    owners = {**primary, **secondary}
    obs = []
    for oid, o in regionmap.items():
        assert oid in detections, (oid, "missing raw detection")
        x = detections[oid]
        assert x["frame"] == o["frame"]
        override = r.get("observation_region_overrides", {}).get(oid)
        region = deepcopy(override["region"] if override else o.get("region"))
        fr = deepcopy(features.get(oid))
        feature_status = "available" if fr is not None else "unavailable"
        if override and fr is not None:
            if fr.get("mask_sha256") != region.get("mask_sha256"):
                feature_status = "stale_for_selected_region"
                fr = None
        obs.append(
            dict(
                id=oid,
                source_id=o["observation_id"],
                frame=int(o["frame"]),
                role=x["role"],
                raw_box=deepcopy(o["source_box"]),
                box=effective_box(r, oid, o),
                raw_pose=deepcopy(x["detection"].get("keypoints", [])),
                pose=effective_pose(r, oid, x["detection"]),
                confidence=x["detection"].get("conf"),
                visible_region=region,
                region_status=o.get("status"),
                source_pid=anchors.get(oid, {}).get("pid"),
                feature=dict(
                    status=feature_status,
                    rows_path=str(paths["feature_rows"]),
                    vectors_path=str(paths["feature_vectors"]),
                    row=fr,
                ),
                face_ids=face["body_face_ids"].get(oid, []),
                baseline_assignment=dict(
                    entity=owners.get(oid),
                    status="assigned" if oid in owners else "unresolved",
                ),
                region_override=deepcopy(override),
                raw_detection=deepcopy(x["detection"]),
            )
        )
    assert set(owners) <= set(regionmap)
    out = dict(
        schema="person_observation_ledger_v1",
        model=spec["model"],
        sample_id=spec["sample_id"],
        video_sha256=spec["video_sha256"],
        video=reg["video"],
        width=reg["width"],
        height=reg["height"],
        fps=r["batch_receipt"]["source_fps"],
        source_root=str(root),
        face_feature_root=str(face_root),
        raw_candidates=rawrows,
        observations=obs,
        faces=face["faces"],
        baseline_assignment=dict(
            entities=deepcopy(r["entities"]),
            count=r["count"],
            N_main=r["N_main"],
            N_all=r["N_all"],
            scope=deepcopy(r.get("scope", [])),
            face_owner_map=face["face_owner_map"],
            face_body_attachments=face["face_body_attachments"],
            secondary_unresolved=deepcopy(r.get("secondary_unresolved", [])),
        ),
        shot_boundary_evidence=deepcopy(r.get("shot_boundary_evidence", {})),
        input_hashes={
            k: dict(path=str(p), sha256=observation_contract_sha(p))
            for (k, p) in paths.items()
        },
        inference_changed=False,
        reference_used=False,
        target_count_used=False,
        labels_used=False,
    )
    rebuilt_primary = {
        o["id"]: o["baseline_assignment"]["entity"]
        for o in obs
        if o["role"] == "primary" and o["baseline_assignment"]["entity"] is not None
    }
    rebuilt_secondary = {
        o["id"]: o["baseline_assignment"]["entity"]
        for o in obs
        if o["role"] != "primary" and o["baseline_assignment"]["entity"] is not None
    }
    assert rebuilt_primary == primary and rebuilt_secondary == secondary
    assert len(rawrows) == len(raw["observation_ledger"])
    assert all(
        (rawrows[i]["source"] == x for (i, x) in enumerate(raw["observation_ledger"]))
    )
    assert (
        sum((bool(e["counted"]) for e in out["baseline_assignment"]["entities"]))
        == r["count"]
        == r["N_main"]
    )
    assert len(out["baseline_assignment"]["entities"]) == r["N_all"]
    assert {
        f: v["entity"] for (f, v) in out["faces"].items() if v["entity"] is not None
    } == face["face_owner_map"]
    for f, x in out["faces"].items():
        if x["attachment_status"] == "attached":
            o = next((o for o in obs if o["id"] == x["body_observation_id"]))
            assert (
                o["frame"] == x["frame"]
                and o["baseline_assignment"]["entity"] == x["entity"]
                and (o["face_ids"] == [f])
            )
    assert all(
        (
            observation_contract_sha(p) == out["input_hashes"][k]["sha256"]
            for (k, p) in paths.items()
        )
    )
    return (
        out,
        dict(
            model=spec["model"],
            sample_id=spec["sample_id"],
            cohort=spec["cohort"],
            state="complete",
            count=r["count"],
            N_all=r["N_all"],
            raw_candidates=len(rawrows),
            observations=len(obs),
            primary=len(primary),
            secondary=len(secondary),
            unresolved=sum((o["baseline_assignment"]["entity"] is None for o in obs)),
            faces=len(face["faces"]),
            features=dict(Counter((o["feature"]["status"] for o in obs))),
            raw_roles=dict(Counter((x["source"]["role"] for x in rawrows))),
            changed=0,
        ),
    )


def export(d, o, ledger, count):
    pose_evidence = {x["pose_id"]: x for x in count["pose_assignments"]}
    pose_to_old = {pid: x["person_id"] for x in o["persons"] for pid in x["pose_ids"]}
    selected = {
        (int(f), s["pose_id"], s["source_index"]): x["person_id"]
        for x in o["persons"]
        for (f, s) in x["selected_observations"].items()
    }
    index = {(x["pid"], x["frame"]): x["index"] for x in d["body_anchors"]}
    old_to_entities = defaultdict(set)
    for x in d["body_anchors"]:
        old_to_entities[x["pid"]].add(d["body_observation_to_entity"][str(x["index"])])
    records = []
    for q in ledger:
        key = (q["frame"], q.get("physical_id"), q["source_index"])
        evidence = pose_evidence.get(q.get("physical_id"), {})
        status = "rejected"
        entity = None
        oi = None
        candidates = set()
        basis = []
        if q["status"] == "canonical":
            if key in selected:
                status = "primary"
                oi = index[selected[key], q["frame"]]
                entity = d["body_observation_to_entity"][str(oi)]
            else:
                status = "unconfirmed_secondary"
                pid = q.get("physical_id")
                if pid in pose_to_old:
                    candidates.update(old_to_entities[pose_to_old[pid]])
                    basis.append("same_formal_pose_group")
                comp = evidence.get("component")
                if comp is not None:
                    for other, x in pose_evidence.items():
                        if (
                            other != pid
                            and x.get("component") == comp
                            and x.get("accepted")
                            and (other in pose_to_old)
                        ):
                            candidates.update(old_to_entities[pose_to_old[other]])
                            basis.append("same_sam_component_hint_only")
        records.append(
            dict(
                frame=q["frame"],
                source_index=q["source_index"],
                detector_status=q["status"],
                source_physical_id=q.get("physical_id"),
                detection=q["detection"],
                support=q.get("support"),
                role=status,
                body_observation_index=oi,
                entity=entity,
                candidate_entities=sorted(candidates),
                candidate_basis=sorted(set(basis)),
                selection_evidence=evidence,
            )
        )
    counts = dict(Counter((x["role"] for x in records)))
    assert counts.get("primary", 0) == d["body_observations_preserved"]
    assert len({(x["frame"], x["source_index"]) for x in records}) == len(records)
    out = dict(
        count=d["count"],
        entities=d["entities"],
        observation_ledger=records,
        roles=counts,
        unconfirmed_secondary_is_not_new_person=True,
        physical_grouping_changed=False,
    )
    return out


def effective_box(result, oid, observation):
    override = result.get("observation_box_overrides", {}).get(str(oid))
    box = (
        override["effective_box"] if override is not None else observation["source_box"]
    )
    assert len(box) == 4 and all((math.isfinite(x) for x in box))
    assert box[0] < box[2] and box[1] < box[3]
    return list(box)


def effective_pose(result, oid, detection):
    points = deepcopy(detection.get("keypoints", []))
    override = result.get("observation_pose_overrides", {}).get(str(oid), {})
    for j in override.get("invalid_joint_indices", []):
        assert isinstance(j, int) and 0 <= j < len(
            points
        ), "Invalid excluded source joint index"
        assert len(points[j]) >= 3
        points[j][2] = 0.0
    return points


POLICY = dict(pose_conf=0.5)


def norm(v):
    return v / max(1e-12, float(np.linalg.norm(v)))


def box_ios(a, b):
    z = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return z / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def geometry(a, b):
    (x, y) = (np.asarray(a["pose"]), np.asarray(b["pose"]))
    if x.shape != (17, 3) or y.shape != (17, 3):
        return dict(n=0, median=None, maximum=None)
    good = (x[:, 2] >= POLICY["pose_conf"]) & (y[:, 2] >= POLICY["pose_conf"])
    h = max(1.0, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
    d = np.linalg.norm(x[good, :2] - y[good, :2], axis=1) / h
    return dict(
        n=int(good.sum()),
        median=float(np.median(d)) if len(d) else None,
        maximum=float(d.max()) if len(d) else None,
        torso=bool(good[[5, 6, 11, 12]].any()),
    )


class Regions:

    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def load(self, o):
        if o["id"] in self.cache:
            return self.cache[o["id"]]
        row = o["visible_region"]
        if row is None:
            self.cache[o["id"]] = None
            return None
        p = Path(row["mask_file"])
        p = p if p.is_absolute() else self.root / p
        (x, y, X, Y) = map(int, row["crop_box"])
        with np.load(p, allow_pickle=False) as z:
            key = "m" + str(row.get("mask_index", 0))
            if key in z:
                m = np.unpackbits(z[key], axis=-1)[:, : X - x].astype(bool)
            elif "packed" in z:
                (h, w) = map(int, z["shape"])
                full = (
                    np.unpackbits(z["packed"], axis=-1)[:, :w]
                    .reshape(h, w)
                    .astype(bool)
                )
                m = full[y:Y, x:X] if full.shape != (Y - y, X - x) else full
            else:
                raise ValueError("Unknown real mask encoding " + str(p))
        assert m.shape == (Y - y, X - x), (p, m.shape, row["crop_box"])
        out = (m, (x, y, X, Y))
        self.cache[o["id"]] = out
        return out

    def sample(self, o, points):
        v = self.load(o)
        if v is None:
            return None
        (m, b) = v
        q = np.rint(points - np.array(b[:2])).astype(int)
        ok = (
            (q[:, 0] >= 0)
            & (q[:, 1] >= 0)
            & (q[:, 0] < m.shape[1])
            & (q[:, 1] < m.shape[0])
        )
        hit = np.zeros(len(points), bool)
        hit[ok] = m[q[ok, 1], q[ok, 0]]
        return hit

    def overlap(self, a, b):
        (aa, bb) = (self.load(a), self.load(b))
        if aa is None or bb is None:
            return None
        (ma, ba) = aa
        (mb, bc) = bb
        (x, y) = (max(ba[0], bc[0]), max(ba[1], bc[1]))
        (X, Y) = (min(ba[2], bc[2]), min(ba[3], bc[3]))
        inter = (
            0
            if X <= x or Y <= y
            else int(
                (
                    ma[y - ba[1] : Y - ba[1], x - ba[0] : X - ba[0]]
                    & mb[y - bc[1] : Y - bc[1], x - bc[0] : X - bc[0]]
                ).sum()
            )
        )
        return inter / max(1, min(int(ma.sum()), int(mb.sum())))


def body_features(observations):
    cache = {}
    vectors = {}
    status = Counter()
    for o in observations:
        override = o.get("region_override")
        ev = override.get("evidence", {}) if override else {}
        if ev.get("feature_file"):
            p = ev["feature_file"]
            idx = ev["feature_index"]
            assert observation_contract_sha(p) == ev["feature_file_sha256"]
        elif o["feature"]["status"] == "available":
            p = o["feature"]["vectors_path"]
            idx = o["feature"]["row"]["feature_index"]
        else:
            status[o["feature"]["status"]] += 1
            continue
        if p not in cache:
            with np.load(p, allow_pickle=False) as z:
                cache[p] = z["vectors"].copy()
        v = cache[p][idx]
        assert np.isfinite(v).all() and np.linalg.norm(v) > 0
        vectors[o["id"]] = norm(v)
        status["available"] += 1
    return (vectors, dict(status))


def face_features(ledger):
    cache = Path(ledger["face_feature_root"])
    out = {}
    lookup = {}
    fa = read(cache / "face_assignments.json")
    meta = read(cache / "meta.json")
    qp = {
        int(x["q_index"]): int(x["tids"][0])
        for x in meta["slot_rows"]
        if x["q_index"] is not None
    }
    logs = {
        (int(pid), int(x["frame"])): x
        for (pid, rows) in fa["faces"].items()
        for x in rows
    }
    with np.load(cache / "identity.npz", allow_pickle=False) as z:
        for row in z["frames"]:
            info = logs.get((qp[int(row[0])], int(row[1])))
            if info is None:
                continue
            lookup[
                int(row[1]), tuple((round(float(x), 3) for x in info["face_box"]))
            ] = norm(row[5:])
    for fid, f in ledger["faces"].items():
        key = (f["frame"], tuple((round(float(x), 3) for x in f["face_box"])))
        if key in lookup:
            out[fid] = lookup[key]
        emb = f["source_observation"].get("embedding", {})
        if emb.get("available"):
            assert observation_contract_sha(emb["path"]) == emb["sha256"]
            with np.load(emb["path"], allow_pickle=False) as z:
                out[fid] = norm(z["vectors"][emb["feature_index"]])
    return out


SCHEMA = "current_person_observations_v2"


def materialize(
    result,
    regions,
    raw_ledger,
    graph,
    detail,
    feature_rows_path,
    feature_vectors_path,
    mask_root,
    face_root,
):
    (current, row) = build(
        result,
        regions,
        raw_ledger,
        graph,
        detail,
        feature_rows_path,
        feature_vectors_path,
        mask_root,
        face_root,
    )
    s = dict(model="current", sample_id="current")
    assignment = current.pop("baseline_assignment")
    current["schema"] = SCHEMA
    current["current_assignment"] = assignment
    current["raw_source_contract"] = (
        "Raw detection and evidence fields are immutable; current_* fields describe the selected result."
    )
    current["contract_receipt"] = dict(
        reference_used=False,
        target_used=False,
        labels_used=False,
        ground_truth_claim=False,
    )
    masks = Regions(current["source_root"])
    checks = []
    vectors = {}
    vector_hashes = {}
    for o in current["observations"]:
        o["current_assignment"] = o.pop("baseline_assignment")
        o["assignment_state"] = o["current_assignment"]["status"]
        o["region_purity"] = None
        o["body_visibility"] = None
        o["ownership_probability"] = None
        o["raw_feature"] = copy.deepcopy(o["feature"])
        ro = o.get("region_override") or {}
        ev = ro.get("evidence", {})
        raw = o["feature"]
        fr = raw.get("row")
        eff = dict(
            state="unavailable",
            reason=raw.get("status"),
            vectors_path=None,
            feature_index=None,
            input=None,
        )
        if o.get("visible_region") is None:
            if ev.get("feature_file"):
                raise ValueError(
                    "Feature supplied without a selected region: " + o["id"]
                )
        else:
            loaded = masks.load(o)
            assert loaded is not None
            (m, bb) = loaded
            digest = hashlib.sha256(np.packbits(m, axis=-1).tobytes()).hexdigest()
            region_input = dict(
                video_sha256=current["video_sha256"],
                frame=o["frame"],
                observation_id=o["id"],
                crop_box=list(bb),
                mask_digest=digest,
                mask_pixels=int(m.sum()),
            )
            if ev.get("feature_file"):
                proof = validate_override(o, loaded, current["video_sha256"])
                vp = ev["feature_file"]
                index = int(ev["feature_index"])
                eff = dict(
                    state="available",
                    reason="current_override_matches_actual_feature_source",
                    vectors_path=vp,
                    feature_index=index,
                    input=region_input,
                    validation=proof,
                )
            elif fr is not None and raw["status"] == "available":
                assert list(fr["crop_box"]) == list(
                    bb
                ), "Feature crop does not match selected mask"
                assert (
                    fr["frame"] == o["frame"] and str(fr["observation_id"]) == o["id"]
                )
                assert fr["mask_sha256"] == digest, "Feature belongs to a stale region"
                vp = raw["vectors_path"]
                index = int(fr["feature_index"])
                eff = dict(
                    state="available",
                    reason="mask_digest_and_source_row_equal",
                    vectors_path=vp,
                    feature_index=index,
                    input=region_input,
                )
            else:
                eff.update(
                    state="needs_refresh",
                    reason="selected_region_has_no_verified_embedding",
                    input=region_input,
                )
            if eff["state"] == "available":
                p = eff["vectors_path"]
                if p not in vectors:
                    with np.load(p, allow_pickle=False) as z:
                        vectors[p] = z["vectors"].copy()
                    vector_hashes[p] = observation_contract_sha(p)
                v = vectors[p][eff["feature_index"]]
                assert np.isfinite(v).all() and np.linalg.norm(v) > 0
                eff["vectors_sha256"] = vector_hashes[p]
            checks.append(
                dict(
                    observation_id=o["id"],
                    frame=o["frame"],
                    state=eff["state"],
                    input=region_input,
                )
            )
        o["effective_feature"] = eff
        if eff["state"] != "available":
            o["feature"] = {**raw, "status": eff["state"], "row": None}
    owners = {
        **assignment_owner(assignment, "observations"),
        **assignment_owner(assignment, "secondary_observations"),
    }
    assert owners == {
        o["id"]: o["current_assignment"]["entity"]
        for o in current["observations"]
        if o["assignment_state"] == "assigned"
    }
    for fid, f in current["faces"].items():
        if f["attachment_status"] == "attached":
            oid = f["body_observation_id"]
            assert owners[oid] == f["entity"]
    current["feature_receipt"] = dict(
        states=dict(
            Counter((o["effective_feature"]["state"] for o in current["observations"]))
        ),
        selected_masks=len(checks),
        source_vector_hashes=vector_hashes,
    )
    current["inference_changed"] = False
    summary = dict(
        model=s["model"],
        sample_id=s["sample_id"],
        state="complete",
        raw_candidates=len(current["raw_candidates"]),
        observations=len(current["observations"]),
        faces=len(current["faces"]),
        assigned=len(owners),
        unresolved=sum(
            (o["assignment_state"] == "unresolved" for o in current["observations"])
        ),
        features=current["feature_receipt"]["states"],
        N_all=assignment["N_all"],
        N_main=assignment["N_main"],
    )
    return (current, summary)


def assignment_owner(assignment, field):
    result = {}
    for e in assignment["entities"]:
        for oid in e.get(field, []):
            assert str(oid) not in result, "Non-exclusive observation ownership"
            result[str(oid)] = e["id"]
    return result


def physical_export_export(result, ledger):
    if result["video_sha256"] != ledger["video_sha256"]:
        raise ValueError("Result and physical evidence refer to different videos")
    canonical = set(ledger["canonical_observation_ids"])
    owners = {
        str(k): int(v)
        for (k, v) in {
            **result["body_observation_to_entity"],
            **result.get("secondary_observation_to_entity", {}),
        }.items()
    }
    observations = {o["id"]: o for o in ledger["observations"]}
    persons = []
    for entity in result["entities"]:
        if not entity["counted"]:
            continue
        candidates = [
            o
            for (oid, o) in observations.items()
            if oid in canonical and owners.get(oid) == entity["id"]
        ]
        (frames, selected) = ({}, {})
        for observation in sorted(
            candidates,
            key=lambda o: (
                o["role"] != "primary",
                -float(o.get("confidence") or 0),
                str(o["source_id"]),
            ),
        ):
            frame = str(observation["frame"])
            if frame in frames:
                continue
            if observation["current_assignment"]["entity"] != entity["id"]:
                raise ValueError("Stale observation ownership")
            box = observation["box"]
            if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Invalid observed box")
            frames[frame] = copy.deepcopy(box)
            selected[frame] = observation["id"]
        if not frames:
            raise ValueError("Counted entity has no canonical observation")
        persons.append(
            dict(
                person_id=entity["id"],
                frames=frames,
                observation_ids=selected,
                pose_ids=sorted({str(o["source_pid"]) for o in candidates}),
            )
        )
    if len(persons) != result["count"] or len(persons) != result["N_main"]:
        raise ValueError("Physical export disagrees with entity count")
    return dict(
        video=ledger["video"],
        video_sha256=ledger["video_sha256"],
        frame_count=int(result["batch_receipt"]["source_frame_count"]),
        person_count=len(persons),
        persons=persons,
        interpolated_frames=0,
    )


def validate(out):
    out = Path(out)
    o = json.load(open(out / "observations.json"))
    reg = json.load(open(out / "REGIONS.json"))
    z = np.load(out / "regions.npz")
    packed = z["packed"]
    (H, W) = map(int, z["shape"])
    z.close()
    frames = {}
    ids = set()
    keys = set()
    for p in o["persons"]:
        assert p["person_id"] not in ids, "Repeated entity ID"
        ids.add(p["person_id"])
        for f, b in p["frames"].items():
            assert (
                len(b) == 4 and np.isfinite(b).all() and (b[2] > b[0]) and (b[3] > b[1])
            ), ("Invalid bbox", p["person_id"], f, b)
            keys.add(f"{p['person_id']}/{f}")
    unavailable = {v["key"] for v in reg["unavailable_regions"]}
    assert keys == set(reg["index"]) | unavailable, "Region accounting mismatch"
    assert not set(reg["index"]) & unavailable
    assert len(packed) == len(reg["index"])
    used = set()
    for k, v in reg["index"].items():
        row = v["row"]
        assert row not in used, "Shared row"
        used.add(row)
        assert 0 <= row < len(packed)
        frames.setdefault(k.split("/")[1], []).append(row)
    for f, rows in frames.items():
        seen = np.zeros(packed.shape[1:], dtype="uint8")
        for row in rows:
            assert not np.bitwise_and(seen, packed[row]).any(), (
                "Shared physical pixels",
                f,
            )
            seen |= packed[row]
    assert o["person_count"] == sum(
        (p.get("role", "main") == "main" for p in o["persons"])
    )
    assert not o["standard_pending"], o["standard_pending"]
    return {
        "regions": len(packed),
        "unavailable_regions": len(unavailable),
        "validated": True,
    }


from evaluation.detection.face_tracking import resolve
