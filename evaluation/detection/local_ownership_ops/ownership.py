from collections import Counter
from collections import OrderedDict
from collections import defaultdict
from pathlib import Path
import argparse
import copy
import hashlib
import json
import numpy as np

from evaluation.ops import box_area as area

from evaluation.ops import intersection_area as intersection


def iou(a, b):
    i = intersection(a, b)
    return i / max(1, area(a) + area(b) - i)


def head(o, b):
    k = np.array(o["keypoints"])[:3]
    k = k[k[:, 2] >= 0.5, :2]
    return len(k) >= 2 and bool(
        (
            (k[:, 0] >= b[0])
            & (k[:, 0] <= b[2])
            & (k[:, 1] >= b[1])
            & (k[:, 1] <= b[3])
        ).all()
    )


def audit(initial_dir, face_evidence):
    root = Path(initial_dir)
    observed = json.loads((root / "candidate_observations.json").read_text())
    pose = json.loads((root / "pose.json").read_text())
    fa = json.loads((Path(face_evidence) / "face_assignments.json").read_text())
    ledger = pose["tracks"]["detection_ledger"]
    idx = {
        (x["frame"], x["physical_id"], x["source_index"]): x["detection"]
        for x in ledger
        if x["status"] == "canonical"
    }
    obs = defaultdict(list)
    faces = defaultdict(list)
    for p in observed["persons"]:
        for fs, s in p["selected_observations"].items():
            obs[int(fs)].append(
                dict(idx[int(fs), s["pose_id"], s["source_index"]], pid=p["person_id"])
            )
    for f in sorted(
        [x for rows in fa["faces"].values() for x in rows if x["det"] >= 0.5],
        key=lambda f: -f["det"],
    ):
        if all((iou(f["face_box"], b) < 0.5 for b in faces[f["frame"]])):
            faces[f["frame"]].append(f["face_box"])
    counts = Counter()
    records = []
    face_nodes = []
    with_masks = True
    for frame, items in sorted(obs.items()):
        fs = faces[frame]
        candidates = defaultdict(list)
        mask_failure = []
        if with_masks and fs:
            for direction in ("forward", "backward"):
                path = root / direction / "masks" / f"{frame:05d}.npz"
                if not path.exists():
                    raise FileNotFoundError(path)
                with np.load(path) as z:
                    (h, w) = (int(z["shape"][1]), int(z["shape"][2]))
                    for i, mid in enumerate(z["ids"]):
                        bits = np.unpackbits(z["packed"][i], axis=-1)[..., :w]
                        covered = []
                        ratios = []
                        for b in fs:
                            (x, y, X, Y) = (
                                max(0, int(b[0])),
                                max(0, int(b[1])),
                                min(w, int(np.ceil(b[2]))),
                                min(h, int(np.ceil(b[3]))),
                            )
                            ratio = (
                                float(bits[y:Y, x:X].mean()) if X > x and Y > y else 0.0
                            )
                            ratios.append(ratio)
                        covered = [j for (j, s) in enumerate(ratios) if s >= 0.7]
                        counts["masks_examined"] += 1
                        if len(covered) > 1:
                            counts["multi_face_masks"] += 1
                        if len(covered) == 1:
                            j = covered[0]
                            candidates[j].append(
                                dict(
                                    direction=direction,
                                    mask_id=int(mid),
                                    face_support=ratios[j],
                                    area=int(bits.sum()),
                                )
                            )
        for j, b in enumerate(fs):
            face_nodes.append(
                dict(
                    frame=frame,
                    face=j,
                    box=b,
                    mask_candidates=candidates[j],
                    mask_input_missing=mask_failure,
                )
            )
        for o in items:
            contained = [
                j
                for (j, b) in enumerate(fs)
                if intersection(b, o["box"]) / max(1, area(b)) >= 0.8
            ]
            hits = [j for j in contained if head(o, fs[j])]
            state = (
                "unique_head"
                if len(hits) == 1
                else "ambiguous_head" if hits else "no_head_evidence"
            )
            counts["observations"] += 1
            counts[state] += 1
            counts["multi_face_boxes"] += int(len(contained) > 1)
            row = dict(
                frame=frame,
                pid=o["pid"],
                state=state,
                visible_faces=len(contained),
                head_faces=hits,
            )
            if with_masks:
                cc = candidates[hits[0]] if len(hits) == 1 else []
                row.update(mask_candidates=cc, mask_input_missing=mask_failure)
                counts["single_face_mask_available"] += int(bool(cc))
                counts["multiple_mask_candidates"] += int(len(cc) > 1)
            records.append(row)
    return dict(counts=dict(counts), records=records, face_nodes=face_nodes)


SCHEMA = "sam31_ownership_dependencies_v1"
QUALITY = {
    "min_body_support": 0.8,
    "min_owned_face_core_support": 0.7,
    "max_foreign_face_core_capture": 0.05,
    "max_foreign_positive_point_capture": 0.0,
    "max_competing_mask_intersection_over_smaller": 0.1,
}
REASON_KIND = {
    "distributed_garment_patch_evidence": "patch",
    "existing_video_face_identity_with_corrected_body_attachment": "existing_face",
    "independent_video_memory_single_frame_bridge_between_confirmed_owners": "temporal",
}


def read(path):
    return json.loads(Path(path).read_text())


from evaluation import digest as sha


def objsha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def checked(ref):
    assert set(ref) == {
        "path",
        "sha256",
    }, "Proof reference must have exactly path and sha256"
    assert sha(ref["path"]) == ref["sha256"], ("Proof hash mismatch", ref["path"])
    return read(ref["path"])


def no_evidence(row):
    return {k: v for (k, v) in row.items() if k != "evidence"}


def keyed(rows, key):
    out = {str(r[key]): r for r in rows}
    assert len(out) == len(rows), "Duplicate dependency decision"
    return out


def full_mask(observation, ledger):
    row = observation["visible_region"]
    assert row is not None
    p = Path(row["mask_file"])
    p = p if p.is_absolute() else Path(ledger["source_root"]) / p
    if row.get("mask_sha256"):
        assert sha(p) == row["mask_sha256"]
    (x, y, X, Y) = map(int, row["crop_box"])
    full = np.zeros((ledger["height"], ledger["width"]), bool)
    with np.load(p, allow_pickle=False) as z:
        key = "m" + str(row.get("mask_index", 0))
        if key in z:
            m = np.unpackbits(z[key], axis=-1)[:, : X - x].astype(bool)
        else:
            (hh, ww) = map(int, z["shape"])
            m = np.unpackbits(z["packed"], axis=-1)[:, :ww].reshape(hh, ww).astype(bool)
            if m.shape == full.shape:
                m = m[y:Y, x:X]
    assert m.shape == (Y - y, X - x)
    full[y:Y, x:X] = m
    return full


def digest(mask):
    return hashlib.sha256(np.packbits(mask, axis=-1).tobytes()).hexdigest()


def expected_face_index(fid, result, ledger):
    f = ledger["faces"][fid]
    if f["namespace"] == "canonical_face":
        return int(fid.rsplit("/", 1)[-1])
    return int(result["additional_face_observations"][fid]["source"]["face_index"])


def geometry(ref, oid, obs, ledger, contract):
    q = checked(ref)
    assert q["schema"] == "independent_sam31_geometry_validation_v1"
    assert (
        q.get("adoption_ready") is True
    ), "Geometry numbers do not resolve pending visual/ownership review"
    assert q["quality"] == QUALITY, "Geometry thresholds changed"
    assert sha(q["geometry_implementation"]) == q["geometry_sha256"]
    rows = [
        r
        for r in q["rows"]
        if str(r["observation_id"]) == oid and r["frame"] == obs["frame"]
    ]
    assert len(rows) == 1
    r = rows[0]
    assert (
        r["accepted"] is True
        and r.get("accepted_for_installation") is True
        and (not r["rejections"])
        and (r["video_sha256"] == ledger["video_sha256"])
    )
    assert r["body_support"] >= 0.8
    if r["negative_point_capture"] is None:
        plan = checked(r["negative_point_source"])
        plans = [
            p
            for p in plan["plans"]
            if p["model"] == ledger["model"]
            and p["sample_id"] == ledger["sample_id"]
            and (p["video_sha256"] == ledger["video_sha256"])
        ]
        tasks = [
            t
            for p in plans
            for t in p["tasks"]
            if str(t["observation_id"]) == oid and t["frame"] == obs["frame"]
        ]
        assert (
            len(tasks) == 1 and tasks[0]["negative_points"] == []
        ), "Missing negative-point measurement without proof of an empty task"
    else:
        assert r["negative_point_capture"] <= 0
    assert all((x["core"] >= 0.7 for x in r["owned_face_coverage"]))
    assert all((x["core"] <= 0.05 for x in r["foreign_face_coverage"]))
    assert all(
        (x["intersection_over_smaller"] <= 0.1 for x in r["sameframe_competition"])
    )
    assert sha(r["mask_path"]) == r["mask_sha256"]
    with np.load(r["mask_path"], allow_pickle=False) as z:
        (hh, ww) = map(int, z["shape"])
        m = np.unpackbits(z["packed"], axis=-1)[:, :ww].reshape(hh, ww).astype(bool)
    actual = full_mask(obs, ledger)
    assert np.array_equal(m, actual), "Ownership proof uses another mask"
    source = obs["visible_region"]["mask_source"]
    assert source["checkpoint_sha256"] == contract["checkpoint"]["sha256"]
    assert not source.get("model", "").lower().startswith("sam2")
    return (r, digest(actual))


def patch(ref, oid, obs, owner, ledger, mask_digest):
    p = checked(ref)
    assert (
        p["model"] == ledger["model"]
        and p["sample_id"] == ledger["sample_id"]
        and (p["video_sha256"] == ledger["video_sha256"])
    )
    assert (
        not p["reference_used"]
        and (not p["target_count_used"])
        and (not p["labels_used"])
    )
    assert sha(p["input_ledger"]) == p["input_ledger_sha256"]
    assert sha(p["regions_path"]) == p["regions_sha256"]
    rows = [
        x
        for x in p["results"]
        if str(x["observation_id"]) == oid and x["frame"] == obs["frame"]
    ]
    assert len(rows) == 1
    r = rows[0]
    assert r["patch_gate_passed"] is True and r["best_legal"] == owner
    q = [
        (i, x)
        for (i, x) in enumerate(p["features"])
        if x["role"] == "query"
        and str(x["observation_id"]) == oid
        and (x["frame"] == obs["frame"])
    ]
    assert len(q) == 1
    (i, q) = q[0]
    assert q["source_mask_digest"] == mask_digest, "Patch query uses stale region"
    assert (
        q["source_pose_sha256"]
        == hashlib.sha256(json.dumps(obs["pose"]).encode()).hexdigest()
    )
    assert sha(Path(ref["path"]).parent / f"feature_{i:03d}.npz") == q["feature_sha256"]
    rank = sorted(
        [x for x in r["scores"] if x["legal"] and x["positive_score"] is not None],
        key=lambda x: -x["positive_score"],
    )
    assert rank and rank[0]["entity"] == owner
    assert rank[0]["positive_prototypes"] >= 2 and rank[0]["positive_score"] >= 0.7
    assert (
        len(rank) == 1 or rank[0]["positive_score"] - rank[1]["positive_score"] >= 0.06
    )
    positives = [x for x in rank[0]["comparisons"] if x.get("positive")]
    assert len(positives) == rank[0]["positive_prototypes"]
    assert (
        abs(
            float(np.median([x["median_inlier_cos"] for x in positives]))
            - rank[0]["positive_score"]
        )
        < 1e-09
    )
    return {
        "query_mask_digest": mask_digest,
        "owner": owner,
        "positive_prototypes": len(positives),
    }


def temporal(ref, oid, obs, owner, ledger, contract, mask_digest):
    a = checked(ref)
    assert a["video_sha256"] == ledger["video_sha256"]
    dep = a["sam31_active_dependencies"]
    assert dep["schema"] == "sam31_closure_inputs_v1"
    assert (
        dep["video_sha256"] == ledger["video_sha256"]
        and dep["mask_digests"][oid] == mask_digest
    )
    assert dep["temporal_runs"] and dep["geometry"] and dep["patch"]
    for source in dep["geometry"] + dep["patch"]:
        checked(source)
    for source in dep["temporal_runs"]:
        run = checked(source)
        assert run["state"] == "complete" and (not run.get("failures", 0))
        assert (
            run["model_family"] == "SAM3.1-multiplex"
            and run["video_sha256"] == ledger["video_sha256"]
        )
        assert run["checkpoint"]["sha256"] == contract["checkpoint"]["sha256"]
        assert sha(run["checkpoint"]["path"]) == contract["checkpoint"]["sha256"]
        assert run["SAM21_loaded"] is False and run["SAM21_fallback"] is False
    for path, want in a["sources"].items():
        assert sha(path) == want
    rows = [b for b in a["bridges"] if str(b["candidate_observation_id"]) == oid]
    assert len(rows) == 1
    b = rows[0]
    assert b["accepted"] is True and b["left_entity"] == b["right_entity"] == owner
    byid = {o["id"]: o for o in ledger["observations"]}
    (left, right) = (str(b["left_observation_id"]), str(b["right_observation_id"]))
    assert (
        byid[left]["frame"] < obs["frame"] < byid[right]["frame"]
        and byid[right]["frame"] - byid[left]["frame"] == 2
    )
    for endpoint in [left, right]:
        assert dep["mask_digests"][endpoint] == digest(
            full_mask(byid[endpoint], ledger)
        )
    for endpoint in ["left", "right"]:
        assert (
            b["endpoint_eligibility"][endpoint]["eligible"]
            and b["endpoint_eligibility"][endpoint]["entity"] == owner
        )
    assert (
        not b["conflicts"] and (not b["rejections"]) and (not b["sameframe_occupied"])
    )
    assert b["unique_passing_middle"] and (
        not b["legacy_bidirectional_candidate_used_for_selection"]
    )
    passed = [
        str(r["candidate_observation_id"])
        for r in b["middle_candidate_trials"]
        if r["accepted"]
    ]
    assert passed == [oid]
    closes = 0
    for name, d in b["directions"].items():
        if not d["eligible"]:
            continue
        assert d["checks"], "Eligible temporal direction has no actual checks"
        accepted = []
        for step in d["checks"]:
            assert sha(step["prediction_mask_file"]) == step["prediction_mask_sha256"]
            gates = step["gates"]
            numeric = {
                "prediction_purity": step["prediction_purity"] is not None
                and step["prediction_purity"] >= 0.8,
                "observation_coverage": step["observation_coverage"] is not None
                and step["observation_coverage"] >= 0.3,
                "margin": step["margin"] is not None and step["margin"] >= 0.25,
                "body_support": step["body_support"] is not None
                and step["body_support"] >= 0.6,
                "foreign_head": step["max_foreign_face_capture"] is not None
                and step["max_foreign_face_capture"] <= 0.05,
            }
            assert all(
                (gates[k] == v for (k, v) in numeric.items())
            ), "Temporal accepted flags contradict recorded measurements"
            assert step["accepted"] == all(gates.values())
            accepted.append(step["accepted"])
        assert d["passed"] == all(accepted)
        if d["passed"]:
            closes += 1
        else:
            failed = {k for s in d["checks"] for (k, v) in s["gates"].items() if not v}
            assert (
                failed
                and failed <= {"prediction_purity", "margin"}
                and d["mixed_mask_warning"]
            )
    assert closes >= 1
    return {"left": left, "middle": oid, "right": right, "owner": owner}


def validate_dependencies(result, ledger, contract, expected_baseline_path=None):
    receipt = result.get("sam31_dependency_revalidation")
    assert isinstance(receipt, dict), "Missing ownership dependency revalidation"
    assert (
        receipt["schema"] == SCHEMA
        and receipt["video_sha256"] == ledger["video_sha256"] == result["video_sha256"]
    )
    b = receipt["baseline"]
    assert (
        sha(b["result_path"]) == b["result_sha256"]
        and sha(b["ledger_path"]) == b["ledger_sha256"]
    )
    if expected_baseline_path is not None:
        assert (
            Path(b["result_path"]).resolve() == Path(expected_baseline_path).resolve()
        )
    previous = read(b["result_path"])
    oldledger = read(b["ledger_path"])
    assert oldledger["contract_receipt"]["result_sha256"] == b["result_sha256"]
    assert oldledger["video_sha256"] == ledger["video_sha256"]
    replaced = set(map(str, result["sam31_replacement_receipt"]["observations"]))
    assert replaced and replaced == set(receipt["replaced_observations"])
    oldobs = {o["id"]: o for o in oldledger["observations"]}
    obs = {o["id"]: o for o in ledger["observations"]}
    assert set(obs) == set(oldobs) and replaced <= set(obs)
    assert replaced == {
        oid
        for (oid, o) in oldobs.items()
        if str((o.get("visible_region") or {}).get("mask_source", {}).get("model", ""))
        .lower()
        .startswith("sam2")
    }, "Replacement set omits an active old-model region"
    for oid in obs:
        for k in ["frame", "raw_box", "raw_pose", "raw_detection"]:
            assert obs[oid].get(k) == oldobs[oid].get(k), (oid, k)
        assert obs[oid].get("pose") == oldobs[oid].get("pose"), (
            oid,
            "Effective pose changed during evidence replacement",
        )
    oldtrans = keyed(
        previous.get("ownership_followup", {}).get("transfers", []), "observation_id"
    )
    currenttrans = keyed(
        result.get("ownership_followup", {}).get("transfers", []), "observation_id"
    )
    assert set(oldtrans) == set(currenttrans)
    for oid in oldtrans:
        assert no_evidence(currenttrans[oid]) == no_evidence(
            oldtrans[oid]
        ), "Identity transfer decision changed"
    oldatt = previous.get("face_body_attachments", {})
    att = result.get("face_body_attachments", {})
    assert set(oldatt) == set(att)
    for fid in oldatt:
        assert no_evidence(oldatt[fid]) == no_evidence(
            att[fid]
        ), "Face attachment decision changed"
    needs = set(oldtrans) & replaced
    tr = keyed(receipt["transfers"], "observation_id")
    assert set(tr) == needs
    neededfaces = {
        fid for (fid, r) in oldatt.items() if str(r["observation_id"]) in replaced
    }
    fa = keyed(receipt["face_attachments"], "face_id")
    assert set(fa) == neededfaces
    owner = {
        **result["body_observation_to_entity"],
        **result.get("secondary_observation_to_entity", {}),
    }
    geo = {}
    rows = []

    def geo_for(oid, ref):
        cache = (oid, ref["path"], ref["sha256"])
        if cache not in geo:
            geo[cache] = geometry(ref, oid, obs[oid], ledger, contract)
        return geo[cache]

    oldpose = previous.get("observation_pose_overrides", {})
    newpose = result.get("observation_pose_overrides", {})
    assert set(oldpose) == set(newpose), "Pose override observation set changed"
    needs_pose = {
        oid
        for (oid, r) in oldpose.items()
        if oid in replaced and "region_mask_file" in r
    }
    pose_receipts = keyed(
        result.get("sam31_pose_region_revalidation", []), "observation_id"
    )
    assert (
        set(pose_receipts) == needs_pose
    ), "Pose-region provenance revalidation missing or extraneous"
    allowed_geometry = [r["geometry"] for r in list(tr.values()) + list(fa.values())]
    for oid, before in oldpose.items():
        after = newpose[oid]
        if oid not in needs_pose:
            assert after == before, "Unrelated pose evidence changed"
            continue
        source_fields = {"region_mask_file", "region_mask_sha256"}
        assert {k: v for (k, v) in before.items() if k not in source_fields} == {
            k: v for (k, v) in after.items() if k not in source_fields
        }, "Pose semantics changed with region provenance"
        prior = oldobs[oid]["visible_region"]
        now = obs[oid]["visible_region"]
        pr = pose_receipts[oid]
        assert (
            before["region_mask_file"] == prior["mask_file"]
            and before["region_mask_sha256"] == prior["mask_sha256"]
        ), "Old pose provenance was not its own region"
        assert (
            after["region_mask_file"] == now["mask_file"]
            and after["region_mask_sha256"] == now["mask_sha256"]
        ), "Active pose evidence uses stale region"
        expected = dict(
            observation_id=oid,
            frame=obs[oid]["frame"],
            previous_mask_file=before["region_mask_file"],
            previous_mask_sha256=before["region_mask_sha256"],
            current_mask_file=after["region_mask_file"],
            current_mask_sha256=after["region_mask_sha256"],
            geometry=pr["geometry"],
        )
        assert (
            dict(pr, observation_id=str(pr["observation_id"])) == expected
        ), "Pose-region receipt does not match actual provenance"
        assert pr["geometry"] in allowed_geometry
        (gr, md) = geo_for(oid, pr["geometry"])
        rows.append(
            dict(
                kind="pose_region_provenance",
                observation=oid,
                frame=obs[oid]["frame"],
                pose_values_unchanged=True,
                mask_digest=md,
            )
        )
    for oid, r in tr.items():
        old = oldtrans[oid]
        assert r["frame"] == obs[oid]["frame"]
        for k in ["from_entity", "to_entity", "reason"]:
            assert r[k] == old[k]
        assert owner[oid] == r["to_entity"]
        evidence = {
            "sam31_dependency_key": "transfer:" + oid,
            "geometry": r["geometry"],
            "identity": r["identity"],
        }
        assert (
            currenttrans[oid]["evidence"] == evidence
        ), "Empty, stale or unbound transfer evidence"
        (gr, md) = geo_for(oid, r["geometry"])
        identity = r["identity"]
        kind = REASON_KIND.get(r["reason"])
        assert kind and identity["kind"] == kind
        if kind == "patch":
            proof = patch(
                {k: identity[k] for k in ["path", "sha256"]},
                oid,
                obs[oid],
                r["to_entity"],
                ledger,
                md,
            )
        elif kind == "temporal":
            proof = temporal(
                {k: identity[k] for k in ["path", "sha256"]},
                oid,
                obs[oid],
                r["to_entity"],
                ledger,
                contract,
                md,
            )
        else:
            fid = identity["face_id"]
            f = oldledger["faces"][fid]
            nf = ledger["faces"][fid]
            assert (
                f["namespace"] == "canonical_face"
                and f["entity"] == nf["entity"] == r["to_entity"]
            )
            assert (
                nf["attachment_status"] == "attached"
                and str(nf["body_observation_id"]) == oid
                and (nf["frame"] == obs[oid]["frame"])
            )
            assert any(
                (
                    x["face_index"] == expected_face_index(fid, result, ledger)
                    and x["core"] >= 0.7
                    for x in gr["owned_face_coverage"]
                )
            )
            proof = {"canonical_face_id": fid, "owner": nf["entity"]}
        rows.append(
            dict(
                kind="transfer",
                observation=oid,
                frame=r["frame"],
                identity_kind=kind,
                proof=proof,
            )
        )
    for fid, r in fa.items():
        oid = str(r["observation_id"])
        assert r["frame"] == obs[oid]["frame"] and r["entity"] == owner[oid]
        assert {k: r[k] for k in ["entity", "observation_id", "frame", "status"]} == {
            k: att[fid][k] for k in ["entity", "observation_id", "frame", "status"]
        }
        assert att[fid]["evidence"] == {
            "sam31_dependency_key": "attachment:" + fid,
            "geometry": r["geometry"],
        }
        f = ledger["faces"][fid]
        assert (
            f["entity"] == r["entity"]
            and f["attachment_status"] == "attached"
            and (str(f["body_observation_id"]) == oid)
        )
        (gr, md) = geo_for(oid, r["geometry"])
        assert any(
            (
                x["face_index"] == expected_face_index(fid, result, ledger)
                and x["core"] >= 0.7
                for x in gr["owned_face_coverage"]
            )
        )
        rows.append(
            dict(
                kind="attachment",
                face_id=fid,
                observation=oid,
                frame=r["frame"],
                mask_digest=md,
            )
        )
    return dict(
        state="passed",
        schema=SCHEMA,
        video_sha256=ledger["video_sha256"],
        replaced_observations=sorted(replaced),
        transfers=len(tr),
        attachments=len(fa),
        verified=rows,
        baseline=b,
        guard_code_sha256=sha(__file__),
    )


def check_dependencies(result, ledger, contract, expected_baseline_path=None):
    try:
        return validate_dependencies(result, ledger, contract, expected_baseline_path)
    except Exception as exc:
        return dict(
            state="rejected",
            error=repr(exc),
            guard_code_sha256=sha(__file__),
            decisions_changed=False,
            fallback_attempted=False,
        )


def check_ledger(ledger, raw_sam_root, contract):
    root = Path(raw_sam_root)
    source_root = Path(ledger["source_root"])
    allowed = contract["checkpoint"]["sha256"]
    cache = OrderedDict()
    runs = {}
    rows = []
    failures = []
    verified_files = {}

    def verify_file(path, expected):
        p = Path(path)
        st = p.stat()
        signature = (st.st_ino, st.st_size, st.st_mtime_ns)
        key = (str(p), expected)
        if verified_files.get(key) != signature:
            assert local_pixel_guard_sha(p) == expected
            verified_files[key] = signature

    def raw(direction, frame, mask_id, path=None, expected=None):
        p = Path(path) if path else root / direction / "masks" / f"{frame:05d}.npz"
        assert p.parent.name == "masks" and int(p.stem) == frame
        runp = p.parent.parent / "RUN.json"
        rp = str(runp)
        if rp not in runs:
            r = local_pixel_guard_read(runp)
            assert r["status"] in ["completed", "complete"]
            assert r["video_sha256"] == ledger["video_sha256"]
            assert r["checkpoint_sha256"] == allowed, (
                "Non-SAM3.1 checkpoint",
                r.get("checkpoint"),
            )
            assert r.get("direction") == direction
            assert r.get("prompt") == "person"
            runs[rp] = dict(
                path=rp,
                sha256=local_pixel_guard_sha(runp),
                checkpoint_sha256=r["checkpoint_sha256"],
            )
        if expected:
            assert local_pixel_guard_sha(p) == expected
        key = str(p)
        if key not in cache:
            with np.load(p, allow_pickle=False) as z:
                cache[key] = (z["ids"].copy(), z["packed"].copy(), z["shape"].copy())
            if len(cache) > 8:
                cache.popitem(last=False)
        (ids, packed, shape) = cache[key]
        ix = np.where(ids == int(mask_id))[0]
        assert len(ix) == 1
        return np.unpackbits(packed[int(ix[0])], axis=-1)[:, : int(shape[2])].astype(
            bool
        )

    def local_mask(src, observation, require_quality=True):
        assert src.get("method") == "actual_SAM3.1_multiplex_local_point_inference"
        rp = Path(src["run_path"])
        rr = local_pixel_guard_read(rp)
        assert local_pixel_guard_sha(rp) == src["run_sha256"]
        assert (
            rr["state"] == "complete"
            and rr["failed"] == 0
            and (rr["model_family"] == "SAM3.1-multiplex")
        )
        assert (
            rr["video_sha256"] == ledger["video_sha256"]
            and local_pixel_guard_sha(rr["source_video"]) == ledger["video_sha256"]
        )
        assert rr["checkpoint"]["sha256"] == allowed
        verify_file(rr["checkpoint"]["path"], allowed)
        assert rr["SAM21_loaded"] is False and rr["SAM21_fallback"] is False
        assert rr["runtime_source_sha256"] == contract["runtime_source_sha256"]
        assert local_pixel_guard_sha(rr["plan"]) == rr["plan_sha256"]
        load = rp.parent / "CHECKPOINT_LOAD_AUDIT.json"
        assert local_pixel_guard_sha(load) == src["checkpoint_load_sha256"]
        la = local_pixel_guard_read(load)
        assert la and (not la[-1]["missing_parameters"])
        rows_path = rp.parent / "rows.json"
        assert local_pixel_guard_sha(rows_path) == src["rows_sha256"]
        localrows = local_pixel_guard_read(rows_path)
        matches = [
            r
            for r in localrows
            if str(r["observation_id"]) == str(observation["id"])
            and r["frame"] == observation["frame"]
        ]
        assert len(matches) == 1
        lr = matches[0]
        assert (
            lr["state"] == "complete"
            and lr["video_sha256"] == ledger["video_sha256"]
            and (lr["checkpoint_sha256"] == allowed)
        )
        assert (
            local_pixel_guard_sha(lr["mask_file"])
            == lr["mask_sha256"]
            == src["mask_sha256"]
        )
        assert local_pixel_guard_sha(lr["raw_outputs_file"]) == lr["raw_outputs_sha256"]
        with np.load(lr["raw_outputs_file"], allow_pickle=False) as z:
            ids = z["out_obj_ids"]
            ix = np.flatnonzero(ids == lr["request"]["obj_id"])
            assert len(ix) == 1
            mm = z["out_binary_masks"][int(ix[0])].astype(bool)
        if lr.get("source_interactivity_logits_file"):
            assert (
                local_pixel_guard_sha(lr["source_interactivity_logits_file"])
                == lr["source_interactivity_logits_sha256"]
            )
            assert (
                local_pixel_guard_sha(lr["pixel_competition_file"])
                == lr["pixel_competition_sha256"]
            )
            with np.load(
                lr["source_interactivity_logits_file"], allow_pickle=False
            ) as z:
                logits = z["logits"]
                object_ids = z["object_ids"]
                assert np.isfinite(logits).all()
                oi = np.flatnonzero(object_ids == lr["request"]["obj_id"])
                assert len(oi) == 1
                mm = (logits[int(oi[0])] > 0) & (logits.argmax(axis=0) == int(oi[0]))
            with np.load(lr["pixel_competition_file"], allow_pickle=False) as z:
                ix = np.flatnonzero(z["out_obj_ids"] == lr["request"]["obj_id"])
                assert len(ix) == 1
                assert np.array_equal(
                    mm, z["out_binary_masks"][int(ix[0])]
                ), "Pixel competition transformation changed"
        with np.load(lr["mask_file"], allow_pickle=False) as z:
            (hh, ww) = map(int, z["shape"])
            saved = (
                np.unpackbits(z["packed"], axis=-1)[:, :ww].reshape(hh, ww).astype(bool)
            )
        assert np.array_equal(
            mm, saved
        ), "Saved local mask differs from actual model output"
        if not require_quality:
            return mm
        qp = Path(src["quality_path"])
        assert local_pixel_guard_sha(qp) == src["quality_sha256"]
        quality = local_pixel_guard_read(qp)
        matches = [
            x
            for x in quality["rows"]
            if str(x["observation_id"]) == str(observation["id"])
            and x["frame"] == observation["frame"]
            and (Path(x["run"]) == rp.parent)
        ]
        assert len(matches) == 1
        qr = matches[0]
        assert (
            qr["accepted"]
            and qr["video_sha256"] == ledger["video_sha256"]
            and (qr["mask_sha256"] == lr["mask_sha256"])
        ), "Independent quality rejected local mask"
        qi = [x for x in quality["inputs"] if Path(x["run"]) == rp.parent]
        assert len(qi) == 1
        assert (
            qi[0]["receipt_sha256"] == src["run_sha256"]
            and qi[0]["rows_sha256"] == src["rows_sha256"]
        )
        assert (
            local_pixel_guard_sha(quality["geometry_implementation"])
            == quality["geometry_sha256"]
        )
        runs[str(rp)] = {
            "path": str(rp),
            "sha256": local_pixel_guard_sha(rp),
            "checkpoint_sha256": allowed,
            "local_inference": True,
            "quality_path": str(qp),
            "quality_sha256": local_pixel_guard_sha(qp),
        }
        return mm

    def temporal_mask(pred, observation):
        mp = Path(pred["mask_file"])
        assert local_pixel_guard_sha(mp) == pred["mask_sha256"]
        rp = mp.parent.parent / "RUN.json"
        rr = local_pixel_guard_read(rp)
        assert (
            rr["state"] == "complete"
            and rr["failures"] == 0
            and (rr["model_family"] == "SAM3.1-multiplex")
        )
        assert rr["checkpoint"]["sha256"] == allowed
        verify_file(rr["checkpoint"]["path"], allowed)
        assert (
            rr["video_sha256"] == ledger["video_sha256"]
            and rr["SAM21_loaded"] is False
            and (rr["SAM21_fallback"] is False)
        )
        assert rr["runtime_source_sha256"] == contract["runtime_source_sha256"]
        load = local_pixel_guard_read(rp.parent / "CHECKPOINT_LOAD_AUDIT.json")
        assert load and (not load[-1]["missing_parameters"])
        run = local_pixel_guard_read(mp.parent / "RESULT.json")
        assert run["state"] == "complete" and run["direction"] == pred["direction"]
        assert run["source_video_sha256"] == ledger["video_sha256"]
        assert (
            pred["source_frame"] == observation["frame"]
            and pred["is_conditioning_frame"] is False
            and (pred["source_frame"] != run["seed_frame"])
        )
        matches = [
            x for x in run["outputs"] if x["source_frame"] == pred["source_frame"]
        ]
        assert len(matches) == 1
        out = matches[0]
        assert (
            out["mask_file"] == str(mp)
            and out["mask_sha256"] == pred["mask_sha256"]
            and (out["is_conditioning_frame"] is False)
            and (out["actual_model_prediction"] is True)
        )
        ix = int(pred["object_index"])
        assert ix in run["object_indices"]
        oid = run["object_ids"][ix]
        with np.load(mp, allow_pickle=False) as z:
            (nn, hh, ww) = map(int, z["shape"])
            all_masks = (
                np.unpackbits(z["packed"], axis=-1)[:, :, :ww]
                .reshape(nn, hh, ww)
                .astype(bool)
            )
            mask = all_masks[ix]
        with np.load(out["raw_outputs_file"], allow_pickle=False) as z:
            oi = np.flatnonzero(z["out_obj_ids"] == oid)
            assert len(oi) == 1
            assert np.array_equal(mask, z["out_binary_masks"][int(oi[0])])
        return mask

    def component_mask(src, observation):
        import cv2

        assert src["method"] in [
            "SAM3.1_actual_mask_owned_connected_components",
            "SAM3.1_actual_spatiotemporal_owned_components",
        ]
        qp = Path(src["quality_path"])
        assert local_pixel_guard_sha(qp) == src["quality_sha256"]
        q = local_pixel_guard_read(qp)
        assert q["adoption_ready"] is True
        ap = Path(src["component_audit_path"])
        assert local_pixel_guard_sha(ap) == src["component_audit_sha256"]
        audit = local_pixel_guard_read(ap)
        assert local_pixel_guard_sha(src["component_code_path"]) == audit["code_sha256"]
        for path, h in audit["source_hashes"].items():
            assert local_pixel_guard_sha(path) == h, ("Component input changed", path)
        rp = Path(src["component_rows_path"])
        assert local_pixel_guard_sha(rp) == src["component_rows_sha256"]
        rows = local_pixel_guard_read(rp)
        rr = [
            x
            for x in rows
            if str(x["observation_id"]) == str(observation["id"])
            and x["frame"] == observation["frame"]
        ]
        assert len(rr) == 1
        rr = rr[0]
        assert rr["accepted_for_association"]
        assert str(src["run_path"]) == str(Path(rr["source_run"]) / "RUN.json")
        assert rr["source_row"]["mask_sha256"] == src["mask_sha256"]
        raw_src = dict(src, method="actual_SAM3.1_multiplex_local_point_inference")
        raw = local_mask(raw_src, observation, require_quality=False)
        original_raw = raw.copy()
        for pred in rr.get("temporal_predictions", []):
            raw &= temporal_mask(pred, observation)
        lp = Path(src["component_ledger_path"])
        assert str(lp) in audit["source_hashes"]
        sl = local_pixel_guard_read(lp)
        assert sl["video_sha256"] == ledger["video_sha256"]
        so = [x for x in sl["observations"] if x["id"] == observation["id"]]
        assert len(so) == 1
        so = so[0]
        assert so["frame"] == observation["frame"]
        assert so["pose"] == observation["pose"]
        (n, lab, stats, _) = cv2.connectedComponentsWithStats(raw.astype(np.uint8), 8)
        kp = np.asarray(so["pose"])
        points = [
            (float(x), float(y))
            for (x, y, c) in kp
            if c >= 0.5 and 0 <= x < raw.shape[1] and (0 <= y < raw.shape[0])
        ] + rr["own_face_points"]
        kept = set()
        for x, y in points:
            (x, y) = (round(x), round(y))
            (a, b) = (max(0, x - 3), max(0, y - 3))
            (A, C) = (min(raw.shape[1], x + 4), min(raw.shape[0], y + 4))
            if a >= A or b >= C:
                continue
            (yy, xx) = np.ogrid[b:C, a:A]
            kept.update(
                (
                    int(z)
                    for z in np.unique(
                        lab[b:C, a:A][(xx - x) ** 2 + (yy - y) ** 2 <= 9]
                    )
                    if z
                )
            )
        expected = np.isin(lab, list(kept))
        assert kept == {x["component"] for x in rr["components"] if x["kept"]}
        assert local_pixel_guard_sha(rr["residual_file"]) == rr["residual_sha256"]
        with np.load(rr["residual_file"], allow_pickle=False) as z:
            (hh, ww) = map(int, z["shape"])
            res = (
                np.unpackbits(z["packed"], axis=-1)[:, :ww].reshape(hh, ww).astype(bool)
            )
        assert np.array_equal(res, original_raw & ~expected)
        assert not (res & expected).any()
        assert np.array_equal(res | expected, original_raw)
        with np.load(rr["mask_file"], allow_pickle=False) as z:
            (hh, ww) = map(int, z["shape"])
            der = (
                np.unpackbits(z["packed"], axis=-1)[:, :ww].reshape(hh, ww).astype(bool)
            )
        assert np.array_equal(expected, der)
        assert (
            local_pixel_guard_sha(rr["mask_file"])
            == rr["mask_sha256"]
            == src["derived_mask_sha256"]
        )
        assert rr["candidate_index"] in [
            x["candidate_index"]
            for x in audit["selected"]
            if x.get("accepted_for_association")
        ]
        assert local_pixel_guard_sha(src["selection_path"]) == src["selection_sha256"]
        selection = local_pixel_guard_read(src["selection_path"])
        for path, h in selection["input_sha256"].items():
            assert local_pixel_guard_sha(path) == h
        assert (
            local_pixel_guard_sha(src["selected_rows_path"])
            == src["selected_rows_sha256"]
        )
        selected = local_pixel_guard_read(src["selected_rows_path"])
        sr = [
            x
            for x in selected
            if str(x["observation_id"]) == str(observation["id"])
            and x["frame"] == observation["frame"]
        ]
        assert len(sr) == 1
        sr = sr[0]
        route = sr["selection_route"]
        assert (
            route["source_rows"] == str(rp)
            and route["source_rows_sha256"] == src["component_rows_sha256"]
        )
        assert (
            route["source_audit"] == str(ap)
            and route["source_audit_sha256"] == src["component_audit_sha256"]
        )
        assert {k: v for (k, v) in sr.items() if k != "selection_route"} == rr
        qp = Path(src["quality_path"])
        assert local_pixel_guard_sha(qp) == src["quality_sha256"]
        q = local_pixel_guard_read(qp)
        assert q["adoption_ready"] is True
        qr = [
            x
            for x in q["rows"]
            if str(x["observation_id"]) == str(observation["id"])
            and x["frame"] == observation["frame"]
        ]
        assert len(qr) == 1 and qr[0]["accepted"] and qr[0]["accepted_for_installation"]
        assert qr[0]["mask_sha256"] == rr["mask_sha256"]
        assert qr[0]["video_sha256"] == ledger["video_sha256"]
        return expected

    def current(row):
        p = Path(row["mask_file"])
        p = p if p.is_absolute() else source_root / p
        if row.get("mask_sha256"):
            assert local_pixel_guard_sha(p) == row["mask_sha256"]
        (x, y, X, Y) = map(int, row["crop_box"])
        with np.load(p, allow_pickle=False) as z:
            key = "m" + str(row.get("mask_index", 0))
            if key in z:
                m = np.unpackbits(z[key], axis=-1)[:, : X - x].astype(bool)
            elif "packed" in z:
                (hh, ww) = map(int, z["shape"])
                full = (
                    np.unpackbits(z["packed"], axis=-1)[:, :ww]
                    .reshape(hh, ww)
                    .astype(bool)
                )
                m = full[y:Y, x:X] if full.shape != (Y - y, X - x) else full
            else:
                raise ValueError("Unsupported current mask encoding")
        assert m.shape == (Y - y, X - x)
        full = np.zeros((ledger["height"], ledger["width"]), bool)
        full[y:Y, x:X] = m
        return full

    for o in ledger["observations"]:
        row = o.get("visible_region")
        if row is None:
            rows.append(
                dict(observation=o["id"], status="no_mask_observation_preserved")
            )
            continue
        try:
            src = row.get("mask_source", {})
            model = src.get("model", "")
            assert not model.lower().startswith("sam2"), (
                "Explicit prohibited segmentation model",
                model,
            )
            if src.get("checkpoint_sha256"):
                assert src["checkpoint_sha256"] == allowed
            refs = src.get("source_masks")
            if src.get("method") in [
                "SAM3.1_actual_mask_owned_connected_components",
                "SAM3.1_actual_spatiotemporal_owned_components",
            ]:
                expected = component_mask(src, o)
            elif src.get("method") == "actual_SAM3.1_multiplex_local_point_inference":
                expected = local_mask(src, o)
            elif refs:
                assert src.get("method") in [
                    "intersection_of_real_forward_backward_SAM_observations",
                    "independently_validated_forward_backward_intersection_for_canonical_alias_anchor",
                ], "Unknown mask derivation"
                mm = [
                    raw(
                        s["direction"],
                        o["frame"],
                        s["mask_id"],
                        s.get("source_path"),
                        s.get("source_sha256"),
                    )
                    for s in refs
                ]
                assert {s["direction"] for s in refs} == {"forward", "backward"}
                expected = np.logical_and.reduce(mm)
            elif "direction" in src and "mask_id" in src:
                expected = raw(src["direction"], o["frame"], src["mask_id"])
            else:
                raise ValueError(
                    "Unverified effective mask source; no fallback allowed"
                )
            actual = current(row)
            assert np.array_equal(
                actual, expected
            ), "Current pixels differ from recorded SAM3.1 source/derivation"
            rows.append(
                dict(
                    observation=o["id"],
                    frame=o["frame"],
                    status="verified_SAM3.1_pixels",
                    mask_file=row["mask_file"],
                    source=src,
                    packed_pixel_sha256=hashlib.sha256(
                        np.packbits(actual, axis=-1).tobytes()
                    ).hexdigest(),
                )
            )
        except Exception as e:
            failures.append(
                dict(
                    observation=o["id"],
                    frame=o["frame"],
                    source=row.get("mask_source"),
                    error=repr(e),
                )
            )
    return dict(
        state="passed" if not failures else "rejected",
        model=ledger["model"],
        sample_id=ledger["sample_id"],
        video_sha256=ledger["video_sha256"],
        raw_observations=len(ledger["observations"]),
        statuses=dict(Counter((r["status"] for r in rows))),
        failures=failures,
        source_runs=list(runs.values()),
        observations=rows,
        observations_deleted=0,
        cache_relabelled=False,
        fallback_attempted=False,
        models_loaded=0,
    )


from evaluation.detection.observations import read as local_pixel_guard_read
from evaluation.detection.observations import (
    observation_contract_sha as local_pixel_guard_sha,
)
