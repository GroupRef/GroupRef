from pathlib import Path
import bisect
import collections
import copy
import cv2
import hashlib
import itertools
import numpy as np
import tempfile

POLICY = dict(
    window_frames=24,
    gap_frames=24,
    min_frames=3,
    body_positive=0.8,
    face_positive=0.45,
    margin=0.08,
    pose_distance=0.35,
    min_pose_points=3,
    reference_used=False,
    labels_used=False,
    target_used=False,
    dinov2_used=False,
)


def prototype(seq, vd, vf):
    vv = [(o["frame"], o["id"], vd[o["id"]]) for o in seq if o["id"] in vd]
    ff = [(o["frame"], f, vf[f]) for o in seq for f in o["face_ids"] if f in vf]

    def pool(rows):
        if len({r[0] for r in rows}) < POLICY["min_frames"]:
            return None
        z = np.array([r[2] for r in rows]).mean(0)
        return z / max(np.linalg.norm(z), 1e-12)

    return dict(
        body=pool(vv),
        face=pool(ff),
        body_sources=[r[:2] for r in vv],
        face_sources=[r[:2] for r in ff],
    )


from evaluation.ops import compare_prototypes as compare


def infer(ledger, base):
    observations = ledger["observations"]
    obs = {o["id"]: o for o in observations}
    owner = {str(i): int(e) for (i, e) in base["body_observation_to_entity"].items()}
    owner.update(
        {
            str(i): int(e)
            for (i, e) in base.get("secondary_observation_to_entity", {}).items()
        }
    )
    by = collections.defaultdict(list)
    for i, e in owner.items():
        by[e].append(obs[i])
    for e in by:
        by[e].sort(key=lambda o: (o["frame"], o["id"]))
    (vd, status) = body_features(observations)
    vf = face_features(ledger)
    masks = Regions(ledger["source_root"])
    mask_checks = []
    for i in list(vd):
        o = obs[i]
        loaded = masks.load(o)
        if loaded is None:
            raise ValueError("Available body feature has no real mask: " + i)
        override_check = (
            validate_override(o, loaded, ledger["video_sha256"])
            if (o.get("region_override") or {}).get("evidence", {}).get("feature_file")
            else None
        )
        packed_sha = hashlib.sha256(
            np.packbits(loaded[0], axis=-1).tobytes()
        ).hexdigest()
        row = o["feature"].get("row") or {}
        expected = row.get("mask_sha256")
        if not o.get("region_override") and expected and (expected != packed_sha):
            raise ValueError("Stale mask feature: " + i)
        mask_checks.append(
            dict(
                observation=i,
                mask_digest=packed_sha,
                expected=expected,
                override=bool(o.get("region_override")),
                override_semantic_check=override_check,
            )
        )
    cuts = ledger.get("shot_boundary_evidence", [])
    if isinstance(cuts, dict):
        cuts = cuts.get("cuts", [])
    cuts = sorted(
        (
            int(r.get("boundary", r.get("frame"))) if isinstance(r, dict) else int(r)
            for r in cuts
            if not isinstance(r, dict) or r.get("accepted", True)
        )
    )
    shot = lambda f: bisect.bisect_right(cuts, f)
    frames = {e: {o["frame"] for o in v} for (e, v) in by.items()}
    candidates = []
    overlaps = []
    cache = {}

    def get(e, lo, hi):
        k = (e, lo, hi)
        if k not in cache:
            cache[k] = prototype([o for o in by[e] if lo <= o["frame"] <= hi], vd, vf)
        return cache[k]

    for aa, bb in itertools.combinations(sorted(by), 2):
        common = frames[aa] & frames[bb]
        if common:
            overlaps.append(
                dict(
                    a=aa,
                    b=bb,
                    frames=sorted(common),
                    reason="unresolved_same_frame_observations_no_union",
                )
            )
            continue
        (a, b) = (aa, bb) if max(frames[aa]) < min(frames[bb]) else (bb, aa)
        if max(frames[a]) >= min(frames[b]):
            continue
        end = max(frames[a])
        start = min(frames[b])
        gap = start - end
        if gap > POLICY["gap_frames"]:
            continue
        reasons = []
        if shot(end) != shot(start):
            reasons.append("shot_boundary")
        g = geometry(by[a][-1], by[b][0])
        if (
            g["n"] < POLICY["min_pose_points"]
            or g["median"] is None
            or g["median"] > POLICY["pose_distance"]
        ):
            reasons.append("endpoint_pose_unsupported")
        pa = get(a, end - POLICY["window_frames"] + 1, end)
        pb = get(b, start, start + POLICY["window_frames"] - 1)
        scores = compare(pa, pb)
        for k, t in [
            ("body", POLICY["body_positive"]),
            ("face", POLICY["face_positive"]),
        ]:
            if scores[k] is None:
                reasons.append("insufficient_multiframe_" + k)
            elif scores[k] < t:
                reasons.append(k + "_below_positive_gate")
        comp = []
        margins = {}
        for side, lo, hi, target, excluded in [
            ("left", end - 23, end, pb, a),
            ("right", start, start + 23, pa, b),
        ]:
            for e in sorted(by):
                if e in [a, b]:
                    continue
                p = get(e, lo, hi)
                if not p["body_sources"] and (not p["face_sources"]):
                    continue
                cs = compare(p, target)
                comp.append(
                    dict(
                        side=side,
                        entity=e,
                        scores=cs,
                        body_frames=sorted({r[0] for r in p["body_sources"]}),
                        face_frames=sorted({r[0] for r in p["face_sources"]}),
                    )
                )
            for k in ["body", "face"]:
                values = [
                    r["scores"][k]
                    for r in comp
                    if r["side"] == side and r["scores"][k] is not None
                ]
                margin = (
                    scores[k] - max(values)
                    if values and scores[k] is not None
                    else None
                )
                margins[side + "_" + k] = margin
                if margin is not None and margin < POLICY["margin"]:
                    reasons.append(side + "_" + k + "_competing_identity")
        candidates.append(
            dict(
                a=a,
                b=b,
                end_frame=end,
                start_frame=start,
                gap=gap,
                geometry=g,
                scores=scores,
                margins=margins,
                competition=comp,
                source_observations=[by[a][-1]["id"], by[b][0]["id"]],
                body_sources=[pa["body_sources"], pb["body_sources"]],
                face_sources=[pa["face_sources"], pb["face_sources"]],
                rejections=reasons,
                accepted=False,
            )
        )
    groups = {e: {e} for e in by}
    parent = {e: e for e in by}

    def root(e):
        while parent[e] != e:
            e = parent[e]
        return e

    for c in sorted(
        candidates,
        key=lambda c: (c["scores"]["body"] or -1) + (c["scores"]["face"] or -1),
        reverse=True,
    ):
        if c["rejections"]:
            continue
        (a, b) = (root(c["a"]), root(c["b"]))
        if a == b:
            c["rejections"].append("already_connected")
            continue
        occupied_a = set.union(*(frames[e] for e in groups[a]))
        occupied_b = set.union(*(frames[e] for e in groups[b]))
        if occupied_a & occupied_b:
            c["rejections"].append("union_group_simultaneous_observations")
            continue
        (keep, drop) = (min(a, b), max(a, b))
        groups[keep] |= groups.pop(drop)
        parent[drop] = keep
        c["accepted"] = True
    from evaluation.detection.canonical import materialize_union as materialize

    out = materialize(base, candidates, obs)
    out["version"] = "short-gap-maintenance"
    out["maintenance_association"] = dict(
        policy=POLICY,
        merges=[c for c in candidates if c["accepted"]],
        scope_recompute_required=True,
        regions_unchanged=True,
        observation_transfers=[],
        aliases=[],
        all_original_observations_retained=True,
        legacy_empty_entities_preserved=True,
        uncertainty_preserved=True,
    )
    return (
        out,
        dict(
            candidates=candidates,
            coexistence=overlaps,
            body_feature_status=status,
            mask_checks=mask_checks,
            face_embeddings=len(vf),
            policy=POLICY,
        ),
    )


from evaluation.models import preserve_autocast


@preserve_autocast
def check(o, ledger, pred, D, prompt="book", minratio=3.0):
    slug = prompt.replace(" ", "_")
    local = tempfile.TemporaryDirectory(prefix="container_probe_")
    bundle = np.load(o["candidate_region_bundle"])
    packed = bundle["packed"].copy()
    bundle.close()
    legacy = {r["id"]: r for r in ledger["observations"]}
    cap = cv2.VideoCapture(o["video"])
    cache = {}
    checks = []
    removed = []

    def masks(f):
        if f in cache:
            return cache[f]
        saved = D / "container_frames" / slug / (str(f) + ".npz")
        if saved.exists():
            with np.load(saved) as z:
                sh = z["shape"]
                a = np.unpackbits(z["packed"], axis=-1)[:, :, : sh[2]].astype(bool)
                scores = z["scores"].copy()
            cache[f] = [
                (mask, float(score)) for (mask, score) in zip(a, scores) if score >= 0.8
            ]
            return cache[f]
        cap.set(1, f)
        (ok, im) = cap.read()
        assert ok, "decode"
        (h, w) = im.shape[:2]
        saved.parent.mkdir(parents=True, exist_ok=True)
        p = Path(local.name) / (str(f) + ".jpg")
        cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        sid = pred.handle_request(
            dict(type="start_session", resource_path=str(p), offload_video_to_cpu=True)
        )["session_id"]
        try:
            out = pred.handle_request(
                dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt)
            )["outputs"]
            a = np.asarray(out["out_binary_masks"], bool)
            scores = np.asarray(out["out_probs"])
            cache[f] = [
                (mask, float(score)) for (mask, score) in zip(a, scores) if score >= 0.8
            ]
            np.savez_compressed(
                saved, packed=np.packbits(a, axis=-1), shape=a.shape, scores=scores
            )
        finally:
            pred.handle_request(dict(type="close_session", session_id=sid))
        return cache[f]

    def contained(p, f):
        (x, y, X, Y) = map(int, p["frames"][str(f)])
        c = []
        for mask, score in masks(f):
            (h, w) = mask.shape
            x = max(0, x)
            y = max(0, y)
            X = min(w, X)
            Y = min(h, Y)
            area = (X - x) * (Y - y)
            if area <= 0:
                continue
            idx = o.get("candidate_region_index", {}).get(
                str(p["person_id"]) + "/" + str(f)
            )
            subject = (
                np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(bool)
                if idx is not None
                else None
            )
            if subject is not None:
                assert subject.shape == mask.shape and subject.any()
                cover = float((mask & subject).sum() / subject.sum())
                ratio = float(mask.sum() / subject.sum())
            else:
                cover = float(mask[y:Y, x:X].sum() / area)
                ratio = float(mask.sum() / area)
            if cover >= 0.98 and ratio >= minratio:
                c.append(
                    dict(
                        coverage=cover,
                        book_to_box_area=ratio,
                        score=score,
                        mode="region",
                    )
                )
            elif idx is None:
                row = legacy.get(p.get("observation_ids", {}).get(str(f)))
                if (
                    row is not None
                    and row.get("visible_region") is None
                    and (not row.get("face_ids"))
                ):
                    head = np.asarray(row.get("pose", [])[:3], float)
                    if head.ndim == 2 and head.shape[1] == 3:
                        head = head[head[:, 2] >= 0.3]
                        support = []
                        for xx, yy, _ in head:
                            (xx, yy) = (int(round(xx)), int(round(yy)))
                            (l, t, r, b) = (
                                max(0, xx - 3),
                                max(0, yy - 3),
                                min(w, xx + 4),
                                min(h, yy + 4),
                            )
                            support.append(
                                float(mask[t:b, l:r].mean()) if l < r and t < b else 0.0
                            )
                        if len(head) == 3 and min(support) >= 0.98:
                            area_head = max(
                                1,
                                float(
                                    (head[:, 0].max() - head[:, 0].min() + 6)
                                    * (head[:, 1].max() - head[:, 1].min() + 6)
                                ),
                            )
                            if mask.sum() / area_head >= minratio:
                                c.append(
                                    dict(
                                        coverage=min(support),
                                        book_to_box_area=float(mask.sum() / area_head),
                                        score=score,
                                        mode="regionless_pose_head_on_book",
                                        head_anchors=head.tolist(),
                                        anchor_support=support,
                                    )
                                )
        return c

    for p in o["persons"]:
        if p.get("role", "main") != "main":
            continue
        fs = sorted(map(int, p["frames"]))
        test = sorted(set([fs[0], fs[len(fs) // 2], fs[-1]]))
        if len(test) < 3:
            continue
        checked = {}
        passed = True
        for f in test:
            checked[f] = contained(p, f)
            if not checked[f]:
                passed = False
                break
        if passed:
            for f in fs:
                if f not in checked:
                    checked[f] = contained(p, f)
                if not checked[f]:
                    passed = False
                    break
        checks.append(
            dict(person=p["person_id"], sampled=test, checked=checked, excluded=passed)
        )
        if passed:
            removed.append(p["person_id"])
    cap.release()
    local.cleanup()
    return dict(
        excluded=removed,
        checks=checks,
        revision="container_candidate_v1",
        prompt=prompt,
        minratio=minratio,
    )


@preserve_autocast
def refine(base, records, predictor, cache, source_ledger):
    (o, temporal, remap) = apply(base, records)
    proof = {"temporal": temporal, "focus": [], "mixed": []}
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(o["video"])
    w = int(cap.get(3))
    h = int(cap.get(4))
    assert w > 0 and h > 0

    def frame(f):
        cap.set(1, int(f))
        (ok, im) = cap.read()
        assert ok, ("decode", f)
        return im

    def focus(im, b):
        (x, y, X, Y) = map(int, b)
        (hh, ww) = im.shape[:2]
        crop = im[max(0, y) : min(hh, Y), max(0, x) : min(ww, X)]
        if not crop.size:
            return None
        g = cv2.cvtColor(cv2.resize(crop, (64, 128)), cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(g, cv2.CV_32F).var())

    excluded = []
    for p in o["persons"]:
        if p.get("role", "main") != "main":
            continue
        boxes = np.asarray(list(p["frames"].values()))
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (w * h)
        height = (boxes[:, 3] - boxes[:, 1]) / h
        if area.max() >= 0.02 or height.max() >= 0.25:
            continue
        fs = sorted(map(int, p["frames"]))
        sample = sorted(
            set(
                (
                    fs[i]
                    for i in np.linspace(0, len(fs) - 1, min(5, len(fs))).astype(int)
                )
            )
        )
        if len(sample) < 3:
            continue
        evidence = {}
        passed = True
        for f in sample + [f for f in fs if f not in sample]:
            im = frame(f)
            b = p["frames"][str(f)]
            v = focus(im, b)
            peers = []
            for q in o["persons"]:
                z = q["frames"].get(str(f))
                if (
                    q["person_id"] == p["person_id"]
                    or q.get("role", "main") != "main"
                    or z is None
                ):
                    continue
                if z[3] - z[1] >= 2 * (b[3] - b[1]):
                    peers.append(focus(im, z))
            med = float(np.median(peers)) if peers else None
            ratio = v / med if v is not None and med else None
            evidence[str(f)] = dict(focus=v, peer=med, ratio=ratio)
            if ratio is None or ratio >= 0.05:
                passed = False
                break
        proof["focus"].append(
            dict(id=p["person_id"], passed=passed, evidence=evidence, total=len(fs))
        )
        if passed:
            excluded.append(p["person_id"])
    ledger = None
    bundle = None
    for p in o["persons"]:
        if (
            p.get("role", "main") != "main"
            or len(p["frames"]) >= o["frame_count"] * 0.5
            or len(p["frames"]) < 3
        ):
            continue
        if ledger is None:
            ledger = {str(r["id"]): r for r in source_ledger["observations"]}
        if bundle is None:
            with np.load(o["candidate_region_bundle"]) as z:
                packed = z["packed"].copy()
                (mh, mw) = map(int, z["shape"][-2:])
            assert (mh, mw) == (h, w)
            bundle = True
        tests = []
        good = True
        for f, b in p["frames"].items():
            if str(p["person_id"]) + "/" + f in o["candidate_region_index"]:
                good = False
                break
            row = ledger.get(str(p.get("observation_ids", {}).get(f)))
            a = np.asarray(row.get("pose", []) if row else [], float)
            if a.shape != (17, 3):
                good = False
                break
            valid = a[:, 2] >= 0.3
            support = np.zeros(17, bool)
            owners = []
            for q in o["persons"]:
                if (
                    q["person_id"] == p["person_id"]
                    or q.get("role", "main") != "main"
                    or len(q["frames"]) < len(p["frames"]) * 2
                ):
                    continue
                idx = o["candidate_region_index"].get(str(q["person_id"]) + "/" + f)
                if idx is None:
                    continue
                mask = np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(
                    np.uint8
                )
                mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
                xy = np.round(a[:, :2]).astype(int)
                on = mask[
                    np.clip(xy[:, 1], 0, h - 1), np.clip(xy[:, 0], 0, w - 1)
                ].astype(bool)
                support |= on
                owners.append(
                    dict(id=q["person_id"], joints=np.where(on & valid)[0].tolist())
                )
            n = int(valid.sum())
            supported = int((valid & support).sum())
            tests.append(dict(frame=int(f), n=n, supported=supported, owners=owners))
            if (
                n < 8
                or supported / max(n, 1) < 0.8
                or sum((len(z["joints"]) >= 2 for z in owners)) < 2
            ):
                good = False
                break
        if not good:
            continue
        fresh = []
        ownerids = []
        confirmed = True
        for t in tests:
            f = t["frame"]
            saved = cache / (str(f) + ".npz")
            if saved.exists():
                with np.load(saved) as z:
                    a = np.unpackbits(z["packed"], axis=-1)[
                        :, :, : int(z["shape"][2])
                    ].astype(bool)
                    scores = z["scores"].copy()
            else:
                im = frame(f)
                with tempfile.TemporaryDirectory(prefix="person_probe_") as td:
                    path = Path(td) / "frame.jpg"
                    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    pred = predictor()
                    sid = pred.handle_request(
                        dict(
                            type="start_session",
                            resource_path=str(path),
                            offload_video_to_cpu=True,
                        )
                    )["session_id"]
                    try:
                        out = pred.handle_request(
                            dict(
                                type="add_prompt",
                                session_id=sid,
                                frame_index=0,
                                text="person",
                            )
                        )["outputs"]
                    finally:
                        pred.handle_request(dict(type="close_session", session_id=sid))
                    a = np.asarray(out["out_binary_masks"], bool)
                    scores = np.asarray(out["out_probs"])
                    np.savez_compressed(
                        saved,
                        packed=np.packbits(a, axis=-1),
                        shape=a.shape,
                        scores=scores,
                    )
            rr = ledger[p["observation_ids"][str(f)]]
            xy = np.round(np.asarray(rr["pose"][:3])[:, :2]).astype(int)
            proposals = []
            for mask, score in zip(a, scores):
                if score < 0.8:
                    continue
                support = float(
                    mask[
                        np.clip(xy[:, 1], 0, h - 1), np.clip(xy[:, 0], 0, w - 1)
                    ].mean()
                )
                overlap = []
                for q in o["persons"]:
                    if q["person_id"] == p["person_id"]:
                        continue
                    idx = o["candidate_region_index"].get(
                        str(q["person_id"]) + "/" + str(f)
                    )
                    if idx is None:
                        continue
                    b = np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(bool)
                    iou = float((mask & b).sum() / max((mask | b).sum(), 1))
                    overlap.append((q["person_id"], iou))
                proposals.append(
                    dict(
                        score=float(score),
                        head_support=support,
                        best_existing=(
                            max(overlap, key=lambda x: x[1]) if overlap else None
                        ),
                    )
                )
            fresh.append(dict(frame=f, proposals=proposals))
            aa = [
                z
                for z in proposals
                if z["head_support"] >= 2 / 3
                and z["best_existing"]
                and (z["best_existing"][1] >= 0.9)
            ]
            if len(aa) != 1 or any(
                (
                    z["head_support"] >= 2 / 3
                    and (not z["best_existing"] or z["best_existing"][1] < 0.9)
                    for z in proposals
                )
            ):
                confirmed = False
                break
            ownerids.append(aa[0]["best_existing"][0])
        confirmed = confirmed and len(set(ownerids)) == 1
        proof["mixed"].append(
            dict(
                id=p["person_id"],
                confirmed=confirmed,
                anchors=tests,
                fresh=fresh,
                owner=ownerids[0] if confirmed else None,
            )
        )
    for p in o["persons"]:
        if p["person_id"] in excluded:
            p["role"] = "background"
            p["exclusion_reason"] = (
                "persistently_small_and_defocused_relative_to_cooccurring_main"
            )
        for t in proof["mixed"]:
            if t["id"] == p["person_id"] and t["confirmed"]:
                p["role"] = "duplicate_observation"
                p["exclusion_reason"] = (
                    "regionless_mixed_skeleton_with_fresh_head_region_matching_existing_entity"
                )
                p["legacy_duplicate_owner"] = t["owner"]
    cap.release()
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    o["algorithm_version"] = "legacy"
    o["candidate_only_not_formal_metrics"] = False
    assert sorted(
        ((f, tuple(b)) for p in base["persons"] for (f, b) in p["frames"].items())
    ) == sorted(((f, tuple(b)) for p in o["persons"] for (f, b) in p["frames"].items()))
    return (o, proof, remap)


@preserve_autocast
def run(observations, regions, ledger, inherited, runtime, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = CandidateRegions(observations, ledger, inherited)
    extract_video(
        ledger["video"],
        None,
        np.empty((0, 512), np.float32),
        out / "video_features",
        runtime,
        region_reader=source,
    )
    records = read(out / "video_features/clothing.json")["records"]
    parent = copy.deepcopy(observations)
    book = check(parent, ledger, runtime.sam(32), out / "context")
    for p in parent["persons"]:
        if p["person_id"] in book["excluded"]:
            p["role"] = "nonperson"
            p["exclusion_reason"] = "book_contained_depiction_all_observations"
    parent["person_count"] = sum(
        (p.get("role", "main") == "main" for p in parent["persons"])
    )
    (o, proof, remap) = refine(
        parent, records, lambda: runtime.sam(32), out / "mixed", ledger
    )
    save(out / "CONTEXT.json", dict(book=book, refinement=proof))
    save(out / "temporal_observations.json", o)
    (o, continuity) = merge_continuity(o, proof["temporal"], records, ledger)
    save(out / "CONTINUITY.json", continuity)
    photo = TrackedPhoto(runtime.sam(32)).run(o)
    save(out / "PHOTO.json", photo)
    import cv2

    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
        (h, w) = map(int, z["shape"][-2:])
    contours = {}
    for key, idx in o["candidate_region_index"].items():
        mask = np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(np.uint8)
        (found, _) = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours[key] = [x.reshape(-1, 2).tolist() for x in found if len(x) >= 3]
    save(
        out / "REGIONS.json",
        dict(index=o["candidate_region_index"], contours=contours, width=w, height=h),
    )
    o["regions_path"] = str(out / "REGIONS.json")
    save(out / "observations.json", o)
    save(
        out / "COMPLETE.json",
        dict(
            count=o["person_count"],
            state="complete",
            labels_used=False,
            reference_used=False,
        ),
    )
    return o


def scene_probe(o, infer):
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
        (h, w) = map(int, z["shape"][-2:])
    rows = []
    for f in sorted({0, o["frame_count"] // 2, o["frame_count"] - 1}):
        for word in ["poster", "mannequin"]:
            (masks, scores) = infer(f, word)
            for p in o["persons"]:
                if p.get("role", "main") != "main" or str(f) not in p["frames"]:
                    continue
                ix = o["candidate_region_index"].get(str(p["person_id"]) + "/" + str(f))
                sub = (
                    np.unpackbits(packed[ix["row"]], axis=-1)[:, :w].astype(bool)
                    if ix
                    else None
                )
                (x, y, X, Y) = np.rint(p["frames"][str(f)]).astype(int)
                x = max(0, x)
                y = max(0, y)
                X = min(w, X)
                Y = min(h, Y)
                area = int(sub.sum()) if sub is not None else max(1, (X - x) * (Y - y))
                for j, (mask, sc) in enumerate(zip(masks, scores)):
                    cov = (
                        float((mask & sub).sum() / max(1, area))
                        if sub is not None
                        else float(mask[y:Y, x:X].sum() / area)
                    )
                    if cov > 0.5:
                        rows.append(
                            dict(
                                entity=p["person_id"],
                                frame=f,
                                prompt=word,
                                index=j,
                                score=float(sc),
                                coverage=cov,
                                area_ratio=float(mask.sum() / max(1, area)),
                            )
                        )
    return rows


@preserve_autocast
def track_poster(o, runtime, output):
    pred = runtime.sam(32)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    track = {}
    with tempfile.TemporaryDirectory(prefix="poster_") as tmp:
        td = Path(tmp)
        cap = cv2.VideoCapture(o["video"])
        n = o["frame_count"]
        w = int(cap.get(3))
        h = int(cap.get(4))
        for f in range(n):
            (ok, im) = cap.read()
            assert ok
            cv2.imwrite(
                str(td / (str(n - 1 - f).zfill(6) + ".jpg")),
                im,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
        cap.release()
        sid = pred.handle_request(
            dict(type="start_session", resource_path=str(td), offload_video_to_cpu=True)
        )["session_id"]
        try:
            pred.handle_request(
                dict(type="add_prompt", session_id=sid, frame_index=0, text="poster")
            )
            for result in pred.handle_stream_request(
                dict(
                    type="propagate_in_video",
                    session_id=sid,
                    start_frame_index=0,
                    propagation_direction="forward",
                )
            ):
                f = n - 1 - int(result["frame_index"])
                r = result["outputs"]
                track[f] = (
                    np.asarray(r["out_binary_masks"], bool),
                    np.asarray(r["out_probs"]),
                )
        finally:
            pred.handle_request(dict(type="close_session", session_id=sid))
    assert len(track) == n
    arrays = {}
    index = {}
    offset = 0
    chunks = []
    for f, (masks, scores) in sorted(track.items()):
        chunks.append(np.packbits(masks, axis=-1))
        index[str(f)] = {
            "offset": offset,
            "count": len(masks),
            "scores": scores.tolist(),
        }
        offset += len(masks)
    np.savez_compressed(
        dest / "track_regions.npz",
        packed=np.concatenate(chunks, axis=0),
        shape=np.array([h, w]),
    )
    save(dest / "track_index.json", index)
    return dict(directory=str(dest), frames=len(track))


def gap_flow_aliases(observations, ledger):
    o = copy.deepcopy(observations)
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    fresh = [p for p in ps if p.get("region_kind") == "fresh_sam31_track"]
    tests = []
    changes = []
    imcache = {}
    cap = None
    if fresh:
        l = ledger
        obs = {str(r["id"]): r for r in l["observations"]}
        W = l["width"]
        H = l["height"]
        cuts = [
            r["boundary"]
            for r in l.get("shot_boundary_evidence", [])
            if r.get("accepted")
        ]

        def pose(q, f):
            return np.array(
                obs.get(str(q.get("observation_ids", {}).get(str(f))), {}).get(
                    "pose", []
                )
            )

        def image(f):
            nonlocal cap
            if f not in imcache:
                if cap is None:
                    cap = cv2.VideoCapture(o["video"])
                cap.set(1, f)
                (ok, im) = cap.read()
                assert ok
                imcache[f] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            return imcache[f]

        def anchor(a, mask):
            if a.shape != (17, 3):
                return None
            xy = np.rint(a[:, :2]).astype(int)
            valid = (
                (a[:, 2] >= 0.3)
                & (xy[:, 0] >= 0)
                & (xy[:, 0] < W)
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < H)
            )
            sup = np.zeros(17, bool)
            sup[valid] = mask[xy[valid, 1], xy[valid, 0]] > 0
            head = np.where(sup[:5])[0]
            arms = np.where(sup[7:11])[0] + 7
            if len(head) and sup[5] and sup[6] and len(arms):
                return a[
                    [head[np.argmax(a[head, 2])], 5, 6, arms[np.argmax(a[arms, 2])]], :2
                ].astype("float32")
            return None

        for p in fresh:
            ms = {}
            fr = []
            for sf in p["frames"]:
                src = [
                    x
                    for x in p.get("frame_sources", {}).get(sf, [])
                    if x.get("fresh_mask")
                ]
                if len(src) != 1:
                    fr.append(dict(frame=int(sf), owners=[], reason="missing_source"))
                    continue
                with np.load(src[0]["fresh_mask"]) as z:
                    mask = cv2.dilate(
                        np.unpackbits(z["packed"][src[0]["index"]], axis=-1)[
                            :, :W
                        ].astype("uint8"),
                        np.ones((5, 5), np.uint8),
                    )
                ms[int(sf)] = mask
                owners = [
                    q["person_id"]
                    for q in ps
                    if q is not p and anchor(pose(q, int(sf)), mask) is not None
                ]
                fr.append(dict(frame=int(sf), owners=owners))
            ids = [r["owners"][0] for r in fr if len(r["owners"]) == 1]
            candidates = set(ids)
            passed = False
            flow = []
            if (
                len(candidates) == 1
                and len(ids) >= 3
                and all((len(r["owners"]) <= 1 for r in fr))
            ):
                q = next((q for q in ps if q["person_id"] == ids[0]))
                gaps = [r["frame"] for r in fr if not r["owners"]]
                normal = {r["frame"] for r in fr if r["owners"]}
                passed = True
                for f in gaps:
                    near = [
                        g
                        for g in normal
                        if abs(g - f) <= 2
                        and (not any((min(f, g) < b <= max(f, g) for b in cuts)))
                    ]
                    if not near or f not in ms:
                        passed = False
                        flow.append(
                            dict(
                                frame=f,
                                passed=False,
                                reason="no_nearby_observed_anchors",
                            )
                        )
                        continue
                    g = min(near, key=lambda g: abs(g - f))
                    points = anchor(pose(q, g), ms[g])
                    (forward, st, err) = cv2.calcOpticalFlowPyrLK(
                        image(g),
                        image(f),
                        points.reshape(-1, 1, 2),
                        None,
                        winSize=(21, 21),
                        maxLevel=3,
                    )
                    (back, st2, err2) = cv2.calcOpticalFlowPyrLK(
                        image(f), image(g), forward, None, winSize=(21, 21), maxLevel=3
                    )
                    fb = np.linalg.norm(back[:, 0] - points, axis=1)
                    xy = np.rint(forward[:, 0]).astype(int)
                    inside = (
                        (xy[:, 0] >= 0)
                        & (xy[:, 0] < W)
                        & (xy[:, 1] >= 0)
                        & (xy[:, 1] < H)
                    )
                    ok = bool(
                        st.all()
                        and st2.all()
                        and inside.all()
                        and (max(fb) <= 3)
                        and ms[f][
                            xy[:, 1].clip(0, H - 1), xy[:, 0].clip(0, W - 1)
                        ].all()
                    )
                    passed &= ok
                    flow.append(
                        dict(
                            frame=f,
                            from_frame=g,
                            passed=ok,
                            max_fb_error=float(max(fb)),
                            source_points=points.tolist(),
                            target_points=forward[:, 0].tolist(),
                        )
                    )
            test = dict(
                fresh=p["person_id"],
                owner=ids[0] if len(candidates) == 1 else None,
                passed=passed,
                frames=fr,
                flow=flow,
            )
            tests.append(test)
            if passed:
                p["role"] = "duplicate_observation"
                p["initial_owner"] = ids[0]
                p["exclusion_reason"] = (
                    "consistent_head_shoulders_arm_owner_with_bidirectional_gap_flow"
                )
                changes.append(test)
    if cap is not None:
        cap.release()
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    return (o, dict(changes=changes, tests=tests))


def install(observations, alias_changes, poster_directory, output):
    o = copy.deepcopy(observations)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    changes = []
    geo = []
    poster = []
    packed = None
    H = W = None

    def loadpack():
        nonlocal packed, H, W
        if packed is None:
            with np.load(o["candidate_region_bundle"]) as z:
                packed = z["packed"].copy()
                (H, W) = map(int, z["shape"][-2:])
        return packed

    if alias_changes:
        loadpack()
        extra = []
        for t in alias_changes:
            p = next((p for p in o["persons"] if p["person_id"] == t["fresh"]))
            q = next((p for p in o["persons"] if p["person_id"] == t["owner"]))
            q.setdefault("initial_alias_ids", []).append(p["person_id"])
            changes.append(
                dict(
                    kind="duplicate_observation",
                    source=p["person_id"],
                    owner=q["person_id"],
                    flow=t["flow"],
                )
            )
            for f in p["frames"]:
                pk = str(p["person_id"]) + "/" + f
                qk = str(q["person_id"]) + "/" + f
                pi = o["candidate_region_index"].get(pk)
                qi = o["candidate_region_index"].get(qk)
                if pi is None:
                    raise RuntimeError("missing source region")
                mask = np.unpackbits(packed[pi["row"]], axis=-1)[:, :W].astype(bool)
                if qi is not None:
                    mask |= np.unpackbits(packed[qi["row"]], axis=-1)[:, :W].astype(
                        bool
                    )
                (yy, xx) = np.where(mask)
                assert len(xx) > 0
                b = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
                newrow = len(packed) + len(extra)
                extra.append(np.packbits(mask, axis=-1))
                oldbox = q["frames"].get(f)
                q.setdefault("initial_geometry_archive", {})[f] = dict(
                    box=oldbox, region=qi
                )
                q["frames"][f] = b
                q.setdefault("initial_frame_sources", {})[f] = dict(
                    source_entity=p["person_id"],
                    source_region=pi,
                    method="union_of_existing_owned_regions",
                )
                o["candidate_region_index"][qk] = dict(
                    row=newrow,
                    box=b,
                    source_entities=[q["person_id"], p["person_id"]],
                    actual_observed_region_union=True,
                )
                geo.append(
                    dict(owner=q["person_id"], frame=int(f), before=oldbox, after=b)
                )
        newpack = np.concatenate([packed, np.array(extra)], axis=0)
        np.savez_compressed(out / "regions.npz", packed=newpack, shape=np.array([H, W]))
        o["candidate_region_bundle"] = str(out / "regions.npz")
        o["geometry_requires_feature_reextraction"] = True
        packed = newpack
    if poster_directory is not None:
        loadpack()
        td = Path(poster_directory)
        idx = read(td / "track_index.json")
        with np.load(td / "track_regions.npz") as z:
            scene = z["packed"].copy()
            assert tuple(z["shape"]) == (H, W)
        for p in o["persons"]:
            if p.get("role", "main") != "main":
                continue
            ev = []
            for f, b in p["frames"].items():
                ix = o["candidate_region_index"].get(str(p["person_id"]) + "/" + f)
                sub = (
                    np.unpackbits(packed[ix["row"]], axis=-1)[:, :W].astype(bool)
                    if ix
                    else None
                )
                if sub is None:
                    ev.append(
                        dict(frame=int(f), passed=False, reason="no_actual_region")
                    )
                    continue
                v = idx[f]
                tests = []
                for j in range(v["count"]):
                    mask = np.unpackbits(scene[v["offset"] + j], axis=-1)[:, :W].astype(
                        "uint8"
                    )
                    inside = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
                    coverage = float((inside & sub).sum() / max(1, sub.sum()))
                    ratio = float(mask.sum() / max(1, sub.sum()))
                    tests.append(
                        dict(score=v["scores"][j], coverage=coverage, area_ratio=ratio)
                    )
                ev.append(
                    dict(
                        frame=int(f),
                        passed=any(
                            (
                                t["score"] >= 0.5
                                and t["coverage"] >= 0.98
                                and (t["area_ratio"] > 1)
                                for t in tests
                            )
                        ),
                        tests=tests,
                    )
                )
            passed = bool(ev) and all((f["passed"] for f in ev))
            poster.append(dict(entity=p["person_id"], passed=passed, frames=ev))
            if passed:
                p["role"] = "depiction"
                p["exclusion_reason"] = (
                    "all_frame_tracked_poster_container_with_3px_boundary_tolerance"
                )
                changes.append(
                    dict(kind="poster_depiction", entity=p["person_id"], frames=len(ev))
                )
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    save(out / "observations.json", o)
    save(
        out / "OWNERSHIP_PROOF.json",
        dict(changes=changes, geometry_changes=geo, poster=poster),
    )
    return o


from evaluation.detection.observations import Regions
from evaluation.detection.observations import body_features
from evaluation.detection.observations import face_features
from evaluation.detection.observations import geometry
from evaluation.detection.observations import validate_override
from evaluation.detection.continuity import apply
from evaluation import save
from evaluation import read
from evaluation.detection.regions import CandidateRegions
from evaluation.detection.continuity import merge_continuity
from evaluation.detection.continuity import TrackedPhoto
from evaluation.measurements.video_features import extract_video
