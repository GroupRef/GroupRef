from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
import collections
import copy
import cv2
import json
import numpy as np
import tempfile


@dataclass(frozen=True)
class ContinuityPolicy:
    min_face_frames: int = 8
    min_body_frames: int = 3
    min_face_coherence: float = 0.6
    max_cross_face: float = 0.5
    min_face_contrast: float = 0.25
    min_body_contrast: float = 0.05


def contrast(before, after):
    (a, b) = (np.asarray(before, dtype=float), np.asarray(after, dtype=float))
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Expected compatible observation-by-feature matrices")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite feature evidence")
    (ca, cb) = (a.mean(0), b.mean(0))
    (na, nb) = (np.linalg.norm(ca), np.linalg.norm(cb))
    if min(na, nb) <= 1e-12:
        raise ValueError("Degenerate centroid")
    ca /= na
    cb /= nb
    within_a = float(np.median(a @ ca))
    within_b = float(np.median(b @ cb))
    cross = float(ca @ cb)
    return dict(
        within_before=within_a,
        within_after=within_b,
        cross=cross,
        contrast=min(within_a, within_b) - cross,
    )


def decide_boundary(
    face_before, face_after, body_before, body_after, policy=ContinuityPolicy()
):
    result = dict(
        split=False,
        reason="insufficient_face_evidence",
        face_frames=[len(face_before), len(face_after)],
        body_frames=[len(body_before), len(body_after)],
    )
    if min(result["face_frames"]) < policy.min_face_frames:
        return result
    f = contrast(face_before, face_after)
    result["face"] = f
    conflict = (
        min(f["within_before"], f["within_after"]) >= policy.min_face_coherence
        and f["cross"] < policy.max_cross_face
        and (f["contrast"] >= policy.min_face_contrast)
    )
    if not conflict:
        result["reason"] = "face_not_conflicting"
        return result
    if min(result["body_frames"]) < policy.min_body_frames:
        result["reason"] = "insufficient_body_evidence"
        return result
    b = contrast(body_before, body_after)
    result["body"] = b
    result["split"] = b["contrast"] >= policy.min_body_contrast
    result["reason"] = "joint_conflict" if result["split"] else "body_not_conflicting"
    return result


from evaluation.ops import refine_boundaries


def split_observations(observations, checks):
    people = []
    next_id = max((p["person_id"] for p in observations["persons"]), default=-1) + 1
    for source in observations["persons"]:
        cuts = sorted(
            {
                c["boundary"]
                for c in checks
                if c["person_id"] == source["person_id"] and c["split"]
            }
        )
        bounds = [0] + cuts + [observations["frame_count"]]
        if bounds != sorted(set(bounds)):
            raise ValueError("Invalid shot boundary")
        for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            person = copy.deepcopy(source)
            person.update(
                source_person_id=source["person_id"], source_interval=[lo, hi]
            )
            person["frames"] = {
                f: b for (f, b) in source["frames"].items() if lo <= int(f) < hi
            }
            person["observation_ids"] = {
                f: v
                for (f, v) in source.get("observation_ids", {}).items()
                if lo <= int(f) < hi
            }
            if not person["frames"]:
                continue
            if i:
                person["person_id"] = next_id
                next_id += 1
            people.append(person)
    original = {
        (p["person_id"], f): b
        for p in observations["persons"]
        for (f, b) in p["frames"].items()
    }
    after = [
        ((p["source_person_id"], f), b)
        for p in people
        for (f, b) in p["frames"].items()
    ]
    if len(after) != len(original) or dict(after) != original:
        raise ValueError("Source observation conservation failed")
    return {**observations, "persons": people, "person_count": len(people)}


def evaluate_shared_continuity(observations, parent_query, face_frames, records, cuts):
    cuts = sorted(set(cuts))
    (selected, receipt) = budget_clothing(observations["persons"], records, cuts, 16)
    ff = np.asarray(face_frames)
    bounds = [0] + cuts + [observations["frame_count"]]
    checks = []
    for i, cut in enumerate(cuts, 1):
        (lo, hi) = (bounds[i - 1], bounds[i + 1])
        for person in observations["persons"]:
            pid = person["person_id"]
            q = parent_query.get(pid)
            if q is None:
                continue
            before = ff[(ff[:, 0] == q) & (ff[:, 1] >= lo) & (ff[:, 1] < cut), 5:]
            after = ff[(ff[:, 0] == q) & (ff[:, 1] >= cut) & (ff[:, 1] < hi), 5:]
            if not len(before) or not len(after):
                continue
            body_before = [
                r["descriptor"]
                for r in selected
                if r["track"] == pid and lo <= r["frame"] < cut
            ]
            body_after = [
                r["descriptor"]
                for r in selected
                if r["track"] == pid and cut <= r["frame"] < hi
            ]
            checks.append(
                dict(
                    person_id=pid,
                    boundary=cut,
                    interval=[lo, hi],
                    **decide_boundary(before, after, body_before, body_after),
                )
            )
    return dict(
        observations=split_observations(observations, checks),
        checks=checks,
        sampling=receipt,
        new_model_calls=0,
    )


def propose_links(pairs, weight=0.5, margin=0.05, floor=0.5):
    score = lambda p: weight * p["face"] + (1 - weight) * p["body"]
    controls = [score(p) for p in pairs if p["cooccurs"]]
    if not controls:
        return dict(links=[], reason="no_cooccurrence_controls")
    threshold = max(floor, max(controls) + margin)
    candidates = [
        p
        for p in pairs
        if not p["cooccurs"]
        and min(p["face_frames"]) >= 8
        and (
            p["intervals"][0][1] < p["intervals"][1][0]
            or p["intervals"][1][1] < p["intervals"][0][0]
        )
    ]
    byperson = {}
    for p in candidates:
        for person in (p["a"], p["b"]):
            byperson.setdefault(person, []).append(p)
    links = []
    for p in candidates:
        s = score(p)
        if s <= threshold:
            continue
        if all(
            (
                s - max([score(q) for q in byperson[x] if q is not p], default=-1)
                >= margin
                for x in (p["a"], p["b"])
            )
        ):
            links.append(dict(a=p["a"], b=p["b"], score=s, threshold=threshold))
    return dict(
        links=links,
        threshold=threshold,
        control_max=max(controls),
        reason="candidate_links_only",
    )


def merge_observations(observations, links):
    result = copy.deepcopy(observations)
    people = {p["person_id"]: p for p in result["persons"]}
    original = {
        (r["source_person"], f): r["bbox"]
        for p in people.values()
        for (f, rs) in p["frame_sources"].items()
        for r in rs
    }
    used = set()
    for link in links:
        (a, b) = (link["a"], link["b"])
        if a == b or a in used or b in used:
            raise ValueError("Non-disjoint links")
        used.update([a, b])
        (x, y) = (people[a], people[b])
        if set(x["frames"]) & set(y["frames"]):
            raise ValueError("Cooccurrence veto")
        lineage = []
        for entity in (x, y):
            lineage.extend(
                entity.get(
                    "source_segments",
                    [
                        dict(
                            person_id=entity["person_id"],
                            source_person_id=entity.get("source_person_id"),
                            source_interval=entity.get("source_interval"),
                        )
                    ],
                )
            )
        for field in (
            "frames",
            "frame_sources",
            "observation_ids",
            "recovered_region_paths",
        ):
            if field in y:
                x.setdefault(field, {}).update(y[field])
        x["pose_ids"] = sorted(set(x.get("pose_ids", [])) | set(y.get("pose_ids", [])))
        x["source_segments"] = lineage
        x["source_person_ids"] = sorted(
            {r["source_person"] for rows in x["frame_sources"].values() for r in rows}
        )
        x.pop("source_person_id", None)
        x.pop("source_interval", None)
        x["crossshot_link_evidence"] = link
        del people[b]
    result["persons"] = list(people.values())
    result["person_count"] = len(people)
    result["parent_candidate_version"] = observations.get("candidate_version")
    result["candidate_version"] = "track_CROSSSHOT_SHARED16_CANDIDATE"
    result["physical_count_verified"] = False
    result["association_links"] = copy.deepcopy(links)
    restored = [
        ((r["source_person"], f), r["bbox"])
        for p in people.values()
        for (f, rs) in p["frame_sources"].items()
        for r in rs
    ]
    if len(restored) != len(original) or dict(restored) != original:
        raise ValueError("Source observation conservation failed")
    return result


from evaluation.models import preserve_autocast


def flow_evidence(o, ts):
    out = []
    if not ts:
        return out
    cap = cv2.VideoCapture(o["video"])
    width = int(cap.get(3))
    height = int(cap.get(4))
    z = np.load(o["candidate_region_bundle"])
    packed = z["packed"]
    people = {p["person_id"]: p for p in o["persons"]}

    def mask(pid, f):
        q = o["candidate_region_index"].get(f"{pid}/{f}")
        return (
            None
            if q is None
            else np.unpackbits(packed[q["row"]], axis=-1)[:, :width].astype("uint8")
        )

    def gray(f):
        cap.set(1, f)
        (ok, im) = cap.read()
        assert ok
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    for t in ts:
        for left, right in zip(t["children"], t["children"][1:]):
            a = max(map(int, people[left]["frames"]))
            b = min(map(int, people[right]["frames"]))
            (ma, mb) = (mask(left, a), mask(right, b))
            row = dict(left=left, right=right, start=a, end=b)
            if ma is None or mb is None:
                row["status"] = "missing_endpoint_region"
                out.append(row)
                continue
            images = [gray(f) for f in range(a, b + 1)]
            roi = cv2.erode(ma, np.ones((5, 5), np.uint8))
            pts = cv2.goodFeaturesToTrack(
                images[0], maxCorners=100, qualityLevel=0.02, minDistance=5, mask=roi
            )
            if pts is None or len(pts) < 12:
                row["status"] = "insufficient_corners"
                out.append(row)
                continue
            initial = pts.copy()
            alive = np.ones(len(pts), bool)
            for im, jm in zip(images, images[1:]):
                (nxt, st, err) = cv2.calcOpticalFlowPyrLK(
                    im, jm, pts, None, winSize=(21, 21), maxLevel=3
                )
                alive &= st.ravel().astype(bool)
                pts = nxt
            end = pts.copy()
            for im, jm in zip(images[::-1], images[-2::-1]):
                (nxt, st, err) = cv2.calcOpticalFlowPyrLK(
                    im, jm, pts, None, winSize=(21, 21), maxLevel=3
                )
                alive &= st.ravel().astype(bool)
                pts = nxt
            error = np.linalg.norm(pts[:, 0] - initial[:, 0], axis=1)
            alive &= error <= 1.5
            xy = np.rint(end[:, 0]).astype(int)
            inside = (
                (xy[:, 0] >= 0)
                & (xy[:, 0] < width)
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < height)
            )
            alive &= inside
            xy[:, 0] = xy[:, 0].clip(0, width - 1)
            xy[:, 1] = xy[:, 1].clip(0, height - 1)
            hit = mb[xy[:, 1], xy[:, 0]].astype(bool)
            competitor = 0.0
            for pid, q in people.items():
                if pid == right or str(b) not in q["frames"]:
                    continue
                mm = mask(pid, b)
                if mm is not None:
                    competitor = max(
                        competitor,
                        (
                            float(mm[xy[alive, 1], xy[alive, 0]].mean())
                            if alive.any()
                            else 0.0
                        ),
                    )
            good = alive & hit
            spread = (
                float(cv2.contourArea(cv2.convexHull(initial[good])))
                / max(int(ma.sum()), 1)
                if good.sum() >= 3
                else 0
            )
            row.update(
                status="complete",
                corners=len(initial),
                survived=int(alive.sum()),
                supported=int(good.sum()),
                survival=float(alive.mean()),
                support=float(hit[alive].mean()) if alive.any() else 0.0,
                competitor=competitor,
                spread=spread,
            )
            row["candidate_veto"] = bool(
                good.sum() >= 12
                and row["survival"] >= 0.8
                and (row["support"] >= 0.9)
                and (competitor <= 0.2)
                and (spread >= 0.1)
            )
            out.append(row)
    cap.release()
    z.close()
    return out


def fresh_duplicates(o, records, source_ledger):
    out = []
    fresh = [
        p
        for p in o["persons"]
        if p.get("role", "main") == "main"
        and p.get("region_kind") == "fresh_sam31_track"
    ]
    if not fresh:
        return out
    vec = {}
    for p in o["persons"]:
        rs = [
            r["descriptor"]
            for r in records
            if r["track"] == p.get("legacy_parent_entity", p["person_id"])
            and str(r["frame"]) in p["frames"]
        ]
        if rs:
            a = np.array(rs)
            a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-09)
            v = a.mean(0)
            vec[p["person_id"]] = v / max(np.linalg.norm(v), 1e-09)
    ledger = {str(r["id"]): r for r in source_ledger["observations"]}
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
        (h, w) = map(int, z["shape"][-2:])
    for p in fresh:
        for q in o["persons"]:
            if (
                q["person_id"] == p["person_id"]
                or q.get("role", "main") != "main"
                or (not q.get("observation_ids"))
            ):
                continue
            if p["person_id"] not in vec or q["person_id"] not in vec:
                continue
            cos = float(vec[p["person_id"]] @ vec[q["person_id"]])
            common = sorted(set(p["frames"]) & set(q["frames"]), key=int)
            if cos < 0.8 or len(common) < 3 or len(common) / len(p["frames"]) < 0.8:
                continue
            contains = []
            heads = []
            multi = []
            for f in common:
                a = p["frames"][f]
                b = q["frames"][f]
                it = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                    0, min(a[3], b[3]) - max(a[1], b[1])
                )
                contains.append(
                    it
                    / max(
                        min(
                            (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
                        ),
                        1,
                    )
                )
                idx = o["candidate_region_index"].get(str(p["person_id"]) + "/" + f)
                if idx is None:
                    continue
                mask = np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(
                    np.uint8
                )
                mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
                owners = []
                for pp in o["persons"]:
                    if (
                        pp["person_id"] == p["person_id"]
                        or pp.get("role", "main") != "main"
                    ):
                        continue
                    rr = ledger.get(str(pp.get("observation_ids", {}).get(f)), {})
                    pose = np.asarray(rr.get("pose", []), float)
                    if pose.shape != (17, 3):
                        continue
                    valid = pose[:3, 2] >= 0.3
                    if valid.sum() < 2:
                        continue
                    xy = np.rint(pose[:3, :2][valid]).astype(int)
                    support = float(
                        mask[xy[:, 1].clip(0, h - 1), xy[:, 0].clip(0, w - 1)].mean()
                    )
                    if pp["person_id"] == q["person_id"]:
                        heads.append(dict(frame=int(f), support=support))
                    if support >= 0.8:
                        owners.append(pp["person_id"])
                if len(owners) > 1:
                    multi.append(dict(frame=int(f), owners=owners))
            passed = bool(
                min(contains) >= 0.95
                and len(heads) >= 3
                and (min((x["support"] for x in heads)) >= 0.8)
                and (not multi)
            )
            out.append(
                dict(
                    fresh=p["person_id"],
                    owner=q["person_id"],
                    cosine=cos,
                    common=len(common),
                    total=len(p["frames"]),
                    contain_min=min(contains),
                    heads=heads,
                    multi=multi,
                    passed=passed,
                )
            )
    return out


def merge_continuity(observations, temporal, records, source_ledger):
    o = copy.deepcopy(observations)
    base = copy.deepcopy(o)
    e = flow_evidence(o, temporal)
    aliases = {}
    changes = []
    for r in e:
        if not r.get("candidate_veto"):
            continue
        people = {p["person_id"]: p for p in o["persons"]}
        left = aliases.get(r["left"], r["left"])
        (a, b) = (people[left], people[r["right"]])
        assert a.get("legacy_parent_entity") == b.get("legacy_parent_entity") and (
            not set(a["frames"]) & set(b["frames"])
        )
        assert a.get("role", "main") == b.get("role", "main") == "main"
        for field in [
            "frames",
            "observation_ids",
            "frame_sources",
            "recovered_region_paths",
            "region_keys",
        ]:
            if field in b:
                a.setdefault(field, {}).update(b[field])
        a["early_continuity_evidence"] = r
        a.setdefault("early_absorbed_entities", []).append(b["person_id"])
        o["persons"].remove(b)
        aliases[b["person_id"]] = left
        for k in list(o["candidate_region_index"]):
            if k.startswith(str(b["person_id"]) + "/"):
                dst = str(left) + "/" + k.split("/")[1]
                assert dst not in o["candidate_region_index"]
                o["candidate_region_index"][dst] = o["candidate_region_index"].pop(k)
        changes.append(r)

    def geo(x):
        return sorted(
            ((f, tuple(b)) for p in x["persons"] for (f, b) in p["frames"].items())
        )

    assert geo(base) == geo(o)
    tests = fresh_duplicates(o, records, source_ledger)
    passed = [x for x in tests if x["passed"]]
    people = {p["person_id"]: p for p in o["persons"]}
    for t in passed:
        if sum((x["fresh"] == t["fresh"] for x in passed)) != 1:
            continue
        (p, q) = (people[t["fresh"]], people[t["owner"]])
        p["role"] = "duplicate_observation"
        p["exclusion_reason"] = "fresh_region_matches_existing_regionless_body_and_head"
        p["early_owner"] = q["person_id"]
        p["early_owner_evidence"] = t
        q.setdefault("early_alias_ids", []).append(p["person_id"])
        for f, b in p["frames"].items():
            pk = str(p["person_id"]) + "/" + f
            qk = str(q["person_id"]) + "/" + f
            if (
                qk in o["candidate_region_index"]
                or pk not in o["candidate_region_index"]
            ):
                continue
            if f not in q["frames"]:
                q["frames"][f] = b
                q.setdefault("early_frame_sources", {})[f] = {
                    "entity": p["person_id"],
                    "frame": int(f),
                }
            o["candidate_region_index"][qk] = copy.deepcopy(
                o["candidate_region_index"][pk]
            )
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    o["all_person_count"] = len(o["persons"])
    return (o, dict(flow=e, duplicates=tests))


class TrackedPhoto:

    def __init__(self, predictor):
        self.pred = predictor

    def detect(self, path):
        sid = self.pred.handle_request(
            dict(
                type="start_session", resource_path=str(path), offload_video_to_cpu=True
            )
        )["session_id"]
        try:
            out = self.pred.handle_request(
                dict(
                    type="add_prompt", session_id=sid, frame_index=0, text="photograph"
                )
            )["outputs"]
            return (
                np.asarray(out["out_binary_masks"], bool),
                np.asarray(out["out_probs"]),
            )
        finally:
            self.pred.handle_request(dict(type="close_session", session_id=sid))

    @preserve_autocast
    def run(self, o):
        with np.load(o["candidate_region_bundle"]) as z:
            packed = z["packed"].copy()
            (h, w) = map(int, z["shape"][-2:])

        def coverage(p, f, mask):
            b = p["frames"][str(f)]
            idx = o["candidate_region_index"].get(str(p["person_id"]) + "/" + str(f))
            sub = (
                np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(bool)
                if idx
                else None
            )
            (x, y, X, Y) = map(int, b)
            x = max(0, x)
            X = min(w, X)
            y = max(0, y)
            Y = min(h, Y)
            area = int(sub.sum()) if sub is not None else (X - x) * (Y - y)
            return (
                (
                    float((mask & sub).sum() / max(area, 1))
                    if sub is not None
                    else float(mask[y:Y, x:X].sum() / max(area, 1))
                ),
                float(mask.sum() / max(area, 1)),
            )

        seeds = []
        probe = []
        terminal = o["frame_count"] - 1
        with tempfile.TemporaryDirectory(prefix="tracked_photo_") as temp:
            temp = Path(temp)
            cap = cv2.VideoCapture(o["video"])
            try:
                for f in sorted({0, o["frame_count"] // 2, terminal}):
                    cap.set(1, f)
                    (ok, im) = cap.read()
                    assert ok
                    jpg = temp / (str(f) + ".jpg")
                    cv2.imwrite(str(jpg), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    (masks, scores) = self.detect(jpg)
                    for p in o["persons"]:
                        if p.get("role", "main") != "main" or str(f) not in p["frames"]:
                            continue
                        for mask, score in zip(masks, scores):
                            if score < 0.8:
                                continue
                            (cover, ratio) = coverage(p, f, mask)
                            if cover > 0.5:
                                row = dict(
                                    id=p["person_id"],
                                    frame=f,
                                    kind="photograph",
                                    score=float(score),
                                    coverage=cover,
                                    area_ratio=ratio,
                                )
                                probe.append(row)
                                if cover >= 0.98 and ratio >= 3 and (f == terminal):
                                    seeds.append(row)
            finally:
                cap.release()
            results = []
            seen = set()
            need = []
            for row in seeds:
                pid = row["id"]
                if pid in seen:
                    continue
                seen.add(pid)
                p = next((p for p in o["persons"] if p["person_id"] == pid))
                need.append((row, p))
            if need:
                frame_dir = temp / "reverse"
                frame_dir.mkdir()
                cap = cv2.VideoCapture(o["video"])
                i = 0
                try:
                    while True:
                        (ok, im) = cap.read()
                        if not ok:
                            break
                        cv2.imwrite(
                            str(frame_dir / (str(terminal - i).zfill(6) + ".png")), im
                        )
                        i += 1
                finally:
                    cap.release()
                assert i == o["frame_count"]
                track = {}
                sid = self.pred.handle_request(
                    dict(
                        type="start_session",
                        resource_path=str(frame_dir),
                        offload_video_to_cpu=True,
                    )
                )["session_id"]
                try:
                    self.pred.handle_request(
                        dict(
                            type="add_prompt",
                            session_id=sid,
                            frame_index=0,
                            text="photograph",
                        )
                    )
                    for result in self.pred.handle_stream_request(
                        dict(
                            type="propagate_in_video",
                            session_id=sid,
                            start_frame_index=0,
                            propagation_direction="forward",
                        )
                    ):
                        f = terminal - int(result["frame_index"])
                        out = result["outputs"]
                        masks = np.asarray(out["out_binary_masks"], bool)
                        scores = np.asarray(out["out_probs"])
                        for row, p in need:
                            if str(f) not in p["frames"]:
                                continue
                            tests = []
                            for mask, score in zip(masks, scores):
                                (cover, ratio) = coverage(p, f, mask)
                                tests.append(
                                    dict(
                                        score=float(score), coverage=cover, ratio=ratio
                                    )
                                )
                            track.setdefault(p["person_id"], []).append(
                                dict(
                                    frame=f,
                                    tests=tests,
                                    passed=any(
                                        (
                                            t["score"] >= 0.5
                                            and t["coverage"] >= 0.98
                                            and (t["ratio"] >= 3)
                                            for t in tests
                                        )
                                    ),
                                )
                            )
                finally:
                    self.pred.handle_request(dict(type="close_session", session_id=sid))
                for row, p in need:
                    frames = track.get(p["person_id"], [])
                    assert {x["frame"] for x in frames} == set(map(int, p["frames"]))
                    results.append(
                        dict(
                            id=p["person_id"],
                            seed=row,
                            frames=frames,
                            passed=bool(frames) and all((x["passed"] for x in frames)),
                        )
                    )
        for r in results:
            if r["passed"]:
                p = next((p for p in o["persons"] if p["person_id"] == r["id"]))
                p["role"] = "nonperson"
                p["exclusion_reason"] = (
                    "depiction_inside_semantically_detected_and_video_tracked_photograph_every_observation"
                )
                p["early_photo_evidence"] = r
        o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
        return dict(probe=probe, tracks=results)


def evidence(o, l, tests):
    out = []
    people = {p["person_id"]: p for p in o["persons"]}
    if not any((t["proposed"] for t in tests)):
        return out
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
        (H, W) = map(int, z["shape"][-2:])
    for left in [-2, -1, 0]:
        for right in [0, 1, 2]:
            for t in tests:
                if not t["proposed"]:
                    continue
                (a, b) = (people[t["a"]], people[t["b"]])
                if min(map(int, a["frames"])) > min(map(int, b["frames"])):
                    (a, b) = (b, a)
                f = max(map(int, a["frames"])) + left
                g = min(map(int, b["frames"])) + right
                ev = dict(
                    a=a["person_id"],
                    b=b["person_id"],
                    frames=[f, g],
                    appearance=t,
                    accepted=False,
                )
                if any((str(fr) not in p["frames"] for (p, fr) in [(a, f), (b, g)])):
                    ev.update(
                        evidence_status="unavailable",
                        reason="no_actual_observation_at_window_frame",
                    )
                    out.append(ev)
                    continue
                masks = [
                    actual_region(o, l, p["person_id"], fr, packed)[0]
                    for (p, fr) in [(a, f), (b, g)]
                ]
                if any((m is None for m in masks)):
                    ev.update(
                        evidence_status="unavailable",
                        reason="explicit_absent_observed_region",
                    )
                    out.append(ev)
                    continue
                masks = [m.astype("uint8") for m in masks]
                cap = cv2.VideoCapture(o["video"])
                cap.set(1, f)
                (ok, im) = cap.read()
                assert ok
                cap.set(1, g)
                (ok, im2) = cap.read()
                assert ok
                cap.release()
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                gray2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
                points = cv2.goodFeaturesToTrack(
                    gray,
                    maxCorners=30,
                    qualityLevel=0.01,
                    minDistance=2,
                    mask=masks[0] * 255,
                )
                if points is None:
                    out.append(ev)
                    continue
                (fw, st, _) = cv2.calcOpticalFlowPyrLK(
                    gray, gray2, points, None, winSize=(15, 15), maxLevel=3
                )
                (bw, st2, _) = cv2.calcOpticalFlowPyrLK(
                    gray2, gray, fw, None, winSize=(15, 15), maxLevel=3
                )
                fb = np.linalg.norm(points[:, 0] - bw[:, 0], axis=1)
                xy = np.rint(fw[:, 0]).astype(int)
                inside = (
                    (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
                )
                good = (
                    st[:, 0].astype(bool) & st2[:, 0].astype(bool) & inside & (fb <= 3)
                )
                target = cv2.dilate(masks[1], np.ones((7, 7), np.uint8))
                support = target[xy[:, 1].clip(0, H - 1), xy[:, 0].clip(0, W - 1)] > 0
                n = int(good.sum())
                ratio = float(support[good].mean()) if n else 0
                ev.update(
                    points=len(points),
                    valid=n,
                    target_support=ratio,
                    median_fb=float(np.median(fb[good])) if n else None,
                    accepted=n >= 3
                    and ratio >= 0.6
                    and (float(np.median(fb[good])) <= 1.5),
                )
                out.append(ev)
    return out


def merge(observations, window):
    passed = {}
    for r in window:
        passed.setdefault((r["a"], r["b"]), []).append(r)
    accepted = {
        k: rr
        for (k, rr) in passed.items()
        if len(rr) == 9 and sum((x["accepted"] for x in rr)) >= 6
    }
    o = copy.deepcopy(observations)
    changes = []
    aliases = {}
    rejected = []

    def resolve(pid):
        while pid in aliases:
            pid = aliases[pid]
        return pid

    for (a, b), proof in accepted.items():
        original_pair = [a, b]
        (a, b) = (resolve(a), resolve(b))
        if a == b:
            continue
        p = next((x for x in o["persons"] if x["person_id"] == a))
        q = next((x for x in o["persons"] if x["person_id"] == b))
        if set(p["frames"]) & set(q["frames"]):
            rejected.append(
                dict(
                    pair=original_pair,
                    resolved_pair=[a, b],
                    reason="same_frame_occupancy_conflict",
                )
            )
            continue
        archive = copy.deepcopy(q)
        aliases[b] = a
        for field, value in q.items():
            if (
                isinstance(value, dict)
                and value
                and set(value).issubset(set(q["frames"]))
            ):
                p.setdefault(field, {}).update(copy.deepcopy(value))
        for f in q["frames"]:
            oldkey = f"{b}/{f}"
            newkey = f"{a}/{f}"
            if oldkey in o["candidate_region_index"]:
                o["candidate_region_index"][newkey] = o["candidate_region_index"].pop(
                    oldkey
                )
        o.setdefault("initial_track_merge_archive", []).append(
            dict(source=archive, target=a, proof=proof)
        )
        o["persons"] = [x for x in o["persons"] if x["person_id"] != b]
        changes.append(
            dict(
                source=b,
                target=a,
                frames=list(map(int, q["frames"])),
                window_passes=sum((x["accepted"] for x in proof)),
                window_total=9,
            )
        )
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    o["all_person_count"] = len(o["persons"])

    def bag(x):
        return collections.Counter(
            (
                json.dumps(
                    [
                        f,
                        box,
                        x["candidate_region_index"].get(str(p["person_id"]) + "/" + f),
                    ],
                    sort_keys=True,
                )
                for p in x["persons"]
                for (f, box) in p["frames"].items()
            )
        )

    if bag(observations) != bag(o):
        raise ValueError("Reentry merge lost measured observations")
    return (
        o,
        dict(
            changes=changes,
            rejected_conflicts=rejected,
            all_observations_conserved=True,
        ),
    )


def apply(observations, records, limit=0.8):
    o = copy.deepcopy(observations)
    next_id = max((p["person_id"] for p in o["persons"]), default=-1) + 1
    output = []
    changes = []
    remap = {}
    for p in o["persons"]:
        pid = p["person_id"]
        fs = sorted(map(int, p["frames"]))
        groups = []
        for f in fs:
            if not groups or f - groups[-1][-1] >= 4:
                groups.append([])
            groups[-1].append(f)
        eligible = p.get("role", "main") == "main" and len(groups) > 1
        stats = []
        for frames in groups:
            rs = [r for r in records if r["track"] == pid and r["frame"] in frames]
            if len(rs) < 4:
                eligible = False
                stats.append(None)
                continue
            v = np.asarray([r["descriptor"] for r in rs], np.float32)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-09)
            mean = v.mean(0)
            mean /= max(np.linalg.norm(mean), 1e-09)
            coh = float(np.median(v @ mean))
            stats.append(dict(mean=mean, cohesion=coh, n=len(rs)))
            if coh < 0.9:
                eligible = False
        boundaries = []
        if eligible:
            for i in range(len(groups) - 1):
                (a, b) = stats[i : i + 2]
                cos = float(a["mean"] @ b["mean"])
                contrast = min(a["cohesion"], b["cohesion"]) - cos
                areas = []
                for g in groups[i : i + 2]:
                    boxes = np.asarray([p["frames"][str(f)] for f in g], float)
                    areas.append(
                        float(
                            np.median(
                                (boxes[:, 2] - boxes[:, 0])
                                * (boxes[:, 3] - boxes[:, 1])
                            )
                        )
                    )
                area_ratio = max(areas) / max(min(areas), 1.0)
                if cos < limit and contrast >= 0.15 and (area_ratio <= 1.5):
                    boundaries.append(
                        dict(
                            index=i,
                            cosine=cos,
                            contrast=contrast,
                            left_cohesion=a["cohesion"],
                            right_cohesion=b["cohesion"],
                            gap=groups[i + 1][0] - groups[i][-1] - 1,
                            crop_area_ratio=area_ratio,
                        )
                    )
        if not boundaries:
            output.append(p)
            continue
        cuts = {b["index"] for b in boundaries}
        parts = [[]]
        for i, g in enumerate(groups):
            parts[-1] += g
            if i in cuts:
                parts.append([])
        ids = []
        for j, part in enumerate(parts):
            q = copy.deepcopy(p)
            newid = pid if j == 0 else next_id
            if j:
                next_id += 1
            q["person_id"] = newid
            q["legacy_parent_entity"] = pid
            q["frames"] = {str(f): p["frames"][str(f)] for f in part}
            for field in [
                "observation_ids",
                "frame_sources",
                "recovered_region_paths",
                "region_keys",
            ]:
                if field in q:
                    q[field] = {
                        str(f): p[field][str(f)] for f in part if str(f) in p[field]
                    }
            q["legacy_split_evidence"] = boundaries
            output.append(q)
            ids.append(newid)
            for f in part:
                remap[pid, f] = newid
        changes.append(
            dict(
                parent=pid,
                children=ids,
                parts=[[min(g), max(g), len(g)] for g in parts],
                evidence=boundaries,
            )
        )
    o["persons"] = output
    for field in ["candidate_region_index"]:
        if field in o:
            new = {}
            for key, value in o[field].items():
                (pid, f) = map(int, key.split("/"))
                new[str(remap.get((pid, f), pid)) + "/" + str(f)] = value
            o[field] = new
    o["person_count"] = sum((p.get("role", "main") == "main" for p in output))
    o["algorithm_version"] = "legacy"
    o["candidate_only_not_formal_metrics"] = True
    before = sorted(
        (
            (p["person_id"], f, tuple(b))
            for p in observations["persons"]
            for (f, b) in p["frames"].items()
        )
    )
    after = sorted(
        (
            (p.get("legacy_parent_entity", p["person_id"]), f, tuple(b))
            for p in output
            for (f, b) in p["frames"].items()
        )
    )
    assert before == after, "Observation geometry conservation violated"
    return (o, changes, remap)


class NativeCandidates:

    def __init__(self, root, video_sha256, checkpoint_sha256):
        self.reader = NativeMasks(root, video_sha256, checkpoint_sha256)

    def at(self, frame):
        rows = []
        for direction in ("forward", "backward"):
            for mid, mask in self.reader.load(direction, frame).items():
                rows.append(
                    (
                        mask,
                        dict(
                            path=str(
                                self.reader.root
                                / direction
                                / "masks"
                                / f"{frame:05d}.npz"
                            ),
                            mask_id=mid,
                            direction=direction,
                        ),
                    )
                )
        return rows


def run(
    observations,
    ledger,
    source,
    face_directory,
    native_root,
    checkpoint_sha256,
    runtime,
    output,
):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    faces_dir = Path(face_directory)
    meta = read(faces_dir / "meta.json")
    faces = read(faces_dir / "faces.json")
    original = dict(
        observations,
        video=ledger["video"],
        shot_boundary_seeds=[
            row.get("transnet_peak", row["boundary"])
            for row in ledger["shot_boundary_evidence"]
            if row.get("accepted")
        ],
    )
    cuts = shot_cuts(original, ledger["video"])
    source.h = ledger["height"]
    source.w = ledger["width"]
    item = dict(
        model="current",
        sample_id="current",
        video=ledger["video"],
        expected_frames=original["frame_count"],
    )
    native = NativeCandidates(native_root, ledger["video_sha256"], checkpoint_sha256)
    (canonical, accepted) = build_regions(
        original, item, source, faces, cuts, out / "regions", native, ledger
    )
    models = runtime.video_models()
    initial = extract(
        item,
        original,
        canonical,
        source,
        accepted,
        faces,
        cuts,
        models,
        out / "initial_clothing.json",
    )
    pq = {
        int(row["tids"][0]): int(row["q_index"])
        for row in meta["slot_rows"]
        if row["q_index"] is not None
    }
    with np.load(faces_dir / "identity.npz", allow_pickle=False) as data:
        ff = data["frames"].copy()
    continuity = evaluate_shared_continuity(canonical, pq, ff, initial, cuts)
    split = continuity["observations"]
    for person in split["persons"]:
        for field in ("frame_sources", "recovered_region_paths"):
            if field in person:
                person[field] = {
                    f: v for (f, v) in person[field].items() if f in person["frames"]
                }
    save(
        out / "CONTINUITY.json",
        dict(cuts=cuts, checks=continuity["checks"], sampling=continuity["sampling"]),
    )
    records = (
        extract(
            item,
            original,
            split,
            source,
            accepted,
            faces,
            cuts,
            models,
            out / "split_clothing.json",
        )
        if any((row["split"] for row in continuity["checks"]))
        else initial
    )
    pairs = build_pairs(split, pq, ff, records)
    links = propose_links(pairs)
    final = merge_observations(split, links["links"])
    (selected, sampling) = budget_clothing(final["persons"], records, cuts, 16)
    final["algorithm_version"] = "regional-continuity-intermediate"
    final["physical_count_verified"] = False
    save(out / "observations.json", final)
    save(out / "clothing.json", dict(records=selected, sampling=sampling))
    save(
        out / "ASSOCIATION.json",
        dict(pairs=pairs, links=links, reference_used=False, target_used=False),
    )
    regions = RecoveredRegions(source, accepted)
    regions.h = source.h
    regions.w = source.w
    current = CanonicalRegions(regions, final, original)
    for person in final["persons"]:
        person["box_contract"] = "observed_detection"
    materialize(final, (source.h, source.w), current.get, out / "exported_regions")
    return final


from evaluation.video import budget_clothing
from evaluation.detection.crossshot import actual_region
from evaluation import read
from evaluation import save
from evaluation.detection.native import NativeMasks
from evaluation.detection.fresh import build_regions
from evaluation.detection.fresh import extract
from evaluation.detection.dense import build_pairs
from evaluation.detection.regions import CanonicalRegions
from evaluation.detection.regions import RecoveredRegions
from evaluation.measurements.video_features import shot_cuts
from evaluation.measurements import garment
from evaluation.detection.regions import materialize
