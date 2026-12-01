from collections import Counter
from collections import OrderedDict
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import ast
import bisect
import collections
import copy
import cv2
import hashlib
import itertools
import json
import math
import numpy as np

cv2.setNumThreads(1)
POLICY = dict(
    version="native_bridge",
    maximum_gap_frames=24,
    anchor_window_frames=24,
    context_frames=2,
    minimum_native_path_frames=3,
    pose_confidence=0.5,
    endpoint_window_native_identity_consistency=True,
    endpoint_minimum_pose_points=3,
    endpoint_mask_support=0.75,
    mask_tolerance_radius=3,
    endpoint_region_containment=0.8,
    temporal_mask_iou=0.6,
    bidirectional_mask_iou=0.6,
    unique_mask_margin=0.2,
    independent_torso_points=3,
    independent_torso_support=0.75,
    independent_head_points=3,
    independent_head_support=0.75,
    face_mask_support=0.5,
    face_duplicate_overlap=0.5,
    duplicate_pose_median=0.035,
    duplicate_pose_maximum=0.07,
    duplicate_body_containment=0.8,
    minimum_endpoint_observations_per_side=1,
    appearance_threshold_unchanged=0.8,
)
POLICY_NOTES = {
    "scope": "New continuity witness; no feature threshold changed, no count or annotation consumed.",
    "temporal_and_bidirectional_mask_iou": "New candidate criterion; fixed before evaluation.",
    "endpoint_evidence": "Select the nearest real canonical observation within the fixed 24-frame endpoint window, independently on each side. Require >=3 confident pose points and >=.75 support in both directions and their intersection. Skipped observations remain unchanged.",
    "source_containment": "The .80 containment applies to the explicitly recorded native producer of the current region; the opposite direction is tested by the uniform .60 reciprocal IoU rule, not another .80 silhouette gate.",
    "three_frames": "At least three actual native mask frames, not three independent pose observations on either side.",
    "union": "Local eligible candidates require external global physical cannot-link and coexistence checks before materialization.",
}


def area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def box_ios(a, b):
    return inter(a, b) / min(area(a), area(b))


def iou(a, b):
    z = int(np.count_nonzero(a & b))
    return z / max(1, int(np.count_nonzero(a)) + int(np.count_nonzero(b)) - z)


def containment(a, b):
    z = int(np.count_nonzero(a & b))
    return [z / max(1, int(np.count_nonzero(a))), z / max(1, int(np.count_nonzero(b)))]


def bbox(m):
    (yy, xx) = np.nonzero(m)
    return (
        [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        if len(xx)
        else None
    )


def support(m, k, indices):
    k = np.asarray(k)
    ids = (
        [i for i in indices if k[i, 2] >= POLICY["pose_confidence"]]
        if k.shape == (17, 3)
        else []
    )
    pts = np.rint(k[ids, :2]).astype(int)
    (h, w) = m.shape
    hits = []
    for x, y in pts:
        hits.append(bool(m[y, x]) if 0 <= x < w and 0 <= y < h else False)
    return dict(
        points=len(hits),
        supported=sum(hits),
        fraction=sum(hits) / len(hits) if hits else None,
    )


def supported(s, n, t):
    return s["points"] >= n and s["fraction"] is not None and (s["fraction"] >= t)


def face_support(m, b):
    (h, w) = m.shape
    (x, y) = (max(0, int(b[0])), max(0, int(b[1])))
    (X, Y) = (min(w, math.ceil(b[2])), min(h, math.ceil(b[3])))
    return float(m[y:Y, x:X].mean()) if x < X and y < Y else 0.0


def pose_duplicate(a, b, head_only=False):
    (x, y) = (np.asarray(a["pose"]), np.asarray(b["pose"]))
    if x.shape != (17, 3) or y.shape != (17, 3):
        return False
    good = (x[:, 2] >= POLICY["pose_confidence"]) & (
        y[:, 2] >= POLICY["pose_confidence"]
    )
    if head_only:
        good[5:] = False
    if good.sum() < 3:
        return False
    h = max(1.0, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
    d = np.linalg.norm(x[good, :2] - y[good, :2], axis=1) / h
    return bool(
        np.median(d) <= POLICY["duplicate_pose_median"]
        and d.max() <= POLICY["duplicate_pose_maximum"]
        and (
            head_only
            or box_ios(a["box"], b["box"]) >= POLICY["duplicate_body_containment"]
        )
    )


class NativeMasks:

    def __init__(self, root, video_sha256, checkpoint_sha256):
        self.root = Path(root)
        self.cache = OrderedDict()
        self.files = {}
        self.runs = {}
        self.video_sha256 = video_sha256
        self.allowed_checkpoint = checkpoint_sha256
        self.contract = dict(
            segmentation_model="SAM3.1-multiplex",
            fallback_model=None,
            checkpoint_sha256=checkpoint_sha256,
        )
        for direction in ["forward", "backward"]:
            assert (self.root / direction / "masks").is_dir(), (
                "Native mask directory missing",
                str(self.root),
                direction,
            )
            self.verify_run(direction)

    def verify_run(self, direction):
        rp = self.root / direction / "RUN.json"
        if str(rp) in self.runs:
            return
        run = json.loads(rp.read_text())
        assert run["status"] in ["complete", "completed"]
        assert (
            run["video_sha256"] == self.video_sha256
            and run["checkpoint_sha256"] == self.allowed_checkpoint
        ), ("Native mask model/video mismatch", str(rp))
        assert run["prompt"] == "person"
        declared = run.get("direction")
        source_direction = None
        if declared is None:
            raise ValueError("Current SAM receipt must declare propagation direction")
        assert declared == direction, (
            "Direction mismatch",
            str(rp),
            declared,
            direction,
        )
        self.runs[str(rp)] = dict(
            sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
            checkpoint_sha256=run["checkpoint_sha256"],
            video_sha256=run["video_sha256"],
            direction=direction,
            prompt=run["prompt"],
            direction_source=source_direction or "RUN.direction",
        )

    def load(self, direction, frame):
        key = (direction, int(frame))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        p = self.root / direction / "masks" / f"{frame:05d}.npz"
        if not p.exists():
            raise FileNotFoundError("Native source frame missing: " + str(p))
        else:
            self.verify_run(direction)
            with np.load(p, allow_pickle=False) as z:
                (h, w) = (int(z["shape"][1]), int(z["shape"][2]))
                out = {
                    int(mid): np.unpackbits(z["packed"][i], axis=-1)[:, :w].astype(bool)
                    for (i, mid) in enumerate(z["ids"])
                }
                assert all((m.shape == (h, w) for m in out.values()))
            self.files[str(p)] = dict(
                exists=True, sha256=hashlib.sha256(p.read_bytes()).hexdigest()
            )
        self.cache[key] = out
        while len(self.cache) > 8:
            self.cache.popitem(last=False)
        return out


class ObservationMasks:

    def __init__(self, ledger):
        self.root = Path(ledger["source_root"])
        self.shape = (ledger["height"], ledger["width"])
        self.cache = {}
        self.files = {}
        self.video_sha256 = ledger["video_sha256"]
        self.override_checks = {}

    def load(self, o):
        if o["id"] in self.cache:
            return self.cache[o["id"]]
        r = o.get("visible_region")
        override = o.get("region_override")
        if override:
            assert override["region"] == r, ("Ledger override not installed", o["id"])
        if not r:
            self.cache[o["id"]] = None
            return None
        p = Path(r["mask_file"])
        p = p if p.is_absolute() else self.root / p
        (x, y, X, Y) = map(int, r["crop_box"])
        if r.get("mask_sha256"):
            assert hashlib.sha256(p.read_bytes()).hexdigest() == r["mask_sha256"]
        with np.load(p, allow_pickle=False) as z:
            key = "m" + str(r.get("mask_index", 0))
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
                raise ValueError("Unknown mask encoding " + str(p))
        assert m.shape == (Y - y, X - x), (p, m.shape, r["crop_box"])
        full = np.zeros(self.shape, bool)
        full[y:Y, x:X] = m
        self.cache[o["id"]] = full
        self.files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        if override:
            ev = override["evidence"]
            assert ev.get("video_sha256", self.video_sha256) == self.video_sha256
            if ev.get("observed_full_mask_file"):
                source = Path(ev["observed_full_mask_file"])
                assert (
                    hashlib.sha256(source.read_bytes()).hexdigest()
                    == ev["observed_full_mask_sha256"]
                )
                with np.load(source, allow_pickle=False) as z:
                    (hh, ww) = map(int, z["shape"])
                    actual = (
                        np.unpackbits(z["packed"], axis=-1)[:, :ww]
                        .reshape(hh, ww)
                        .astype(bool)
                    )
                assert np.array_equal(full, actual), (
                    "Override source pixels changed",
                    o["id"],
                )
                self.override_checks[o["id"]] = dict(
                    source=str(source),
                    source_sha256=ev["observed_full_mask_sha256"],
                    current_pixels_exact=True,
                )
            else:
                self.override_checks[o["id"]] = dict(
                    mask_sha256=self.files[str(p)], current_effective_region=True
                )
        return full


def evaluate(ledger, base, native_root, checkpoint_sha256):
    obs = {
        str(o["id"]): {
            k: v
            for (k, v) in o.items()
            if k not in ["baseline_assignment", "entity", "candidate_entities"]
        }
        for o in ledger["observations"]
    }
    owners = {
        str(i): int(e)
        for key in ["body_observation_to_entity", "secondary_observation_to_entity"]
        for (i, e) in base.get(key, {}).items()
    }
    alias = {str(k): str(v) for (k, v) in ledger["canonical_observation_map"].items()}
    canonical_ids = set(map(str, ledger["canonical_observation_ids"]))
    assert canonical_ids == {i for (i, j) in alias.items() if i == j}
    assert set(alias) == set(obs)

    def canonical(i):
        return alias.get(str(i), str(i))

    groups = {
        int(e["id"]): sorted(
            set(
                map(
                    str, e.get("observations", []) + e.get("secondary_observations", [])
                )
            )
            & canonical_ids,
            key=lambda i: (obs[i]["frame"], i),
        )
        for e in base["entities"]
    }
    fs = {e: {obs[i]["frame"] for i in ids} for (e, ids) in groups.items() if ids}
    groups = {e: ids for (e, ids) in groups.items() if ids}
    cuts = ledger.get("shot_boundary_evidence", [])
    cuts = cuts.get("cuts", []) if isinstance(cuts, dict) else cuts
    cuts = sorted(
        (
            int(c.get("boundary", c.get("frame"))) if isinstance(c, dict) else int(c)
            for c in cuts
            if not isinstance(c, dict) or c.get("accepted", True)
        )
    )
    shot = lambda f: bisect.bisect_right(cuts, f)
    native = NativeMasks(native_root, ledger["video_sha256"], checkpoint_sha256)
    regions = ObservationMasks(ledger)
    raws = defaultdict(list)
    faces = defaultdict(list)
    for r in ledger["raw_candidates"]:
        s = r["source"]
        d = s["detection"]
        oid = r.get("canonical_observation_id")
        oid = canonical(oid) if oid is not None else None
        raws[int(s["frame"])].append(
            dict(
                id=str(r["id"]),
                canonical_observation_id=oid,
                owner=owners.get(oid),
                pose=d["keypoints"],
                box=d["box"],
                role=s["role"],
            )
        )
    for fid, f in ledger["faces"].items():
        faces[int(f["frame"])].append(
            dict(id=str(fid), box=f["face_box"], owner=f.get("entity"))
        )

    def source_match(o):
        r = o.get("visible_region")
        source = (r or {}).get("mask_source", {})
        direction = source.get("direction")
        mid = source.get("mask_id")
        rec = dict(observation=o["id"], frame=o["frame"], accepted=False, rejections=[])
        if direction not in ["forward", "backward"] or mid is None:
            rec["rejections"] = ["selected_region_without_unique_native_producer"]
            return rec
        actual = regions.load(o)
        if actual is None:
            rec["rejections"] = ["selected_region_unavailable"]
            return rec
        masks = native.load(direction, o["frame"])
        mid = int(mid)
        if mid not in masks:
            rec["rejections"] = ["selected_native_producer_missing"]
            return rec
        ranked = sorted(
            [(iou(actual, m), i, containment(actual, m)) for (i, m) in masks.items()],
            reverse=True,
        )
        top = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        rec.update(
            direction=direction,
            native_id=mid,
            iou=iou(actual, masks[mid]),
            containment=containment(actual, masks[mid]),
            best_id=top[1],
            best_iou=top[0],
            second_iou=second,
            margin=top[0] - second,
        )
        if (
            top[1] != mid
            or min(rec["containment"]) < POLICY["endpoint_region_containment"]
            or rec["margin"] < POLICY["unique_mask_margin"]
        ):
            rec["rejections"].append(
                "selected_region_native_producer_not_unique_or_supported"
            )
        rec["accepted"] = not rec["rejections"]
        return rec

    def duplicate_groups(rows, head=False):
        groups = []
        for row in rows:
            g = next(
                (g for g in groups if all((pose_duplicate(row, q, head) for q in g))),
                None,
            )
            if g is None:
                groups.append([row])
            else:
                g.append(row)
        return groups

    def physical_competition(m, frame, pair):
        rr = POLICY["mask_tolerance_radius"]
        tol = cv2.dilate(
            m.astype("uint8"), np.ones((2 * rr + 1, 2 * rr + 1), np.uint8)
        ).astype(bool)
        torso = []
        heads = []
        for raw in raws[frame]:
            ts = support(tol, raw["pose"], [5, 6, 11, 12])
            hs = support(tol, raw["pose"], range(5))
            if supported(
                ts,
                POLICY["independent_torso_points"],
                POLICY["independent_torso_support"],
            ):
                torso.append(dict(raw, mask_support=ts))
            if supported(
                hs,
                POLICY["independent_head_points"],
                POLICY["independent_head_support"],
            ):
                heads.append(dict(raw, mask_support=hs))
        tg = duplicate_groups(torso)
        hg = duplicate_groups(heads, True)
        ff = []
        for f in faces[frame]:
            sf = face_support(m, f["box"])
            if sf >= POLICY["face_mask_support"] and (
                not any(
                    (
                        box_ios(f["box"], g["box"]) >= POLICY["face_duplicate_overlap"]
                        for g in ff
                    )
                )
            ):
                ff.append(dict(f, mask_support=sf))
        reasons = []
        if len(tg) > 1:
            reasons.append("multiple_independent_torsos_in_native_mask")
        if len(hg) > 1:
            reasons.append("multiple_independent_heads_in_native_mask")
        if len(ff) > 1:
            reasons.append("multiple_independent_faces_in_native_mask")
        foreign_torso = [
            r
            for g in tg
            for r in g
            if r["owner"] is not None and r["owner"] not in pair
        ]
        foreign_heads = [
            r
            for g in hg
            for r in g
            if r["owner"] is not None and r["owner"] not in pair
        ]
        foreign_faces = [
            f for f in ff if f["owner"] is not None and int(f["owner"]) not in pair
        ]
        if foreign_torso:
            reasons.append("third_entity_torso_occupies_path")
        if foreign_heads:
            reasons.append("third_entity_head_occupies_path")
        if foreign_faces:
            reasons.append("third_entity_face_occupies_path")
        compact = lambda r: {
            k: r[k] for k in ["id", "canonical_observation_id", "owner", "mask_support"]
        }
        return dict(
            rejections=reasons,
            torso_groups=[[compact(x) for x in g] for g in tg],
            head_groups=[[compact(x) for x in g] for g in hg],
            faces=ff,
        )

    def anchor_check(o, pair):
        own = source_match(o)
        rec = dict(
            observation=o["id"],
            frame=o["frame"],
            source_match=own,
            valid=False,
            rejections=list(own["rejections"]),
        )
        if not own["accepted"]:
            return rec
        direction = own["direction"]
        opposite = "backward" if direction == "forward" else "forward"
        mid = own["native_id"]
        first = native.load(direction, o["frame"])
        other = native.load(opposite, o["frame"])
        m = first[mid]
        ranks = sorted([(iou(m, x), i) for (i, x) in other.items()], reverse=True)
        if not ranks:
            rec["rejections"].append("opposite_native_masks_empty")
            return rec
        (score, oid) = ranks[0]
        second = ranks[1][0] if len(ranks) > 1 else 0.0
        op = other[oid]
        reverse = sorted([(iou(op, x), i) for (i, x) in first.items()], reverse=True)
        rsecond = reverse[1][0] if len(reverse) > 1 else 0.0
        rec["reciprocal_matches"] = {
            direction: dict(
                best_id=oid, iou=score, second_iou=second, margin=score - second
            ),
            opposite: dict(
                best_id=reverse[0][1],
                iou=reverse[0][0],
                second_iou=rsecond,
                margin=reverse[0][0] - rsecond,
            ),
        }
        if (
            score < POLICY["bidirectional_mask_iou"]
            or score - second < POLICY["unique_mask_margin"]
            or reverse[0][1] != mid
            or (reverse[0][0] - rsecond < POLICY["unique_mask_margin"])
        ):
            rec["rejections"].append("anchor_nonunique_reciprocal_native_match")
        ids = {direction: mid, opposite: oid}
        rec["native_ids"] = ids
        fm = first[mid] if direction == "forward" else other[oid]
        bm = other[oid] if direction == "forward" else first[mid]
        rr = POLICY["mask_tolerance_radius"]
        sup = {}
        for name, mask in [
            ("forward", fm),
            ("backward", bm),
            ("intersection", fm & bm),
        ]:
            tol = cv2.dilate(
                mask.astype("uint8"), np.ones((2 * rr + 1, 2 * rr + 1), np.uint8)
            ).astype(bool)
            sp = support(tol, o["pose"], range(17))
            sup[name] = sp
            if not supported(
                sp,
                POLICY["endpoint_minimum_pose_points"],
                POLICY["endpoint_mask_support"],
            ):
                rec["rejections"].append("anchor_" + name + "_pose_not_supported")
        rec["pose_support"] = sup
        rec["physical_competition"] = {}
        for name, mask in [("forward", fm), ("backward", bm)]:
            pc = physical_competition(mask, o["frame"], pair)
            rec["physical_competition"][name] = pc
            rec["rejections"] += [name + "_" + r for r in pc["rejections"]]
        rec["valid"] = not rec["rejections"]
        return rec

    def nearest_anchor(ids, side, boundary, pair):
        seq = [
            obs[i]
            for i in ids
            if (
                boundary - POLICY["anchor_window_frames"] + 1
                <= obs[i]["frame"]
                <= boundary
                if side == "left"
                else boundary
                <= obs[i]["frame"]
                <= boundary + POLICY["anchor_window_frames"] - 1
            )
        ]
        seq.sort(key=lambda o: (abs(o["frame"] - boundary), o["frame"], o["id"]))
        tried = []
        valid = []
        for o in seq:
            check = anchor_check(o, pair)
            tried.append(check)
            if check["valid"]:
                ties = [
                    q for q in seq if q["frame"] == o["frame"] and q["id"] != o["id"]
                ]
                if ties:
                    check["valid"] = False
                    check["rejections"].append(
                        "multiple_canonical_observations_at_anchor_frame"
                    )
                    continue
                valid.append((o, check))
        identities = {
            tuple(sorted(check["native_ids"].items())) for (o, check) in valid
        }
        if len(identities) > 1:
            return (
                None,
                dict(
                    selection_rejections=["endpoint_window_native_identity_conflict"],
                    conflicting_anchors=[
                        dict(
                            observation=o["id"],
                            frame=o["frame"],
                            native_ids=check["native_ids"],
                        )
                        for (o, check) in valid
                    ],
                ),
                tried,
            )
        if valid:
            return (valid[0][0], valid[0][1], tried)
        return (None, None, tried)

    candidates = []
    short_counts = Counter()
    for a, b in combinations(sorted(groups), 2):
        common = sorted(fs[a] & fs[b])
        c = dict(
            a=a,
            b=b,
            accepted=False,
            eligible=False,
            rejections=[],
            source="native_bidirectional_mask_path",
        )
        if common:
            short_counts["coexisting_pair"] += 1
            c.update(
                rejections=["physical_frame_cooccurrence"], coexisting_frames=common
            )
            candidates.append(c)
            continue
        (ea, eb) = (a, b) if max(fs[a]) < min(fs[b]) else (b, a)
        if max(fs[ea]) >= min(fs[eb]):
            short_counts["interleaved_pair"] += 1
            c["rejections"] = ["temporally_interleaved_entities"]
            candidates.append(c)
            continue
        (end, start) = (max(fs[ea]), min(fs[eb]))
        gap = start - end
        c.update(
            a=ea,
            b=eb,
            left_entity=ea,
            right_entity=eb,
            end_frame=end,
            start_frame=start,
            gap=gap,
        )
        if gap > POLICY["maximum_gap_frames"]:
            short_counts["outside_gap"] += 1
            c["rejections"] = ["outside_native_bridge_gap"]
            candidates.append(c)
            continue
        if shot(end) != shot(start):
            c["rejections"] = ["shot_boundary"]
            candidates.append(c)
            continue
        c["boundary_observations"] = {
            "left": [i for i in groups[ea] if obs[i]["frame"] == end],
            "right": [i for i in groups[eb] if obs[i]["frame"] == start],
        }
        (lo, lc, lt) = nearest_anchor(groups[ea], "left", end, {a, b})
        (ro, rc, rt) = nearest_anchor(groups[eb], "right", start, {a, b})
        c["anchor_trials"] = {"left": lt, "right": rt}
        if lo is None or ro is None:
            c["rejections"] = (
                ["no_reliable_real_endpoint_anchor"]
                + (lc or {}).get("selection_rejections", [])
                + (rc or {}).get("selection_rejections", [])
            )
            c["anchor_selection_conflicts"] = {"left": lc, "right": rc}
            candidates.append(c)
            continue
        c["source_observations"] = [lo["id"], ro["id"]]
        c["anchor_frames"] = [lo["frame"], ro["frame"]]
        c["anchor_offsets"] = [end - lo["frame"], ro["frame"] - start]
        c["endpoint_masks"] = {"left": lc["source_match"], "right": rc["source_match"]}
        c["endpoint_pose"] = [
            dict(
                side=side,
                observation=o["id"],
                frame=o["frame"],
                directions=anchor["pose_support"],
            )
            for (side, o, anchor) in [("left", lo, lc), ("right", ro, rc)]
        ]
        fid = lc["native_ids"]["forward"]
        bid = lc["native_ids"]["backward"]
        c["native_ids"] = dict(forward=fid, backward=bid)
        if rc["native_ids"] != {"forward": fid, "backward": bid}:
            c["rejections"] = ["reliable_anchor_native_paths_differ"]
            candidates.append(c)
            continue
        c["anchor_gap"] = ro["frame"] - lo["frame"]
        if c["anchor_gap"] > POLICY["maximum_gap_frames"]:
            c["rejections"] = ["reliable_anchor_gap_exceeds_window"]
            candidates.append(c)
            continue
        begin = max(min(fs[ea]), lo["frame"] - POLICY["context_frames"])
        finish = min(max(fs[eb]), ro["frame"] + POLICY["context_frames"])
        c["path_window"] = [begin, finish]
        assert begin <= lo["frame"] <= end < start <= ro["frame"] <= finish
        if shot(begin) != shot(finish):
            c["rejections"].append("context_shot_boundary")
        path = []
        previous = {}
        all_rejections = []
        for frame in range(begin, finish + 1):
            ff = native.load("forward", frame)
            bb = native.load("backward", frame)
            fm = ff.get(fid)
            bm = bb.get(bid)
            r = dict(frame=frame, forward_id=fid, backward_id=bid, rejections=[])
            if fm is None or bm is None:
                r["rejections"] = ["native_path_frame_missing"]
                path.append(r)
                all_rejections += r["rejections"]
                previous = {}
                continue
            r.update(
                forward_pixels=int(fm.sum()),
                backward_pixels=int(bm.sum()),
                forward_box=bbox(fm),
                backward_box=bbox(bm),
                bidirectional_iou=iou(fm, bm),
            )
            for direction, m, other, expected in [
                ("forward", fm, bb, bid),
                ("backward", bm, ff, fid),
            ]:
                ranks = sorted(
                    [(iou(m, x), k) for (k, x) in other.items()], reverse=True
                )
                best = ranks[0]
                second = ranks[1][0] if len(ranks) > 1 else 0.0
                r[direction + "_match"] = dict(
                    best_id=best[1],
                    iou=best[0],
                    second_iou=second,
                    margin=best[0] - second,
                )
                if (
                    best[1] != expected
                    or best[0] < POLICY["bidirectional_mask_iou"]
                    or best[0] - second < POLICY["unique_mask_margin"]
                ):
                    r["rejections"].append(direction + "_nonunique_bidirectional_match")
                if direction in previous:
                    t = iou(previous[direction], m)
                    r[direction + "_previous_iou"] = t
                    if t < POLICY["temporal_mask_iou"]:
                        r["rejections"].append(
                            direction + "_temporal_mask_discontinuity"
                        )
                pc = physical_competition(m, frame, {a, b})
                r[direction + "_physical_competition"] = pc
                r["rejections"] += [
                    direction + "_" + reason for reason in pc["rejections"]
                ]
                previous[direction] = m
            region_checks = []
            for e in [a, b]:
                for oi in groups[e]:
                    o = obs[oi]
                    if o["frame"] != frame or o.get("visible_region") is None:
                        continue
                    own = source_match(o)
                    ok = own["accepted"]
                    if ok:
                        ok = (
                            own["native_id"]
                            == {"forward": fid, "backward": bid}[own["direction"]]
                        )
                    region_checks.append(
                        dict(observation=oi, entity=e, source_match=own, accepted=ok)
                    )
                    if not ok:
                        r["rejections"].append(
                            "entity_region_disagrees_with_its_native_producer_path"
                        )
            r["entity_regions"] = region_checks
            path.append(r)
            all_rejections += r["rejections"]
        c["path"] = path
        if len(path) < POLICY["minimum_native_path_frames"]:
            c["rejections"].append("insufficient_native_path_frames")
        c["rejections"] = sorted(set(c["rejections"] + all_rejections))
        c["eligible"] = not c["rejections"]
        candidates.append(c)
    return dict(
        schema="native_mask_bridge_evidence_v2",
        model=ledger["model"],
        sample_id=ledger["sample_id"],
        video_sha256=ledger["video_sha256"],
        native_root=str(native.root),
        policy=POLICY,
        policy_notes=POLICY_NOTES,
        candidates=candidates,
        summary=dict(
            total_pairs=len(candidates),
            eligible=sum((c["eligible"] for c in candidates)),
            rejection_counts=dict(
                Counter((r for c in candidates for r in c["rejections"]))
            ),
            short_circuit_counts=dict(short_counts),
        ),
        native_files=native.files,
        native_run_receipts=native.runs,
        segmentation_contract=native.contract,
        region_files=regions.files,
        override_checks=regions.override_checks,
        reference_used=False,
        target_count_used=False,
        human_labels_used=False,
        identity_embedding_used=False,
        body_embedding_used=False,
        result_mutated=False,
        global_union_validated=False,
    )


def collect(observations, ledger, native):
    o = observations
    obs = {x["id"]: x for x in ledger["observations"]}
    byframe = {}
    for person in o["persons"]:
        for f, box in person["frames"].items():
            oid = person.get("observation_ids", {}).get(f)
            if oid in obs:
                byframe.setdefault(int(f), []).append(
                    (person["person_id"], box, obs[oid])
                )
    result = []
    for f, people in sorted(byframe.items()):
        masks = native.at(f)
        pairs = []
        for a, ao in masks:
            if ao["direction"] != "forward":
                continue
            (ay, ax) = np.where(a)
            if not len(ax):
                continue
            ab = [int(ax.min()), int(ay.min()), int(ax.max() + 1), int(ay.max() + 1)]
            area = int(a.sum())
            for b, bo in masks:
                if bo["direction"] != "backward":
                    continue
                barea = int(b.sum())
                if min(area, barea) / max(area, barea, 1) < 0.8:
                    continue
                inter = int((a & b).sum())
                iou = inter / max(1, area + barea - inter)
                if iou >= 0.8:
                    shared = a & b
                    (yy, xx) = np.where(shared)
                    bounds = [
                        int(xx.min()),
                        int(yy.min()),
                        int(xx.max() + 1),
                        int(yy.max() + 1),
                    ]
                    pairs.append(
                        (
                            shared,
                            dict(
                                key=f"{ao['mask_id']}:{bo['mask_id']}",
                                iou=iou,
                                box=bounds,
                                area=inter,
                                sources=[ao, bo],
                            ),
                        )
                    )
        for pid, box, ob in people:
            pose = np.asarray(ob["raw_pose"])
            pts = pose[pose[:, 2] >= 0.3, :2]
            head = pose[:5]
            head = head[head[:, 2] >= 0.5, :2]
            owners = []
            (x, y, X, Y) = map(int, box)
            union = np.zeros((ledger["height"], ledger["width"]), bool)
            for mask, meta in pairs:
                union |= mask
                coverage = native_routing_support(mask, pts) if len(pts) else 0
                headcov = native_routing_support(mask, head) if len(head) else None
                intersection = int(
                    mask[max(y, 0) : max(Y, 0), max(x, 0) : max(X, 0)].sum()
                )
                inside = intersection / max(1, meta["area"])
                boxiou = intersection / max(
                    1, (X - x) * (Y - y) + meta["area"] - intersection
                )
                if intersection or coverage:
                    owners.append(
                        dict(
                            **meta,
                            pose_support=coverage,
                            head_support=headcov,
                            box_mask_iou=boxiou,
                            mask_inside_box=inside,
                            box_foreground_fraction=intersection
                            / max(1, (X - x) * (Y - y)),
                        )
                    )
            result.append(
                dict(
                    person=pid,
                    frame=f,
                    pose_n=len(pts),
                    head_n=len(head),
                    owners=owners,
                    observation_id=ob["id"],
                    union_pose_support=(
                        native_routing_support(union, pts) if len(pts) else 0
                    ),
                    union_head_support=(
                        native_routing_support(union, head) if len(head) else None
                    ),
                    union_box_fraction=float(
                        union[max(y, 0) : max(Y, 0), max(x, 0) : max(X, 0)].sum()
                    )
                    / max(1, (X - x) * (Y - y)),
                )
            )
        native.reader.cache.clear()
    ev = dict(rows=result)
    exists = {(x["person"], x["frame"]) for x in result}
    missing = [
        (p, int(f), b)
        for p in o["persons"]
        for (f, b) in p["frames"].items()
        if (p["person_id"], int(f)) not in exists
    ]
    n = 0
    l = ledger
    for p, f, box in missing:
        ms = {
            (meta["direction"], meta["mask_id"]): (a, meta)
            for (a, meta) in native.at(f)
        }
        key = p.get("region_keys", {}).get(str(f))
        native.reader.cache.clear()
        if not key:
            continue
        (a, b) = map(int, key.split(":"))
        aa = ms.get(("forward", a))
        bb = ms.get(("backward", b))
        if aa is None or bb is None:
            continue
        mask = aa[0] & bb[0]
        score = mask.sum() / max(1, (aa[0] | bb[0]).sum())
        if score < 0.8:
            continue
        (yy, xx) = np.where(mask)
        bounds = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
        (x, y, X, Y) = map(int, box)
        inter = int(mask[max(0, y) : Y, max(0, x) : X].sum())
        area = int(mask.sum())
        frac = inter / max(1, (X - x) * (Y - y))
        owner = dict(
            key=key,
            iou=float(score),
            box=bounds,
            area=area,
            sources=[aa[1], bb[1]],
            pose_support=0,
            head_support=None,
            box_mask_iou=inter / max(1, area + (X - x) * (Y - y) - inter),
            mask_inside_box=inter / max(1, area),
            box_foreground_fraction=frac,
        )
        ev["rows"].append(
            dict(
                person=p["person_id"],
                frame=f,
                pose_n=0,
                head_n=0,
                owners=[owner],
                observation_id=None,
                union_pose_support=0,
                union_head_support=None,
                union_box_fraction=frac,
                evidence_basis="existing_component_region_pair_reverified",
            )
        )
        n += 1
    return ev["rows"]


def refine_anatomical(o, pairs, cores, cuts):

    def biou(a, b):
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        return inter / max(
            1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        )

    out = copy.deepcopy(o)
    archive = {p["person_id"]: p for p in o["source_observation_archive"]}
    people = {p["person_id"]: p for p in out["persons"]}
    coreids = set(cores.values())
    accepted = []
    for pid, p in list(people.items()):
        if pid in coreids:
            continue
        fs = set(map(int, p["frames"]))
        targets = collections.defaultdict(set)
        if len(fs) < 3 or any((min(fs) <= c <= max(fs) for c in cuts)):
            continue
        for pair in pairs:
            if pid not in [pair["a"], pair["b"]]:
                continue
            other = pair["b"] if pair["a"] == pid else pair["a"]
            if other not in coreids or other not in people:
                continue
            for r in pair["rows"]:
                if str(r["frame"]) not in people[other]["frames"]:
                    continue
                if (
                    r.get("matched_head_anchors", 0) >= 3
                    and r.get("matched_torso_anchors", 0) >= 1
                    and (r["head_distance"] is not None)
                    and (r["head_distance"] <= 0.035)
                    and (r["pose_median"] <= 0.035)
                ):
                    targets[other].add(r["frame"])
        for t, matched in targets.items():
            if len(matched) < 3:
                continue
            pair = next((x for x in pairs if {x["a"], x["b"]} == {pid, t}))
            pr = {r["frame"]: r for r in pair["rows"]}
            direct = frozenset(matched)
            for f in fs - direct:
                if pr.get(f, {}).get("head_distance") is not None:
                    continue
                near = [g for g in direct if abs(f - g) == 1]
                if str(f) in people[t]["frames"] and any(
                    (
                        str(g) in people[t]["frames"]
                        and str(g) in archive[pid]["frames"]
                        and (
                            biou(p["frames"][str(f)], archive[pid]["frames"][str(g)])
                            >= 0.5
                        )
                        and (
                            biou(
                                people[t]["frames"][str(f)], people[t]["frames"][str(g)]
                            )
                            >= 0.5
                        )
                        for g in near
                    )
                ):
                    matched.add(f)
        valid = [
            t for (t, matched) in targets.items() if fs <= matched and len(matched) >= 3
        ]
        if len(valid) != 1:
            continue
        target = valid[0]
        accepted.append(
            dict(
                source=pid,
                target=target,
                frames=sorted(fs),
                reason="repeated_same_frame_head_and_torso_anchors",
            )
        )
        out.setdefault("anatomical_alias_archive", []).append(copy.deepcopy(p))
        del people[pid]
    out["persons"] = list(people.values())
    out["person_count"] = len(people)
    return (out, accepted)


def anchors(row):
    candidates = [
        x
        for x in row["owners"]
        if (row["head_n"] < 2 or x["head_support"] >= 0.5)
        and (
            x["box_mask_iou"] >= 0.3
            or (row["pose_n"] >= 5 and x["pose_support"] >= 0.75)
            or (
                row["head_n"] >= 3
                and x["head_support"] >= 0.75
                and (x["box_mask_iou"] >= 0.15)
            )
        )
    ]
    candidates.sort(
        key=lambda x: x["box_mask_iou"] + 0.1 * x["pose_support"], reverse=True
    )
    if (
        len(candidates) > 1
        and candidates[0]["box_mask_iou"]
        + 0.1 * candidates[0]["pose_support"]
        - candidates[1]["box_mask_iou"]
        - 0.1 * candidates[1]["pose_support"]
        < 0.05
    ):
        return None
    return candidates[0] if candidates else None


def refine(observations, evidence, pairs, cuts):
    original = {p["person_id"]: p for p in observations["persons"]}
    by = {(r["person"], r["frame"]): r for r in evidence if r["person"] in original}
    votes = collections.defaultdict(collections.Counter)
    clean = {}
    for (pid, f), row in by.items():
        a = anchors(row)
        if a:
            votes[pid][a["key"]] += 1
            clean[pid, f] = a
    choices = collections.defaultdict(list)
    for pid, counts in votes.items():
        (key, n) = counts.most_common(1)[0]
        if n >= 3 and n / sum(counts.values()) >= 0.6:
            choices[key].append((n, len(original[pid]["frames"]), pid))
    cores = {k: max(v)[2] for (k, v) in choices.items()}
    core_keys = {pid: k for (k, pid) in cores.items()}
    invalid = set()
    conflict_evidence = []
    dominant = {pid: key for (key, items) in choices.items() for (_, _, pid) in items}
    for p in pairs:
        conflicts = []
        for r in p["rows"]:
            (a, b) = (clean.get((p["a"], r["frame"])), clean.get((p["b"], r["frame"])))
            if (
                a
                and b
                and (a["key"] == b["key"])
                and (dominant.get(p["a"]) == a["key"])
                and (dominant.get(p["b"]) == a["key"])
                and (r["head_distance"] is not None)
                and (r["head_distance"] > 0.035)
            ):
                conflicts.append((r["frame"], a["key"]))
        if len(conflicts) >= 3:
            invalid.update((k for (f, k) in conflicts))
            conflict_evidence.append(dict(a=p["a"], b=p["b"], frames=conflicts))
    for k in invalid:
        core_keys.pop(cores.pop(k), None)
    assigned = collections.defaultdict(lambda: collections.defaultdict(list))
    routing = []
    redundant = []
    for pid, person in original.items():
        for fs, box in person["frames"].items():
            f = int(fs)
            row = by.get((pid, f))
            a = clean.get((pid, f))
            target = pid
            reason = "preserve_unresolved"
            e = None
            if a and a["key"] in cores:
                target = cores[a["key"]]
                reason = "bidirectional_native_anchor"
                e = a
            elif row and pid not in core_keys:
                cand = [
                    x
                    for x in row["owners"]
                    if x["key"] in cores
                    and (row["head_n"] < 2 or x["head_support"] >= 0.5)
                    and (
                        x["pose_support"] >= 0.5
                        and x["box_mask_iou"] >= 0.05
                        or (row["head_n"] >= 2 and x["head_support"] >= 0.75)
                    )
                ]
                cand.sort(
                    key=lambda x: x["box_mask_iou"] + 0.1 * x["pose_support"],
                    reverse=True,
                )
                if len(cand) == 1:
                    e = cand[0]
                    target = cores[e["key"]]
                    reason = "unique_core_partial_observation"
                elif (
                    row["pose_n"] >= 5
                    and row.get("union_pose_support", 0) >= 0.75
                    and (row.get("union_box_fraction", 0) >= 0.25)
                    or (
                        row["pose_n"] >= 4
                        and row.get("union_pose_support", 0) == 1
                        and (row.get("union_box_fraction", 0) >= 0.5)
                        and (
                            len(
                                [
                                    x
                                    for x in row["owners"]
                                    if x["pose_support"] > 0
                                    and x["key"] in cores
                                    and (
                                        str(f) in original[cores[x["key"]]]["frames"]
                                        or any(
                                            (
                                                ff == f and aa["key"] == x["key"]
                                                for ((pp, ff), aa) in clean.items()
                                            )
                                        )
                                    )
                                ]
                            )
                            >= 2
                        )
                    )
                ) and (row["head_n"] < 2 or row.get("union_head_support", 0) >= 0.75):
                    relevant = [
                        x
                        for x in row["owners"]
                        if x["pose_support"] > 0
                        or x.get("box_foreground_fraction", 0) > 0.05
                    ]
                    if relevant and all((x["key"] in cores for x in relevant)):
                        record = dict(
                            source=pid,
                            frame=f,
                            targets=sorted({cores[x["key"]] for x in relevant}),
                            reason="redundant_mixed_observation_explained_by_existing_cores",
                        )
                        redundant.append(record)
                        routing.append(record)
                        continue
            if target != pid:
                target_frames = original[target]["frames"]
                (lo, hi) = (min(map(int, target_frames)), max(map(int, target_frames)))
                if any((min(f, lo) <= c <= max(f, hi) for c in cuts)):
                    target = pid
                    reason = "preserve_cut_ambiguity"
                    e = None
            score = e["box_mask_iou"] if e else -1
            assigned[target][fs].append((score, pid, box, reason, e))
            routing.append(dict(source=pid, frame=f, target=target, reason=reason))
    out = copy.deepcopy(observations)
    new = []
    changed = []
    for target, frames in sorted(assigned.items()):
        p = copy.deepcopy(original[target])
        p["frames"] = {}
        p["frame_sources"] = {}
        p["observation_ids"] = {}
        for fs, options in frames.items():
            (score, source, box, reason, e) = max(
                options, key=lambda x: (x[0], x[1] == target)
            )
            p["frames"][fs] = copy.deepcopy(box)
            origin = original[source]
            p["frame_sources"][fs] = copy.deepcopy(
                origin.get("frame_sources", {}).get(
                    fs, [dict(source_person=source, person=source, bbox=box)]
                )
            )
            if fs in origin.get("observation_ids", {}):
                p["observation_ids"][fs] = origin["observation_ids"][fs]
            if source != target or original[target]["frames"].get(fs) != box:
                changed.append(
                    dict(target=target, frame=int(fs), source=source, reason=reason)
                )
        new.append(p)
    out["persons"] = new
    out["source_observation_archive"] = copy.deepcopy(observations["persons"])
    out["candidate_version"] = "track-frame-owner-candidate3"
    out["candidate_only_not_formal_metrics"] = True
    return (
        out,
        dict(
            cores=cores,
            invalid_shared_cores=sorted(invalid),
            conflict_evidence=conflict_evidence,
            routing=routing,
            redundant=redundant,
            geometry_changes=changed,
        ),
    )


from evaluation.models import full_precision
from evaluation.models import preserve_autocast


def apply(o, ev, surface=None, body=None, anatomy=None, mixed=None):
    o = copy.deepcopy(o)
    actions = []
    ps = {p["person_id"]: p for p in o["persons"]}
    fe = face_evidence(o, ev)
    index = o.get("candidate_region_index", {})
    for pid, p in list(ps.items()):
        if p.get("role", "main") != "main":
            continue
        fs = sorted(map(int, p["frames"]))
        for left, right in zip(fs, fs[1:]):
            if right - left < 10:
                continue
            a = sorted(
                [x for x in fe[pid] if x["frame"] <= left], key=lambda x: x["frame"]
            )[-6:]
            b = sorted(
                [x for x in fe[pid] if x["frame"] >= right], key=lambda x: x["frame"]
            )[:6]
            if min(len(a), len(b)) < 3:
                continue

            def intra(v):
                aa = np.array([x["vector"] for x in v])
                ss = np.einsum("ik,jk->ij", aa, aa)
                return float(np.median(ss[np.triu_indices(len(v), 1)]))

            cross = similarity(a, b)
            if intra(a) < 0.55 or intra(b) < 0.55 or cross is None or (cross >= 0.3):
                continue
            q = copy.deepcopy(p)
            newid = max(ps) + 1
            q["person_id"] = newid
            after = {f for f in p["frames"] if int(f) >= right}
            for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
                if isinstance(p.get(field), dict):
                    q[field] = {f: p[field].pop(f) for f in after if f in p[field]}
            for f in after:
                if f"{pid}/{f}" in index:
                    index[f"{newid}/{f}"] = index.pop(f"{pid}/{f}")
            ps[newid] = q
            fe[newid] = [x for x in fe[pid] if x["frame"] >= right]
            fe[pid] = [x for x in fe[pid] if x["frame"] < right]
            if body:
                body = copy.deepcopy(body)
                for x in body.get("rows", []):
                    if x["pid"] == pid and x["frame"] >= right:
                        x["pid"] = newid
            actions.append(
                dict(
                    type="disappearance_identity_split",
                    person=pid,
                    new_person=newid,
                    boundary=right,
                    gap=right - left,
                    within_before=intra(a),
                    within_after=intra(b),
                    cross_similarity=cross,
                )
            )
            break
    for pid, p in ps.items():
        evidence = [r for r in (surface or {}).get("evidence", []) if r["pid"] == pid]
        hits = [
            r
            for r in evidence
            if r["coverage"]["drawing of a person"] >= 0.4
            and r["coverage"]["sheet of paper"] >= 0.8
        ]
        if p.get("role", "main") == "main" and len(hits) >= 2:
            p["role"] = "nonphysical_surface_candidate"
            actions.append(dict(type="drawing_on_paper", person=pid, evidence=hits))
    heights = {
        pid: float(np.quantile([b[3] - b[1] for b in p["frames"].values()], 0.9))
        for (pid, p) in ps.items()
    }
    top = float(
        np.median(
            sorted(
                [
                    heights[pid]
                    for (pid, p) in ps.items()
                    if p.get("role", "main") == "main"
                ]
            )[-3:]
        )
    )
    for pid, p in ps.items():
        if (
            p.get("role", "main") == "main"
            and p.get("new_track_evidence")
            and (heights[pid] < 0.35 * top)
            and (len(p["frames"]) < 0.5 * o["frame_count"])
        ):
            p["role"] = "background"
            actions.append(
                dict(
                    type="short_small_recovered_candidate",
                    person=pid,
                    relative_height=heights[pid] / max(1, top),
                    duration_fraction=len(p["frames"]) / o["frame_count"],
                )
            )
    for pid, p in ps.items():
        aa = [r for r in (anatomy or {}).get("evidence", []) if r["pid"] == pid]
        if not aa:
            continue
        votes = []
        headvotes = []
        for r in aa:
            heads = [
                v
                for v in r["parts"]["head"]
                if v["inside_fraction"] >= 0.8 and v["box_coverage"] >= 0.08
            ]
            hands = [
                v
                for v in r["parts"]["hand"]
                if v["inside_fraction"] >= 0.8 and v["box_coverage"] >= 0.08
            ]
            votes.append(bool(hands and (not heads)))
            headvotes.append(bool(heads))
        if (
            p.get("role", "main") == "main"
            and p.get("new_track_evidence")
            and (len(votes) >= 2)
            and (sum(votes) >= 2)
        ):
            p["role"] = "unattributed_limb"
            actions.append(
                dict(type="detached_hand_observation", person=pid, evidence=aa)
            )
        (H, W) = ev["frames"][0]["shape"] if ev.get("frames") else (1, 1)
        complete_heads = [
            any(
                (
                    v["inside_fraction"] >= 0.8
                    and v["box"][1] > 2
                    and (v["box"][3] < H - 2)
                    for v in r["parts"]["head"]
                )
            )
            for r in aa
        ]
        edge = np.mean(
            [
                b[0] < 3 or b[1] < 3 or b[2] > W - 3 or (b[3] > H - 3)
                for b in p["frames"].values()
            ]
        )
        sparse = (
            len(p["frames"]) <= 4
            and max(map(int, p["frames"])) - min(map(int, p["frames"]))
            > 0.25 * o["frame_count"]
        )
        if (
            p.get("role", "main") == "main"
            and (not fe[pid])
            and (len(aa) >= 3)
            and (not any(complete_heads))
            and (edge > 0.9 or sparse)
        ):
            p["role"] = "partial_unattributed"
            actions.append(
                dict(
                    type="edge_torso_without_independent_head", person=pid, evidence=aa
                )
            )
        if (
            p.get("role") == "partial_unattributed"
            and len(p["frames"]) >= 8
            and (len(headvotes) >= 3)
            and all(headvotes)
            and (
                max(
                    [
                        similarity(fe[pid], fe[qid]) or -1
                        for (qid, q) in ps.items()
                        if qid != pid and q.get("role", "main") == "main"
                    ]
                    + [-1]
                )
                < 0.45
            )
        ):
            p["role"] = "main"
            actions.append(
                dict(type="restore_head_supported_edge_person", person=pid, evidence=aa)
            )
    for pid, p in ps.items():
        if (
            p.get("role") == "partial_unattributed"
            and len(p["frames"]) >= 8
            and (len(fe[pid]) >= 3)
            and (
                max(
                    [
                        similarity(fe[pid], fe[qid]) or -1
                        for (qid, q) in ps.items()
                        if qid != pid and q.get("role", "main") == "main"
                    ]
                    + [-1]
                )
                < 0.45
            )
        ):
            p["role"] = "main"
            actions.append(
                dict(
                    type="restore_face_supported_edge_person",
                    person=pid,
                    frames=[x["frame"] for x in fe[pid]],
                )
            )
    for pid, p in list(ps.items()):
        if p.get("role", "main") != "main" or len(p["frames"]) > 4 or fe[pid]:
            continue
        pf = sorted(map(int, p["frames"]))
        for qid, q in list(ps.items()):
            if (
                qid == pid
                or q.get("role", "main") != "main"
                or len(q["frames"]) <= len(p["frames"])
                or set(q["frames"]) & set(p["frames"])
            ):
                continue
            qf = sorted(map(int, q["frames"]))
            if not min(pf) < min(qf) < max(pf):
                continue
            match = [
                max(
                    [
                        native_pipeline_iou(p["frames"][str(f)], q["frames"][str(g)])
                        for g in qf
                        if abs(g - f) <= 2
                    ]
                    + [0]
                )
                for f in pf
            ]
            if min(match) < 0.92:
                continue
            o.setdefault("archived_persons", []).append(copy.deepcopy(p))
            for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
                if isinstance(p.get(field), dict):
                    q.setdefault(field, {}).update(p[field])
            for f in p["frames"]:
                if f"{pid}/{f}" in index:
                    index[f"{qid}/{f}"] = index.pop(f"{pid}/{f}")
            del ps[pid]
            actions.append(
                dict(
                    type="interleaved_geometry_fragment",
                    source=pid,
                    target=qid,
                    overlaps=match,
                )
            )
            break
    duplicate_candidates = []
    be = {
        pid: [r for r in (body or {}).get("rows", []) if r["pid"] == pid] for pid in ps
    }
    for a, b in itertools.combinations(list(ps.values()), 2):
        (aid, bid) = (a["person_id"], b["person_id"])
        if a.get("role", "main") != "main" or b.get("role", "main") != "main":
            continue
        common = set(a["frames"]) & set(b["frames"])
        fa = {r["frame"]: r for r in fe[aid]}
        fb = {r["frame"]: r for r in fe[bid]}
        shared = []
        distinct = []
        for f in fa.keys() & fb.keys():
            same = (
                native_pipeline_inter(fa[f]["box"], fb[f]["box"])
                / max(
                    1,
                    min(
                        native_pipeline_area(fa[f]["box"]),
                        native_pipeline_area(fb[f]["box"]),
                    ),
                )
                > 0.8
            )
            (shared if same else distinct).append(f)
        sf = similarity(fe[aid], fe[bid])
        sb = similarity(be[aid], be[bid])
        reason = None
        if len(shared) >= 3 and (not distinct):
            reason = dict(type="shared_native_face_duplicate", shared_frames=shared)
        elif (
            not common
            and min(len(fe[aid]), len(fe[bid])) >= 2
            and (sf is not None)
            and (sf >= 0.8)
            and (sb is not None)
            and (sb >= 0.55)
        ):
            reason = dict(
                type="fragment_identity_bridge", face_similarity=sf, body_similarity=sb
            )
        elif common:
            (small, large) = (a, b) if len(a["frames"]) < len(b["frames"]) else (b, a)
            cover = [
                native_pipeline_inter(small["frames"][f], large["frames"][f])
                / max(1, native_pipeline_area(small["frames"][f]))
                for f in common
            ]
            if (
                small.get("new_track_evidence")
                and (not fe[small["person_id"]])
                and (len(common) >= 3)
                and (len(common) >= 0.5 * len(small["frames"]))
                and (np.median(cover) >= 0.85)
            ):
                reason = dict(
                    type="head_body_containment_alias",
                    frames=len(common),
                    containment=float(np.median(cover)),
                )
        if reason:
            (target, source) = (
                (aid, bid) if len(a["frames"]) >= len(b["frames"]) else (bid, aid)
            )
            duplicate_candidates.append((target, source, reason))
    for aid, bid, proof in duplicate_candidates:
        if aid not in ps or bid not in ps:
            continue
        (a, b) = (ps[aid], ps[bid])
        o.setdefault("archived_persons", []).append(copy.deepcopy(b))
        for f, box in b["frames"].items():
            if f not in a["frames"]:
                a["frames"][f] = box
                for field in ["frame_sources", "observation_ids", "region_keys"]:
                    if f in b.get(field, {}):
                        a.setdefault(field, {})[f] = b[field][f]
                if f"{bid}/{f}" in index:
                    index[f"{aid}/{f}"] = index[f"{bid}/{f}"]
            index.pop(f"{bid}/{f}", None)
        del ps[bid]
        actions.append(dict(source=bid, target=aid, **proof))
    candidates = []
    for a, b in itertools.combinations(list(ps.values()), 2):
        if a.get("role", "main") != "main" or b.get("role", "main") != "main":
            continue
        af = sorted(map(int, a["frames"]))
        bf = sorted(map(int, b["frames"]))
        if set(af) & set(bf):
            continue
        if min(af) > min(bf):
            (a, b) = (b, a)
            (af, bf) = (bf, af)
        gap = min(bf) - max(af)
        over = native_pipeline_iou(a["frames"][str(max(af))], b["frames"][str(min(bf))])
        sim = similarity(fe[a["person_id"]], fe[b["person_id"]])
        if (
            a.get("source_person_id") is not None
            and a.get("source_person_id") == b.get("source_person_id")
            and (a.get("source_interval") == b.get("source_interval"))
            and (0 < gap <= 4)
            and (over >= 0.6)
            and (len(fe[a["person_id"]]) >= 3)
            and (len(fe[b["person_id"]]) >= 3)
            and (sim is not None)
            and (sim >= 0.6)
        ):
            candidates.append(
                (
                    a["person_id"],
                    b["person_id"],
                    dict(gap=gap, iou=over, face_similarity=sim),
                )
            )
    for aid, bid, proof in candidates:
        if aid not in ps or bid not in ps:
            continue
        (a, b) = (ps[aid], ps[bid])
        if set(a["frames"]) & set(b["frames"]):
            continue
        o.setdefault("archived_persons", []).append(copy.deepcopy(b))
        for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
            if isinstance(b.get(field), dict):
                a.setdefault(field, {}).update(b[field])
        for f in b["frames"]:
            old = f"{bid}/{f}"
            new = f"{aid}/{f}"
            if old in index:
                index[new] = index.pop(old)
        del ps[bid]
        actions.append(
            dict(type="continuous_identity_merge", source=bid, target=aid, proof=proof)
        )
    for a in (mixed or {}).get("actions", []):
        pid = a["person"]
        if pid not in ps or ps[pid].get("role", "main") != "main":
            continue
        o.setdefault("archived_persons", []).append(copy.deepcopy(ps[pid]))
        del ps[pid]
        for k in list(index):
            if k.startswith(str(pid) + "/"):
                del index[k]
        attached = []
        for r in (mixed or {}).get("regions", []):
            if r["source_person"] != pid or r["person"] not in ps:
                continue
            owner = r["person"]
            f = str(r["frame"])
            q = ps[owner]
            if f in q["frames"]:
                continue
            q["frames"][f] = r["box"]
            q.setdefault("frame_sources", {})[f] = [
                dict(
                    fresh_mask=mixed["bundle"],
                    index=r["row"],
                    reason="native_component_face_ownership",
                )
            ]
            index[f"{owner}/{f}"] = dict(row=r["row"], extra_bundle=mixed["bundle"])
            attached.append(r)
        actions.append(
            dict(
                type="mixed_known_person_decomposition",
                source=pid,
                proof=a["evidence"],
                attached=attached,
            )
        )
    o["persons"] = list(ps.values())
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    o["algorithm_version"] = "groupref-eval"
    o["candidate_revision"] = "canonical"
    o["candidate_actions"] = actions
    o["candidate_only_not_formal_metrics"] = True
    return o


@full_precision
def native(o, det, ada):
    tasks = {
        p["person_id"]: sorted(
            set(
                [
                    int(x)
                    for x in np.array(sorted(map(int, p["frames"])))[
                        np.linspace(
                            0, len(p["frames"]) - 1, min(7, len(p["frames"]))
                        ).astype(int)
                    ]
                ]
            )
        )
        for p in o["persons"]
    }
    need = {f for fs in tasks.values() for f in fs}
    frames = read_frames(o["video"], need)
    data = []
    aligned = []
    kp = []
    for f, im in frames.items():
        faces = det.detect(im)
        (H, W) = im.shape[:2]
        fr = []
        for face in faces:
            if face["px"] < 20:
                continue
            (crop, k) = E.align_5pt(im, face["kps"])
            idx = len(aligned)
            aligned.append(crop)
            kp.append(k)
            fr.append(
                dict(
                    box=list(map(float, face["box"])),
                    px=float(face["px"]),
                    det=float(face["det"]),
                    vector_index=idx,
                )
            )
        people = []
        for p in o["persons"]:
            if f not in tasks[p["person_id"]]:
                continue
            (x, y, X, Y) = np.rint(p["frames"][str(f)]).astype(int)
            x = max(0, x)
            y = max(0, y)
            X = min(W, X)
            Y = min(H, Y)
            crop = im[y:Y, x:X]
            hist = []
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
                h = h / max(1, np.linalg.norm(h))
                hist = h.tolist()
            people.append(
                dict(
                    pid=p["person_id"], box=[int(x), int(y), int(X), int(Y)], hist=hist
                )
            )
        data.append(dict(frame=f, faces=fr, people=people, shape=[H, W]))
    vectors = ada.embed(aligned, kp) if aligned else []
    for r in data:
        for face in r["faces"]:
            face["vector"] = np.asarray(vectors[face.pop("vector_index")]).tolist()
    return dict(frames=data)


def native_pipeline_support(o, e):
    e = copy.deepcopy(e)
    z = np.load(o["candidate_region_bundle"])
    packed = z["packed"]
    (H, W) = map(int, z["shape"][-2:])
    index = o["candidate_region_index"]
    for r in e["frames"]:
        present = {p["pid"] for p in r["people"]}
        for pp in o["persons"]:
            if pp["person_id"] not in present and str(r["frame"]) in pp["frames"]:
                r["people"].append(
                    dict(
                        pid=pp["person_id"], box=pp["frames"][str(r["frame"])], hist=[]
                    )
                )
        for p in r["people"]:
            ent = index.get(str(p["pid"]) + "/" + str(r["frame"]))
            support = []
            if ent:
                mask = np.unpackbits(packed[ent["row"]], axis=-1)[..., :W]
                for f in r["faces"]:
                    (x, y, X, Y) = np.rint(f["box"]).astype(int)
                    x = max(0, x)
                    y = max(0, y)
                    X = min(W, X)
                    Y = min(H, Y)
                    support.append(
                        float(mask[y:Y, x:X].mean()) if X > x and Y > y else 0.0
                    )
            p["mask_face_support"] = support
    return e


@full_precision
def body(o, net):
    tasks = []
    for p in o["persons"]:
        fs = sorted(map(int, p["frames"]))
        fs = [fs[i] for i in np.linspace(0, len(fs) - 1, min(5, len(fs))).astype(int)]
        tasks.extend(
            (dict(pid=p["person_id"], frame=f, box=p["frames"][str(f)]) for f in fs)
        )
    ims = read_frames(o["video"], {t["frame"] for t in tasks})
    z = np.load(o["candidate_region_bundle"])
    packed = z["packed"]
    (H, W) = map(int, z["shape"][-2:])
    crops = []
    rows = []
    for t in tasks:
        ent = o["candidate_region_index"].get(str(t["pid"]) + "/" + str(t["frame"]))
        if not ent:
            continue
        mask = np.unpackbits(packed[ent["row"]], axis=-1)[..., :W].astype(bool)
        im = ims[t["frame"]].copy()
        im[~mask] = 127
        (x, y, X, Y) = np.rint(t["box"]).astype(int)
        x = max(0, x)
        y = max(0, y)
        X = min(W, X)
        Y = min(H, Y)
        crop = im[y:Y, x:X]
        if not crop.size:
            continue
        crops.append(crop)
        rows.append(t)
    v = net.embed(crops)
    for t, f in zip(rows, v):
        t["vector"] = f.tolist()
    return dict(rows=rows)


def surfaces(o, infer):
    ps = [
        p
        for p in o["persons"]
        if p.get("role", "main") == "main"
        and p.get("new_track_evidence")
        and (not p.get("pose_ids"))
    ]
    tasks = {
        p["person_id"]: [
            int(x)
            for x in np.array(sorted(map(int, p["frames"])))[
                np.linspace(0, len(p["frames"]) - 1, min(3, len(p["frames"]))).astype(
                    int
                )
            ]
        ]
        for p in ps
    }
    needed = {f for fs in tasks.values() for f in fs}
    frames = read_frames(o["video"], needed)
    ev = []
    for f, im in frames.items():
        covers = {}
        for prompt in ["drawing of a person", "sheet of paper"]:
            (mm, _) = infer(f, prompt, image=im)
            mask = mm.any(0) if len(mm) else np.zeros(im.shape[:2], bool)
            covers[prompt] = mask
        for p in ps:
            if f not in tasks[p["person_id"]]:
                continue
            (x, y, X, Y) = np.rint(p["frames"][str(f)]).astype(int)
            x = max(x, 0)
            y = max(y, 0)
            X = min(X, im.shape[1])
            Y = min(Y, im.shape[0])
            cv = {
                k: float(v[y:Y, x:X].mean()) if X > x and Y > y else 0
                for (k, v) in covers.items()
            }
            ev.append(dict(pid=p["person_id"], frame=f, coverage=cv))
    return dict(evidence=ev)


def anatomy(o, e, infer):
    fe = face_evidence(o, e)
    W = e["frames"][0]["shape"][1] if e["frames"] else 0
    ps = [
        p
        for p in o["persons"]
        if p.get("role") == "partial_unattributed"
        and len(p["frames"]) >= 8
        or (
            p.get("role", "main") == "main"
            and (
                len(p["frames"]) <= 4
                or (
                    not fe[p["person_id"]]
                    and np.mean(
                        [b[0] < 3 or b[2] > W - 3 for b in p["frames"].values()]
                    )
                    > 0.9
                )
                or (
                    p.get("new_track_evidence")
                    and p["new_track_evidence"].get("face_frames", 0) <= 5
                )
            )
        )
    ]
    tasks = {
        p["person_id"]: [
            int(x)
            for x in np.array(sorted(map(int, p["frames"])))[
                np.linspace(0, len(p["frames"]) - 1, min(3, len(p["frames"]))).astype(
                    int
                )
            ]
        ]
        for p in ps
    }
    frames = read_frames(o["video"], {f for fs in tasks.values() for f in fs})
    ev = []
    for f, im in frames.items():
        masks = {}
        for prompt in ["head", "hand", "person"]:
            (a, _) = infer(f, prompt, image=im)
            masks[prompt] = a
        for p in ps:
            if f not in tasks[p["person_id"]]:
                continue
            (x, y, X, Y) = np.rint(p["frames"][str(f)]).astype(int)
            x = max(0, x)
            y = max(0, y)
            X = min(im.shape[1], X)
            Y = min(im.shape[0], Y)
            parts = {}
            for k, mm in masks.items():
                parts[k] = []
                for mask in mm:
                    (yy, xx) = np.where(mask)
                    if len(xx) == 0:
                        continue
                    inside = int(mask[y:Y, x:X].sum())
                    parts[k].append(
                        dict(
                            box=[
                                int(xx.min()),
                                int(yy.min()),
                                int(xx.max() + 1),
                                int(yy.max() + 1),
                            ],
                            inside_fraction=inside / int(mask.sum()),
                            box_coverage=inside / max(1, (X - x) * (Y - y)),
                        )
                    )
            ev.append(dict(pid=p["person_id"], frame=f, parts=parts))
    return dict(evidence=ev)


def mixed_candidates(o, e):
    fe = face_evidence(o, e)
    ps = {p["person_id"]: p for p in o["persons"]}
    acts = []
    for pid, p in ps.items():
        if (
            p.get("role", "main") != "main"
            or not p.get("new_track_evidence")
            or len(p["frames"]) > 0.2 * o["frame_count"]
        ):
            continue
        rows = []
        for r in e["frames"]:
            if str(r["frame"]) not in p["frames"]:
                continue
            box = p["frames"][str(r["frame"])]
            faces = []
            for fa in r["faces"]:
                if (
                    fa["box"][1] < 0
                    or fa["px"] < 24
                    or native_pipeline_inter(fa["box"], box)
                    / max(1, native_pipeline_area(fa["box"]))
                    < 0.8
                ):
                    continue
                options = []
                for qid, vs in fe.items():
                    if (
                        qid == pid
                        or ps[qid].get("role", "main") != "main"
                        or len(vs) < 3
                    ):
                        continue
                    scores = sorted(
                        [float(np.dot(fa["vector"], v["vector"])) for v in vs],
                        reverse=True,
                    )
                    options.append((float(np.mean(scores[: min(3, len(scores))])), qid))
                options.sort(reverse=True)
                if not options:
                    continue
                (score, qid) = options[0]
                margin = score - (options[1][0] if len(options) > 1 else 0)
                faces.append(
                    dict(
                        face=fa["box"],
                        owner=qid,
                        score=score,
                        margin=margin,
                        accepted=score >= 0.5 and margin >= 0.2,
                    )
                )
            if faces:
                rows.append(dict(frame=r["frame"], faces=faces))
        if (
            len(rows) >= 3
            and all((f["accepted"] for r in rows for f in r["faces"]))
            and (len({f["owner"] for r in rows for f in r["faces"]}) >= 2)
            and (sum((len(r["faces"]) >= 2 for r in rows)) >= 2)
        ):
            acts.append(dict(person=pid, evidence=rows))
    return acts


def mixed_regions(o, actions, infer, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    packed = []
    frames = read_frames(
        o["video"], {r["frame"] for a in actions for r in a["evidence"]}
    )
    if not frames:
        return dict(actions=[], regions=[])
    (H, W) = next(iter(frames.values())).shape[:2]
    for a in actions:
        for r in a["evidence"]:
            f = r["frame"]
            (masks, _) = infer(f, "person", image=frames[f])
            for fa in r["faces"]:
                owner = next((p for p in o["persons"] if p["person_id"] == fa["owner"]))
                if str(f) in owner["frames"]:
                    continue
                (x, y, X, Y) = np.rint(fa["face"]).astype(int)
                x = max(x, 0)
                y = max(y, 0)
                X = min(X, W)
                Y = min(Y, H)
                scores = [m[y:Y, x:X].mean() for m in masks]
                j = int(np.argmax(scores)) if scores else -1
                if j < 0 or scores[j] < 0.6:
                    continue
                m = masks[j]
                conflicts = []
                for other in r["faces"]:
                    if other["owner"] == fa["owner"]:
                        continue
                    (xx, yy, XX, YY) = np.rint(other["face"]).astype(int)
                    xx = max(xx, 0)
                    yy = max(yy, 0)
                    XX = min(XX, W)
                    YY = min(YY, H)
                    if m[yy:YY, xx:XX].mean() > 0.6:
                        conflicts.append(other["owner"])
                if conflicts:
                    continue
                (yy, xx) = np.where(m)
                row = len(packed)
                packed.append(np.packbits(m, axis=-1))
                rows.append(
                    dict(
                        person=fa["owner"],
                        source_person=a["person"],
                        frame=f,
                        row=row,
                        box=[
                            int(xx.min()),
                            int(yy.min()),
                            int(xx.max() + 1),
                            int(yy.max() + 1),
                        ],
                        face_support=float(scores[j]),
                    )
                )
    np.savez_compressed(
        out / "regions.npz",
        packed=np.asarray(packed, dtype=np.uint8),
        shape=[len(packed), H, W],
    )
    return dict(actions=actions, regions=rows, bundle=str(out / "regions.npz"))


@preserve_autocast
def run(source, runtime, body_encoder, output):
    source = Path(source)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    o = read(source / "observations.json")
    models = runtime.video_models()
    native = native(o, models["det"], models["ada"])
    save(out / "NATIVE.json", native)
    ev = native_pipeline_support(o, native)
    save(out / "MASK_SUPPORT.json", ev)
    body = body(o, body_encoder)
    save(out / "BODY.json", body)
    infer = SemanticFrames(
        o["video"], runtime, out / "semantic_frames", sequential=True, png=True
    )
    surface = surfaces(o, infer)
    save(out / "SURFACES.json", surface)
    anatomy = anatomy(o, ev, infer)
    save(out / "ANATOMY.json", anatomy)
    actions = mixed_candidates(o, ev)
    save(out / "MIXED_PROBE.json", actions)
    mixed = mixed_regions(o, actions, infer, out / "mixed")
    save(out / "MIXED.json", mixed)
    new = apply(o, ev, surface, body, anatomy, mixed)
    final = out / "final"
    final.mkdir()
    original = np.load(new["candidate_region_bundle"])
    packs = list(original["packed"])
    cache = {}
    for v in new.get("candidate_region_index", {}).values():
        if "extra_bundle" in v:
            b = v.pop("extra_bundle")
            if b not in cache:
                cache[b] = np.load(b)["packed"]
            packs.append(cache[b][v["row"]])
            v["row"] = len(packs) - 1
    np.savez_compressed(
        final / "regions.npz",
        packed=np.asarray(packs, dtype=np.uint8),
        shape=original["shape"],
    )
    new["candidate_region_bundle"] = str(final / "regions.npz")
    ps = new["persons"]
    n = sum((p.get("role", "main") == "main" for p in ps))
    assert n == new["person_count"] and len({p["person_id"] for p in ps}) == len(ps)
    if any((not p["frames"] for p in ps if p.get("role", "main") == "main")):
        raise ValueError("Empty main entity")
    save(final / "observations.json", new)
    save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=n,
            output=str(final),
            reference_used=False,
            labels_used=False,
        ),
    )
    return final


from evaluation.detection.fragments import support as native_routing_support
from evaluation.detection.late import area as native_pipeline_area
from evaluation.detection.late import face_evidence
from evaluation.detection.late import inter as native_pipeline_inter
from evaluation.detection.late import iou as native_pipeline_iou
from evaluation.detection.late import similarity
from evaluation.detection.dense import read_frames
from evaluation import read
from evaluation import save
from evaluation.measurements import face as E
from evaluation.detection.segmentation import SemanticFrames
