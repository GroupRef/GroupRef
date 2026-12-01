from pathlib import Path
from scipy.optimize import linear_sum_assignment
import copy
import cv2
import json
import numpy as np


def build_pairs(observations, parent_query, face_frames, clothing_records):
    evidence = {}
    pairs = []
    people = observations["persons"]
    for person in people:
        (face, clothes) = route_evidence(
            person, parent_query, face_frames, clothing_records
        )
        if len(face) < 3 or not clothes:
            continue
        vector = face[:, 5:].mean(0)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or norm <= 1e-12:
            raise ValueError("Invalid video face evidence")
        vector /= norm
        body = np.asarray([r["descriptor"] for r in clothes])
        if not np.isfinite(body).all():
            raise ValueError("Invalid video clothing evidence")
        evidence[person["person_id"]] = (vector, body, len(face))
    for i, p in enumerate(people):
        for q in people[i + 1 :]:
            (a, b) = (p["person_id"], q["person_id"])
            if a not in evidence or b not in evidence:
                continue
            (af, ac, an) = evidence[a]
            (bf, bc, bn) = evidence[b]
            pairs.append(
                dict(
                    a=a,
                    b=b,
                    cooccurs=bool(set(p["frames"]) & set(q["frames"])),
                    face=float(af @ bf),
                    body=float(np.median(ac @ bc.T)),
                    face_frames=[an, bn],
                    intervals=[
                        [min(map(int, p["frames"])), max(map(int, p["frames"]))],
                        [min(map(int, q["frames"])), max(map(int, q["frames"]))],
                    ],
                )
            )
    return pairs


def apply(out, dense):
    (out, dense) = map(Path, (out, dense))
    receipt = json.load(open(dense / "DENSE_COMPLETE.json"))
    if not receipt["ready_for_validation"]:
        raise ValueError("Dense run has missing entity evidence")
    o = json.load(open(out / "observations.json"))
    prior = copy.deepcopy(o)
    assign = json.load(open(dense / "ASSIGNMENTS.json"))
    ps = {p["person_id"]: p for p in o["persons"]}
    required = {k for (k, p) in ps.items() if p.get("role", "main") == "main"}
    actual = {r["entity"] for r in assign}
    if not required <= actual:
        raise ValueError("Entity disappeared")
    for p in ps.values():
        p["frames"] = {}
        p["observation_ids"] = {}
        p["frame_sources"] = {}
        p["region_kind"] = "standard_sequential_native"
    byframe = {}
    for r in assign:
        if r["entity"] in ps:
            byframe.setdefault(r["frame"], []).append(r)
    cap = cv2.VideoCapture(o["video"])
    (H, W) = (int(cap.get(4)), int(cap.get(3)))
    cap.release()
    packed = []
    contours = {}
    index = {}
    ownership = {}
    disputes = []
    for f, rs in sorted(byframe.items()):
        z = np.load(rs[0]["cache"])
        (_, H, W) = map(int, z["shape"])
        native = np.unpackbits(z["packed"], axis=-1)[:, :, :W].astype(bool)
        masks = [native[r["mask"]] for r in rs]
        overlap = np.sum(masks, axis=0) > 1
        if overlap.any():
            disputes.append({"frame": f, "pixels": int(overlap.sum())})
        for r, m in zip(rs, masks):
            m = m & ~overlap
            if not m.any():
                continue
            pid = r["entity"]
            key = f"{pid}/{f}"
            (yy, xx) = np.where(m)
            box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            p = ps[pid]
            p["frames"][str(f)] = box
            p["frame_sources"][str(f)] = [
                {
                    "fresh_mask": r["cache"],
                    "index": r["mask"],
                    "frame": f,
                    "basis": "sequential native mask; video-only anchor and motion association",
                }
            ]
            (cnt, _) = cv2.findContours(
                m.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours[key] = [c[:, 0, :].tolist() for c in cnt if len(c) >= 3]
            index[key] = {
                "row": len(packed),
                "box": box,
                "disputed_pixels": int(overlap.sum()),
                "source_key": None,
            }
            packed.append(np.packbits(m, axis=-1))
            ownership.setdefault(str(f), []).append(
                {
                    "entity": pid,
                    "bbox": box,
                    "region_key": key,
                    "source_key": None,
                    "role": p.get("role", "main"),
                }
            )
    if any((not ps[p]["frames"] for p in required)):
        raise ValueError("Main entity lost all exclusive pixels")
    inactive = [p for p in ps.values() if not p["frames"]]
    o["persons"] = [p for p in ps.values() if p["frames"]]
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    o["all_person_count"] = len(o["persons"])
    o["unresolved_prior_background_entities"] = [p["person_id"] for p in inactive]
    o["candidate_region_bundle"] = str(out / "regions.npz")
    o["candidate_region_index"] = index
    o["standard_pending"] = [
        s
        for s in o.get("standard_pending", [])
        if s != "recovered entity dense temporal evidence"
    ]
    o["candidate_only_not_formal_metrics"] = bool(o["standard_pending"])
    o["dense_sequential_proof"] = str(dense / "DENSE_COMPLETE.json")
    o["region_contract"] = (
        "sequentially decoded SAM3.1 native masks; video-only physical association; disputed pixels excluded, all unassigned detections archived"
    )
    np.savez_compressed(
        out / "regions.tmp.npz",
        packed=(
            np.asarray(packed) if packed else np.zeros((0, H, (W + 7) // 8), np.uint8)
        ),
        shape=np.array([H, W]),
    )
    (out / "regions.tmp.npz").replace(out / "regions.npz")
    save(out / "PRE_DENSE_OBSERVATIONS.json", prior)
    save(out / "observations.json", o)
    save(
        out / "REGIONS.json",
        {
            "contours": contours,
            "index": index,
            "unavailable_regions": [],
            "disputes": disputes,
        },
    )
    save(out / "FRAME_OWNERSHIP.json", ownership)
    save(
        out / "DENSE_EXPORT.json",
        {
            "frames": len(byframe),
            "regions": len(index),
            "main_count": o["person_count"],
            "unassigned_evidence": str(dense / "UNASSIGNED.json"),
            "unresolved_background_entities": o["unresolved_prior_background_entities"],
        },
    )
    return o["person_count"]


from evaluation.ops import unit_vector as unit


def run(o, ownership, shot_directory, net, infer, output):
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    sd = Path(shot_directory)
    rows = read(sd / "rows.json")
    E = np.load(sd / "features.npz")["vectors"]
    cuts = read(sd / "RESULT.json")["shot_boundaries"]
    spl = read(sd / "EXISTING_TRACK_SPLIT_QUALITY.json")
    templates = {}
    mapping = {}
    aliases = o.get("standard_aliases", {})
    for m in spl["matches"]:
        row = rows[m["row"]]
        f = str(row["frame"])
        key = f"{m['old_person']}/{f}"
        matches = [e["entity"] for e in ownership.get(f, []) if e["source_key"] == key]
        if not matches and str(m["old_person"]) in aliases:
            matches = [aliases[str(m["old_person"])]]
        if len(matches) == 1:
            mapping[m["row"]] = matches[0]
    linked = read(sd / "LINKED.json")
    for a in o["standard_actions"]:
        if a["type"] == "recover":
            for rr in linked["groups"][a["proof"]["group"]]:
                for ri, row in enumerate(rows):
                    if (
                        row["frame"] == rr["frame"]
                        and row["mask_index"] == rr["mask_index"]
                    ):
                        mapping[ri] = a["person"]
    for ri, pid in mapping.items():
        templates.setdefault((rows[ri]["shot"], pid), []).append(E[ri])
    means = {k: unit(np.mean(v, axis=0)) for (k, v) in templates.items()}
    n = cuts[-1]
    cap = cv2.VideoCapture(o["video"])
    native = []
    assignments = []
    unassigned = []
    prev = {}
    f = 0
    while True:
        (ok, im) = cap.read()
        if not ok:
            break
        shot = int(np.searchsorted(cuts, f, side="right") - 1)
        cache = dest / (str(f) + ".npz")
        vf = dest / (str(f) + "_features.npz")
        (masks, scores) = infer(f, "person", image=im)
        np.savez_compressed(
            cache, packed=np.packbits(masks, axis=-1), shape=masks.shape, scores=scores
        )
        boxes = []
        indices = []
        crops = []
        for j, mask in enumerate(masks):
            (yy, xx) = np.where(mask)
            if not len(xx):
                continue
            (x, y, X, Y) = (
                int(xx.min()),
                int(yy.min()),
                int(xx.max() + 1),
                int(yy.max() + 1),
            )
            crop = im[y:Y, x:X].copy()
            crop[~mask[y:Y, x:X]] = 124
            boxes.append([x, y, X, Y])
            indices.append(j)
            crops.append(crop)
        if vf.exists():
            vec = np.load(vf)["vectors"]
        else:
            vec = net.embed(crops) if crops else np.zeros((0, net.dim))
            np.savez_compressed(vf, vectors=np.asarray(vec))
        pids = []
        for sh, pid in means:
            if sh != shot:
                continue
            entity = next((p for p in o["persons"] if p["person_id"] == pid))
            support = [
                int(t)
                for t in entity["frames"]
                if cuts[shot] <= int(t) < cuts[shot + 1]
            ]
            if support and min(support) <= f <= max(support):
                pids.append(pid)
        pids.sort()
        scores = np.full((len(boxes), len(pids)), -1.0)
        for a, v in enumerate(vec):
            for b, pid in enumerate(pids):
                sim = float(unit(v) @ means[shot, pid])
                previous = prev.get((shot, pid))
                overlap = iou(boxes[a], previous) if previous is not None else 0.0
                if sim >= 0.8 or (sim >= 0.65 and overlap >= 0.25):
                    scores[a, b] = 0.5 * sim + 0.5 * overlap
        (aa, bb) = linear_sum_assignment(-scores)
        used = set()
        current = {}
        for a, b in zip(aa, bb):
            if scores[a, b] < 0:
                continue
            pid = pids[b]
            used.add(a)
            current[shot, pid] = boxes[a]
            assignments.append(
                {
                    "frame": f,
                    "entity": pid,
                    "mask": indices[a],
                    "box": boxes[a],
                    "score": float(scores[a, b]),
                    "cache": str(cache),
                }
            )
        for a in range(len(boxes)):
            if a not in used:
                unassigned.append(
                    {
                        "frame": f,
                        "mask": indices[a],
                        "box": boxes[a],
                        "cache": str(cache),
                    }
                )
        prev = current
        f += 1
        if f % 10 == 0:
            save(
                dest / "PROGRESS.json",
                {
                    "frames": f,
                    "total": n,
                    "assigned": len(assignments),
                    "unassigned": len(unassigned),
                },
            )
    cap.release()
    if f != n:
        raise ValueError(f"Decode incomplete {f}/{n}")
    save(dest / "ASSIGNMENTS.json", assignments)
    save(dest / "UNASSIGNED.json", unassigned)
    supported = {r["entity"] for r in assignments}
    required = {p["person_id"] for p in o["persons"] if p.get("role", "main") == "main"}
    missing = sorted(required - supported)
    save(
        dest / "DENSE_COMPLETE.json",
        {
            "frames": f,
            "entities": len(supported),
            "missing_entity_evidence": missing,
            "unassigned_detections": len(unassigned),
            "ready_for_validation": not missing,
            "not_auto_adopted": True,
            "association_policy": "visibility_interval_v2",
        },
    )
    return read(dest / "DENSE_COMPLETE.json")


from evaluation.video import read_frames


def decode_audit(video):
    cap = cv2.VideoCapture(video)
    n = int(cap.get(7))
    ix = sorted(set(np.linspace(0, n - 1, 8).astype(int).tolist()))
    frames = read_frames(video, ix)
    errors = []
    for i in ix:
        cap.set(1, i)
        (ok, im) = cap.read()
        mae = (
            float(np.abs(im.astype(np.float32) - frames[i].astype(np.float32)).mean())
            if ok
            else None
        )
        errors.append({"frame": i, "mae": mae})
    cap.release()
    return dict(
        wrong=sum((r["mae"] is None or r["mae"] > 1 for r in errors)), errors=errors
    )


def pose_fragments(o, l):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    small = [p for p in ps if 3 <= len(p["frames"]) <= 10 and p.get("pose_ids")]
    proof = []
    obs = {str(x["id"]): x for x in l["observations"]}
    cuts = [x["boundary"] for x in l["shot_boundary_evidence"] if x["accepted"]]

    def pose(p, f):
        q = obs.get(str(p.get("observation_ids", {}).get(str(f))))
        if q is None:
            return None
        v = np.asarray(q.get("pose", []))
        return v if v.shape == (17, 3) else None

    for p in small:
        owners = []
        for q in ps:
            if len(q["frames"]) < 20:
                continue
            evidence = []
            for f in sorted(map(int, p["frames"])):
                a = pose(p, f)
                qs = sorted(map(int, q["frames"]))
                near = min(qs, key=lambda x: abs(x - f))
                b = pose(q, near)
                if (
                    abs(near - f) > 3
                    or a is None
                    or b is None
                    or any((min(f, near) < k <= max(f, near) for k in cuts))
                ):
                    continue
                valid = (a[:, 2] >= 0.5) & (b[:, 2] >= 0.5)
                if valid.sum() < 3:
                    continue
                h = max(
                    p["frames"][str(f)][3] - p["frames"][str(f)][1],
                    q["frames"][str(near)][3] - q["frames"][str(near)][1],
                )
                dist = np.linalg.norm(a[valid, :2] - b[valid, :2], axis=1) / max(1, h)
                if np.max(dist) <= 0.08 and np.mean(dist) <= 0.04:
                    evidence.append(
                        {
                            "frame": f,
                            "owner_frame": near,
                            "joints": int(valid.sum()),
                            "mean_distance": float(dist.mean()),
                            "max_distance": float(dist.max()),
                        }
                    )
            if len(evidence) == len(p["frames"]):
                owners.append({"owner": q["person_id"], "evidence": evidence})
        if owners:
            proof.append(
                {"person": p["person_id"], "owners": owners, "unique": len(owners) == 1}
            )
    return proof


def face_anchor_duplicates(o, ledger):
    ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
    parts = [p for p in ps if not p.get("pose_ids") and 2 <= len(p["frames"]) <= 20]
    out = []
    obs = {str(x["id"]): x for x in ledger["observations"]}
    cuts = [x["boundary"] for x in ledger["shot_boundary_evidence"] if x["accepted"]]
    for p in parts:
        ev = []
        continuity = []
        last = None
        tracks = set()
        valid = True
        for f in sorted(map(int, p["frames"])):
            src = next(
                (
                    s
                    for s in p.get("frame_sources", {}).get(str(f), [])
                    if "fresh_mask" in s
                ),
                None,
            )
            if src is None:
                valid = False
                break
            tracks.add(src.get("track"))
            z = np.load(src["fresh_mask"])
            (_, H, W) = map(int, z["shape"])
            m = np.unpackbits(z["packed"][src["index"]], axis=-1)[:, :W].astype(bool)
            if last is not None:
                continuity.append(
                    {
                        "frame": f,
                        "gap": f - last[0],
                        "overlap": float(
                            (m & last[1]).sum() / max(1, min(m.sum(), last[1].sum()))
                        ),
                    }
                )
            last = (f, m)
            owners = []
            for q in ps:
                if q is p or len(q["frames"]) <= 20:
                    continue
                a = np.asarray(
                    obs.get(str(q.get("observation_ids", {}).get(str(f))), {}).get(
                        "pose", []
                    )
                )
                if a.shape != (17, 3):
                    continue
                hit = [
                    i
                    for i in range(5)
                    if a[i, 2] >= 0.5
                    and 0 <= a[i, 0] < W
                    and (0 <= a[i, 1] < H)
                    and m[int(a[i, 1]), int(a[i, 0])]
                ]
                if len(hit) >= 3:
                    owners.append({"owner": q["person_id"], "face_joints": hit})
            ev.append({"frame": f, "owners": owners})
        names = {q["owner"] for e in ev for q in e["owners"]}
        anchors = [e["frame"] for e in ev if len(e["owners"]) == 1]
        accepted = (
            valid
            and len(tracks) == 1
            and (len(names) == 1)
            and (len(anchors) >= 3)
            and (len(anchors) >= len(ev) / 2)
            and all(
                (
                    len(e["owners"]) <= 1
                    and min((abs(e["frame"] - a) for a in anchors)) <= 2
                    for e in ev
                )
            )
            and all((e["gap"] == 1 and e["overlap"] >= 0.5 for e in continuity))
        )
        if ev and any((ev[0]["frame"] < k <= ev[-1]["frame"] for k in cuts)):
            accepted = False
        out.append(
            {
                "person": p["person_id"],
                "owner": next(iter(names)) if len(names) == 1 else None,
                "eligible": bool(accepted),
                "evidence": ev,
                "continuity": continuity,
            }
        )
    return out


def flow_anchors(o, proposals):
    out = []
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for p in proposals:
        anchors = [e["frame"] for e in p["evidence"] if len(e["owners"]) == 1]
        names = {q["owner"] for e in p["evidence"] for q in e["owners"]}
        if len(names) != 1 or len(anchors) < 3:
            continue
        track = next((q for q in o["persons"] if q["person_id"] == p["person"]))
        fs = sorted(map(int, track["frames"]))
        images = read_frames(o["video"], fs)
        prev = None
        proof = []
        for f in fs:
            src = track["frame_sources"][str(f)][0]
            z = np.load(src["fresh_mask"])
            (_, H, W) = map(int, z["shape"])
            m = np.unpackbits(z["packed"][src["index"]], axis=-1)[:, :W].astype("uint8")
            size = (W // 2, H // 2)
            m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST).astype(bool)
            im = cv2.resize(images[f], size)
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                (pf, pg, pm) = prev
                v = flow.calc(g, pg, None)
                (yy, xx) = np.indices(g.shape, dtype=np.float32)
                mapx = xx + v[:, :, 0]
                mapy = yy + v[:, :, 1]
                wm = cv2.remap(
                    pm.astype("uint8"), mapx, mapy, cv2.INTER_NEAREST
                ).astype(bool)
                wg = cv2.remap(pg, mapx, mapy, cv2.INTER_LINEAR)
                shared = wm & m
                over = float(shared.sum() / max(1, min(wm.sum(), m.sum())))
                photo = (
                    float(np.median(np.abs(g.astype(float) - wg)[shared]))
                    if shared.any()
                    else 255
                )
                proof.append(
                    {
                        "frame": f,
                        "gap": f - pf,
                        "flow_overlap": over,
                        "median_gray_error": photo,
                    }
                )
            prev = (f, g, m)
        passed = all(
            (
                e["gap"] == 1
                and e["flow_overlap"] >= 0.8
                and (e["median_gray_error"] <= 20)
                for e in proof
            )
        ) and all((len(e["owners"]) <= 1 for e in p["evidence"]))
        out.append(
            {
                "person": p["person"],
                "owner": p["owner"],
                "anchors": anchors,
                "flow": proof,
                "eligible": passed,
                "old_eligible": p["eligible"],
            }
        )
    return out


def occlusion_bridges(o, ledger, proposals):
    out = []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for t in proposals:
        if t["owner"] is not None:
            continue
        p = next((p for p in o["persons"] if p["person_id"] == t["person"]))
        obs = {str(x["id"]): x for x in ledger["observations"]}
        last = max(map(int, p["frames"]))
        src = p["frame_sources"][str(last)][0]
        root = Path(src["fresh_mask"]).parent
        z = np.load(src["fresh_mask"])
        (_, H, W) = map(int, z["shape"])
        mask = np.unpackbits(z["packed"][src["index"]], axis=-1)[:, :W].astype("uint8")
        size = (W // 2, H // 2)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST).astype(bool)
        fs = range(last, min(last + 13, o["frame_count"]))
        ims = read_frames(o["video"], fs)
        prev = cv2.cvtColor(cv2.resize(ims[last], size), cv2.COLOR_BGR2GRAY)
        ev = []
        gap = 0
        valid = all((e["gap"] == 1 and e["overlap"] >= 0.5 for e in t["continuity"]))
        owners = []
        for f in list(fs)[1:]:
            if any(
                (
                    x["accepted"] and x["boundary"] == f
                    for x in ledger["shot_boundary_evidence"]
                )
            ):
                valid = False
                break
            now = cv2.cvtColor(cv2.resize(ims[f], size), cv2.COLOR_BGR2GRAY)
            v = dis.calc(now, prev, None)
            (yy, xx) = np.indices(now.shape, dtype=np.float32)
            wx = xx + v[:, :, 0]
            wy = yy + v[:, :, 1]
            warped = cv2.remap(mask.astype("uint8"), wx, wy, cv2.INTER_NEAREST).astype(
                bool
            )
            path = root / f"f{f}.npz"
            matches = []
            if path.exists():
                z = np.load(path)
                m = np.unpackbits(z["packed"], axis=-1)[:, :, :W]
                ms = [
                    cv2.resize(a, size, interpolation=cv2.INTER_NEAREST).astype(bool)
                    for a in m
                ]
                matches = sorted(
                    [
                        (float((a & warped).sum() / max(1, (a | warped).sum())), i)
                        for (i, a) in enumerate(ms)
                    ],
                    reverse=True,
                )
            (score, idx) = matches[0] if matches else (0, None)
            margin = score - (matches[1][0] if len(matches) > 1 else 0)
            anchor = []
            if score >= 0.3 and margin >= 0.15:
                mask = ms[idx]
                gap = 0
                for q in o["persons"]:
                    if (
                        q["person_id"] == p["person_id"]
                        or q.get("role", "main") != "main"
                        or len(q["frames"]) <= 20
                    ):
                        continue
                    a = np.asarray(
                        obs.get(str(q.get("observation_ids", {}).get(str(f))), {}).get(
                            "pose", []
                        )
                    )
                    if a.shape != (17, 3):
                        continue
                    hit = [
                        i
                        for i in range(5)
                        if a[i, 2] >= 0.5
                        and 0 <= a[i, 0] < W
                        and (0 <= a[i, 1] < H)
                        and mask[int(a[i, 1] / 2), int(a[i, 0] / 2)]
                    ]
                    if len(hit) >= 3:
                        anchor.append(q["person_id"])
                if len(anchor) > 1:
                    valid = False
                owners.extend(anchor)
            else:
                back = dis.calc(prev, now, None)
                bx = cv2.remap(back[:, :, 0], wx, wy, cv2.INTER_LINEAR)
                by = cv2.remap(back[:, :, 1], wx, wy, cv2.INTER_LINEAR)
                cycle = np.sqrt((v[:, :, 0] + bx) ** 2 + (v[:, :, 1] + by) ** 2)
                oldgray = cv2.remap(prev, wx, wy, cv2.INTER_LINEAR)
                photo = np.abs(now.astype(float) - oldgray)
                support = float(
                    ((cycle < 2) & (photo < 20) & warped).sum() / max(1, warped.sum())
                )
                mask = warped
                gap += 1
                if support < 0.8:
                    valid = False
            ev.append(
                {
                    "frame": f,
                    "best_iou": score,
                    "margin": margin,
                    "missing_run": gap,
                    "owners": anchor,
                    "mask_index": idx if gap == 0 else None,
                    "gap_cycle_support": support if gap else None,
                }
            )
            prev = now
            if not valid:
                break
            if len(owners) >= 3:
                break
        accepted = valid and len(owners) >= 3 and (len(set(owners)) == 1)
        out.append(
            {
                "person": t["person"],
                "owner": owners[0] if accepted else None,
                "eligible": accepted,
                "evidence": ev,
            }
        )
    return out


from evaluation.metrics import route_evidence
from evaluation import save
from evaluation import read
from evaluation.detection.fragments import iou
