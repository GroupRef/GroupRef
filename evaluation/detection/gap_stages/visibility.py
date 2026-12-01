from pathlib import Path
import collections
import cv2
import json
import math
import numpy as np


def background_recheck(D, ledger, shot_directory=None, dense_directory=None):
    E = json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    res = []
    for e in E:
        d = Path(e["source"])
        o = json.load(open(cohort[e["id"]]["source"]))
        proofs = [
            a["proof"]
            for a in o.get("standard_actions", [])
            if a["type"] == "background"
        ]
        cuts = json.load(open(d / "RESULT.json"))["shot_boundaries"]
        cand = []
        for a in proofs:
            p = next((p for p in o["persons"] if p["person_id"] == a["person"]), None)
            if not p:
                continue
            shots = {sum((int(f) >= k for k in cuts)) - 1 for f in p["frames"]}
            coverage = len(p["frames"]) / o["frame_count"]
            if (
                a["relative_height_q90"] >= 0.3
                and coverage >= 0.8
                and (len(shots) >= 2)
            ):
                cand.append(
                    dict(
                        person=p["person_id"],
                        coverage=coverage,
                        shots=sorted(shots),
                        relative_height=a["relative_height_q90"],
                    )
                )
        res.append(dict(id=e["id"], restore=cand))
    (D / "BACKGROUND_RECHECK.json").write_text(json.dumps(res, indent=2))
    base = json.load(open(D / "shot_track_candidates.json"))
    by = {r["id"]: r for r in res}
    for r in base["rows"]:
        r["candidate"] += len(by.get(r["id"], {}).get("restore", []))
    (D / "BACKGROUND_RECHECK_CANDIDATES.json").write_text(json.dumps(base, indent=2))


def clipped_fragment(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    E = json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))
    out = []
    for e in E:
        o = json.load(open(cohort[e["id"]]["source"]))
        cap = cv2.VideoCapture(o["video"])
        W = cap.get(3)
        H = cap.get(4)
        cap.release()
        pids = {p["person_id"]: p for p in o["persons"]}
        candidates = []
        for pid in {n["pid"] for n in e["nodes"]}:
            ns = [n for n in e["nodes"] if n["pid"] == pid]
            if any((n["shot"] == 0 or n["nface"] > 0 for n in ns)):
                continue
            p = pids[pid]
            boxes = np.array(list(p["frames"].values()))
            edge = np.mean((boxes[:, 0] < W * 0.02) | (boxes[:, 2] > W * 0.98))
            vertical = np.median((boxes[:, 3] - boxes[:, 1]) / H)
            if edge >= 0.9 and vertical >= 0.6:
                candidates.append(
                    dict(
                        pid=pid,
                        edge_fraction=float(edge),
                        relative_height=float(vertical),
                        reason="border-truncated body fragment appearing only after cut; no face support at sampled observations",
                    )
                )
        out.append(dict(id=e["id"], candidates=candidates))
    (D / "CLIPPED_FRAGMENT.json").write_text(json.dumps(out, indent=2))
    base = next(
        (
            r
            for r in json.load(open(D / "SHOT_CONTEXT_CANDIDATES.json"))
            if r["merge"] == 0.2
        )
    )
    ev = {r["id"]: r for r in out}
    for r in base["rows"]:
        r["candidate"] -= len(ev.get(r["id"], {}).get("candidates", []))
    (D / "CLIPPED_CANDIDATES.json").write_text(json.dumps(base, indent=2))


def border_sliver(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    face = {r["id"]: r for r in json.load(open(D / "FACE_EXPLANATION_EVIDENCE.json"))}
    out = []
    for c in cohort:
        o = json.load(open(c["source"]))
        cap = cv2.VideoCapture(o["video"])
        W = cap.get(3)
        H = cap.get(4)
        cap.release()
        counts = {p["pid"]: len(p["votes"]) for p in face[c["id"]]["evidence"]}
        candidates = []
        for p in o["persons"]:
            if p.get("role", "main") != "main" or counts.get(p["person_id"], 0) >= 2:
                continue
            a = np.array(list(p["frames"].values()))
            ratio = (a[:, 2] - a[:, 0]) / np.maximum(1, a[:, 3] - a[:, 1])
            edge = np.mean((a[:, 0] < W * 0.02) | (a[:, 2] > W * 0.98))
            if np.quantile(ratio, 0.9) < 0.18 and edge >= 0.9:
                candidates.append(
                    dict(
                        person=p["person_id"],
                        aspect_q90=float(np.quantile(ratio, 0.9)),
                        edge_fraction=float(edge),
                        face_frames=counts.get(p["person_id"], 0),
                    )
                )
        out.append(dict(id=c["id"], exclude=candidates))
    (D / "BORDER_SLIVER.json").write_text(json.dumps(out, indent=2))
    base = json.load(open(D / "BACKGROUND_RECHECK_CANDIDATES.json"))
    by = {r["id"]: r for r in out}
    for r in base["rows"]:
        r["candidate"] -= len(by[r["id"]]["exclude"])
    (D / "BORDER_CANDIDATES.json").write_text(json.dumps(base, indent=2))


def occluded_support(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    evidence = json.load(open(D / "NATIVE_POSE_EVIDENCE.json"))
    accepted = []
    for e in evidence:
        for c in e["candidates"]:
            anchors = [v["frame"] for v in c["evidence"] if len(v["owners"]) == 1]
            if len(c["owners"]) != 1 or len(anchors) < 20 or c["support"] < 0.3:
                continue
            o = json.load(open(cohort[e["id"]]["source"]))
            p = next((p for p in o["persons"] if p["person_id"] == c["person"]))
            prev = None
            continuity = []
            for f in sorted(map(int, p["frames"])):
                s = next(
                    (
                        s
                        for s in p.get("frame_sources", {}).get(str(f), [])
                        if s.get("fresh_mask")
                    ),
                    None,
                )
                if not s:
                    raise ValueError("native region missing")
                z = np.load(s["fresh_mask"])
                (_, H, W) = map(int, z["shape"])
                m = np.unpackbits(z["packed"][s["index"]], axis=-1)[:, :W].astype(bool)
                if prev is not None:
                    continuity.append(
                        dict(
                            frame=f,
                            gap=f - prev[0],
                            overlap=float(
                                (m & prev[1]).sum()
                                / max(1, min(m.sum(), prev[1].sum()))
                            ),
                        )
                    )
                prev = (f, m)
            passed = (
                all((x["gap"] == 1 for x in continuity))
                and np.mean([x["overlap"] >= 0.5 for x in continuity]) >= 0.9
            )
            proof = dict(
                id=e["id"],
                person=c["person"],
                owner=c["owners"][0],
                anchors=anchors,
                continuity=continuity,
                eligible=bool(passed),
            )
            accepted.append(proof)
    (D / "OCCLUDED_SUPPORT.json").write_text(json.dumps(accepted, indent=2))
    base = json.load(open(D / "COMBINED_CANDIDATES.json"))
    by = {r["id"]: r for r in base["rows"]}
    for p in accepted:
        if p["eligible"]:
            r = by[p["id"]]
            r["candidate"] -= 1
            r.setdefault("occluded_aliases", []).append(p)
    (D / "gap_mask_candidates.json").write_text(json.dumps(base, indent=2))


def face_explanation(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    allrows = []
    for c in cohort:
        o = json.load(open(c["source"]))
        l = ledger
        faces = collections.defaultdict(list)
        for f in l["faces"].values():
            if f.get("entity") is not None:
                faces[f["frame"]].append(f)
        ev = []
        for p in o["persons"]:
            if p.get("role", "main") != "main":
                continue
            votes = []
            for ff, b in p["frames"].items():
                choices = []
                w = max(1, b[2] - b[0])
                h = max(1, b[3] - b[1])
                for f in faces[int(ff)]:
                    (x, y, X, Y) = f["face_box"]
                    cx = (x + X) / 2
                    cy = (y + Y) / 2
                    if b[0] <= cx <= b[2] and b[1] <= cy <= b[1] + 0.5 * h:
                        cost = ((cx - (b[0] + b[2]) / 2) / w) ** 2 + (
                            (cy - b[1]) / h - 0.15
                        ) ** 2
                        choices.append((cost, f["entity"]))
                choices.sort()
                if choices and (
                    len(choices) == 1 or choices[1][0] - choices[0][0] > 0.02
                ):
                    votes.append(
                        dict(frame=int(ff), owner=choices[0][1], cost=choices[0][0])
                    )
            counter = collections.Counter((v["owner"] for v in votes))
            mode = counter.most_common(1)
            ev.append(
                dict(
                    pid=p["person_id"],
                    nframes=len(p["frames"]),
                    votes=votes,
                    mode=mode[0][0] if mode else None,
                    purity=mode[0][1] / len(votes) if mode else 0,
                    coverage=len(votes) / len(p["frames"]),
                )
            )
        allrows.append(dict(**c, baseline=o["person_count"], evidence=ev))
    (D / "FACE_EXPLANATION_EVIDENCE.json").write_text(json.dumps(allrows, indent=2))
    results = []
    for coverage in [0.3, 0.5, 0.7]:
        for purity in [0.85, 0.95]:
            rr = []
            for c in allrows:
                groups = collections.defaultdict(list)
                for p in c["evidence"]:
                    if (
                        p["mode"] is not None
                        and p["purity"] >= purity
                        and (p["coverage"] >= coverage)
                        and (len(p["votes"]) >= 3)
                    ):
                        groups[p["mode"]].append(p["pid"])
                merges = [v for v in groups.values() if len(v) > 1]
                n = c["baseline"] - sum((len(g) - 1 for g in merges))
                rr.append(
                    dict(id=c["id"], baseline=c["baseline"], candidate=n, merges=merges)
                )
            results.append(dict(coverage=coverage, purity=purity, rows=rr))
    (D / "FACE_EXPLANATION_CANDIDATES.json").write_text(json.dumps(results, indent=2))


def native_face_probe(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    evidence = []
    for c in cohort:
        o = json.load(open(c["source"]))
        l = ledger
        faces = collections.defaultdict(list)
        for f in l["faces"].values():
            if f.get("entity") is not None:
                faces[f["frame"]].append(f)
        main = {
            p["person_id"]: p for p in o["persons"] if p.get("role", "main") == "main"
        }
        parts = [
            p for p in main.values() if not p.get("pose_ids") and p.get("frame_sources")
        ]
        ev = []
        for p in parts:
            fs = sorted(map(int, p["frames"]))
            fs = [
                fs[i]
                for i in sorted(
                    set(np.linspace(0, len(fs) - 1, min(9, len(fs))).astype(int))
                )
            ]
            votes = []
            for f in fs:
                src = next(
                    (
                        s
                        for s in p.get("frame_sources", {}).get(str(f), [])
                        if s.get("fresh_mask")
                    ),
                    None,
                )
                if not src:
                    continue
                z = np.load(src["fresh_mask"])
                (_, H, W) = map(int, z["shape"])
                mask = np.unpackbits(z["packed"][src["index"]], axis=-1)[:, :W].astype(
                    bool
                )
                owners = []
                for face in faces[f]:
                    (x, y, X, Y) = np.rint(face["face_box"]).astype(int)
                    x = max(0, x)
                    y = max(0, y)
                    X = min(W, X)
                    Y = min(H, Y)
                    if X > x and Y > y and (mask[y:Y, x:X].mean() >= 0.7):
                        owners.append(face["entity"])
                votes.append(dict(frame=f, owners=owners))
            names = {a for v in votes for a in v["owners"]}
            single = sum((len(v["owners"]) == 1 for v in votes))
            accepted = (
                len(votes) >= 3
                and len(names) == 1
                and (single / len(votes) >= 0.75)
                and (next(iter(names)) in main)
                and (next(iter(names)) != p["person_id"])
            )
            ev.append(
                dict(
                    person=p["person_id"],
                    owner=next(iter(names)) if len(names) == 1 else None,
                    accepted=accepted,
                    evidence=votes,
                )
            )
        evidence.append(dict(**c, baseline=o["person_count"], candidates=ev))
    (D / "NATIVE_FACE_EVIDENCE.json").write_text(json.dumps(evidence, indent=2))
    rows = []
    base = json.load(open(D / "CLIPPED_CANDIDATES.json"))
    by = {r["id"]: r for r in base["rows"]}
    for e in evidence:
        r = dict(by[e["id"]])
        aliases = {a["person"]: a["owner"] for a in e["candidates"] if a["accepted"]}
        r["candidate"] -= len(aliases)
        r["aliases"] = aliases
        rows.append(r)
    res = dict(rows=rows)
    (D / "NATIVE_FACE_CANDIDATES.json").write_text(json.dumps(res, indent=2))


def native_face_dense(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    evidence = []
    decode = {e["id"] for e in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    initial = {e["id"]: e for e in json.load(open(D / "NATIVE_FACE_EVIDENCE.json"))}
    for c in cohort:
        if c["id"] in decode:
            continue
        if not any(
            (
                len([v for v in r["evidence"] if v["owners"]])
                >= len(r["evidence"]) * 0.6
                and {a for v in r["evidence"] for a in v["owners"]}
                and (r["person"] not in {a for v in r["evidence"] for a in v["owners"]})
                for r in initial[c["id"]]["candidates"]
            )
        ):
            continue
        o = json.load(open(c["source"]))
        l = ledger
        faces = collections.defaultdict(list)
        for f in l["faces"].values():
            if f.get("entity") is not None:
                faces[f["frame"]].append(f)
        main = {
            p["person_id"]: p for p in o["persons"] if p.get("role", "main") == "main"
        }
        parts = [
            p for p in main.values() if not p.get("pose_ids") and p.get("frame_sources")
        ]
        ev = []
        for p in parts:
            fs = sorted(map(int, p["frames"]))
            fs = fs
            votes = []
            for f in fs:
                src = next(
                    (
                        s
                        for s in p.get("frame_sources", {}).get(str(f), [])
                        if s.get("fresh_mask")
                    ),
                    None,
                )
                if not src:
                    continue
                z = np.load(src["fresh_mask"])
                (_, H, W) = map(int, z["shape"])
                mask = np.unpackbits(z["packed"][src["index"]], axis=-1)[:, :W].astype(
                    bool
                )
                owners = []
                for face in faces[f]:
                    (x, y, X, Y) = np.rint(face["face_box"]).astype(int)
                    x = max(0, x)
                    y = max(0, y)
                    X = min(W, X)
                    Y = min(H, Y)
                    if X > x and Y > y and (mask[y:Y, x:X].mean() >= 0.7):
                        owners.append(face["entity"])
                votes.append(dict(frame=f, owners=owners))
            names = {a for v in votes for a in v["owners"]}
            single = sum((len(v["owners"]) == 1 for v in votes))
            accepted = (
                len(votes) >= 3
                and len(names) == 1
                and (single / len(votes) >= 0.75)
                and (next(iter(names)) in main)
                and (next(iter(names)) != p["person_id"])
            )
            ev.append(
                dict(
                    person=p["person_id"],
                    owner=next(iter(names)) if len(names) == 1 else None,
                    accepted=accepted,
                    evidence=votes,
                )
            )
        evidence.append(dict(**c, baseline=o["person_count"], candidates=ev))
    (D / "NATIVE_FACE_DENSE.json").write_text(json.dumps(evidence, indent=2))


def head_ownership(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    evidence = []
    for c in cohort:
        o = json.load(open(c["source"]))
        ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
        parts = [p for p in ps if not p.get("pose_ids")]
        ledger = ledger
        obs = {str(x["id"]): x for x in ledger["observations"]}
        candidates = []
        for p in parts:
            hits = []
            ev = []
            for f, b in p["frames"].items():
                owners = []
                for q in ps:
                    if q is p or len(q["frames"]) < len(p["frames"]):
                        continue
                    a = np.asarray(
                        obs.get(str(q.get("observation_ids", {}).get(f)), {}).get(
                            "pose", []
                        )
                    )
                    if a.shape != (17, 3):
                        continue
                    good = a[:5][a[:5, 2] >= 0.5]
                    n = sum(
                        (b[0] <= x < b[2] and b[1] <= y < b[3] for (x, y, v) in good)
                    )
                    if n >= 3:
                        owners.append(q["person_id"])
                ev.append(dict(frame=int(f), owners=owners))
                hits.extend(owners)
            cnt = collections.Counter(hits)
            total = len(ev)
            best = cnt.most_common(1)
            if best:
                candidates.append(
                    dict(
                        person=p["person_id"],
                        owner=best[0][0],
                        support=best[0][1] / total,
                        unique=sum(
                            (
                                len(e["owners"]) == 1 and e["owners"][0] == best[0][0]
                                for e in ev
                            )
                        )
                        / total,
                        other=sum(
                            (any((q != best[0][0] for q in e["owners"])) for e in ev)
                        ),
                        frames=total,
                        evidence=ev,
                    )
                )
        evidence.append(dict(**c, baseline=o["person_count"], candidates=candidates))
    (D / "HEAD_OWNERSHIP_EVIDENCE.json").write_text(json.dumps(evidence, indent=2))
    results = []
    for support in [0.7, 0.85, 0.95]:
        rr = []
        for c in evidence:
            edges = [
                e
                for e in c["candidates"]
                if e["unique"] >= support and e["other"] == 0 and (e["frames"] >= 3)
            ]
            n = c["baseline"] - len(edges)
            rr.append(
                dict(id=c["id"], baseline=c["baseline"], candidate=n, edges=edges)
            )
        results.append(dict(support=support, rows=rr))
    (D / "HEAD_OWNERSHIP_CANDIDATES.json").write_text(json.dumps(results, indent=2))


def native_pose_probe(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    prior = json.load(open(D / "HEAD_OWNERSHIP_EVIDENCE.json"))
    decode = {r["id"] for r in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    out = []
    for c in prior:
        if c["id"] in decode:
            continue
        candidates = [r for r in c["candidates"] if r["support"] >= 0.35]
        if not candidates:
            continue
        o = json.load(open(cohort[c["id"]]["source"]))
        ps = {
            p["person_id"]: p for p in o["persons"] if p.get("role", "main") == "main"
        }
        l = ledger
        obs = {str(x["id"]): x for x in l["observations"]}
        ev = []
        for candidate in candidates:
            p = ps[candidate["person"]]
            votes = []
            for f, b in p["frames"].items():
                src = next(
                    (
                        s
                        for s in p.get("frame_sources", {}).get(f, [])
                        if s.get("fresh_mask")
                    ),
                    None,
                )
                if not src:
                    continue
                z = np.load(src["fresh_mask"])
                (_, H, W) = map(int, z["shape"])
                mask = np.unpackbits(z["packed"][src["index"]], axis=-1)[:, :W].astype(
                    bool
                )
                owners = []
                for q in ps.values():
                    if q is p:
                        continue
                    pose = np.asarray(
                        obs.get(str(q.get("observation_ids", {}).get(f)), {}).get(
                            "pose", []
                        )
                    )
                    if pose.shape != (17, 3):
                        continue
                    hits = [
                        i
                        for i in range(5)
                        if pose[i, 2] >= 0.5
                        and 0 <= pose[i, 0] < W
                        and (0 <= pose[i, 1] < H)
                        and mask[int(pose[i, 1]), int(pose[i, 0])]
                    ]
                    if len(hits) >= 3:
                        owners.append(q["person_id"])
                votes.append(dict(frame=int(f), owners=owners))
            names = {q for v in votes for q in v["owners"]}
            counts = collections.Counter((q for v in votes for q in v["owners"]))
            support = sum((bool(v["owners"]) for v in votes)) / max(1, len(p["frames"]))
            eligible = bool(
                1 <= len(names) <= 2
                and support >= 0.5
                and (min(counts.values()) >= 3)
                and all((len(v["owners"]) <= 1 for v in votes))
            )
            ev.append(
                dict(
                    person=p["person_id"],
                    owners=sorted(names),
                    support=support,
                    eligible=eligible,
                    evidence=votes,
                )
            )
        out.append(dict(id=c["id"], candidates=ev))
    (D / "NATIVE_POSE_EVIDENCE.json").write_text(json.dumps(out, indent=2))


def final_candidates(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    native = {r["id"]: r for r in json.load(open(D / "NATIVE_FACE_EVIDENCE.json"))}
    dense = {r["id"]: r for r in json.load(open(D / "NATIVE_FACE_DENSE.json"))}
    base = json.load(open(D / "BORDER_CANDIDATES.json"))
    color = json.load(open(D / "SHOT_CLOTHING_CANDIDATES.json"))[1]
    context = json.load(open(D / "SHOT_CONTEXT_CANDIDATES.json"))[1]
    color_delta = {
        a["id"]: a["candidate"] - b["candidate"]
        for (a, b) in zip(color["rows"], context["rows"])
    }
    decode = {r["id"] for r in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    rows = []
    for r in base["rows"]:
        key = r["id"]
        o = json.load(open(cohort[key]["source"]))
        ps = {
            p["person_id"]: p for p in o["persons"] if p.get("role", "main") == "main"
        }
        actions = []
        if key not in decode:
            for a in native[key]["candidates"]:
                p = ps[a["person"]]
                boxes = np.array(list(p["frames"].values()))
                (_, counts) = np.unique(np.rint(boxes), axis=0, return_counts=True)
                names = {q for v in a["evidence"] for q in v["owners"]}
                hits = sum((bool(v["owners"]) for v in a["evidence"]))
                if (
                    counts.max() / len(boxes) >= 0.9
                    and len(names) == 1
                    and (next(iter(names)) in ps)
                    and (next(iter(names)) != p["person_id"])
                    and (hits >= 2)
                ):
                    actions.append(
                        dict(
                            type="stale_duplicate",
                            person=p["person_id"],
                            owner=next(iter(names)),
                            proof=a,
                        )
                    )
            for a in dense.get(key, {}).get("candidates", []):
                names = {q for v in a["evidence"] for q in v["owners"]}
                counts = collections.Counter(
                    (q for v in a["evidence"] for q in v["owners"])
                )
                support = sum((bool(v["owners"]) for v in a["evidence"])) / max(
                    1, len(a["evidence"])
                )
                if not names or a["person"] in names or (not names.issubset(ps)):
                    continue
                if len(names) == 1 and support >= 0.7 and (min(counts.values()) >= 3):
                    actions.append(
                        dict(
                            type="native_duplicate",
                            person=a["person"],
                            owner=next(iter(names)),
                            proof=a,
                        )
                    )
                elif (
                    len(names) == 2
                    and support >= 0.6
                    and (min(counts.values()) >= 3)
                    and all((len(v["owners"]) <= 1 for v in a["evidence"]))
                ):
                    ledger = ledger
                    sets = collections.defaultdict(set)
                    for f in ledger["faces"].values():
                        sets[f["frame"]].add(f.get("entity"))
                    if sum((names.issubset(v) for v in sets.values())) >= 3:
                        actions.append(
                            dict(
                                type="mixed_track",
                                person=a["person"],
                                owners=sorted(names),
                                proof=a,
                            )
                        )
        removed = {a["person"] for a in actions}
        r["candidate"] += color_delta[key] - len(removed)
        r["new_actions"] = actions
        rows.append(r)
    res = dict(total=len(rows), rows=rows)
    (D / "COMBINED_CANDIDATES.json").write_text(json.dumps(res, indent=2))
