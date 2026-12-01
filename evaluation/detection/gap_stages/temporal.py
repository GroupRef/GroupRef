def iou(a, b):
    z = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return z / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - z)


from pathlib import Path
from scipy.optimize import linear_sum_assignment
import copy
import cv2
import json
import numpy as np
import time


def temporal_repair(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    rows = []

    def iou(a, b):
        s = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        return s / max(
            1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s
        )

    def feat(im, b):
        (h, w) = im.shape[:2]
        (x, y, X, Y) = np.rint(b).astype(int)
        a = im[max(0, y) : min(h, Y), max(0, x) : min(w, X)]
        if not a.size:
            return None
        hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
        v = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).flatten()
        return v / (np.linalg.norm(v) + 1e-08)

    for c in cohort:
        o = json.load(open(c["source"]))
        ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
        candidates = []
        for a in ps:
            end = max(map(int, a["frames"]))
            for b in ps:
                start = min(map(int, b["frames"]))
                if (
                    0 < start - end <= 12
                    and iou(a["frames"][str(end)], b["frames"][str(start)]) >= 0.5
                ):
                    candidates.append((a, b, end, start))
        frames = {}
        needed = {f for (a, b, e, s) in candidates for f in [e, s]}
        if needed:
            cap = cv2.VideoCapture(o["video"])
            i = 0
            while i <= max(needed):
                (ok, im) = cap.read()
                if not ok:
                    break
                if i in needed:
                    frames[i] = im
                i += 1
            cap.release()
        ledger = ledger
        cuts = [
            x["boundary"]
            for x in ledger.get("shot_boundary_evidence", [])
            if x.get("accepted")
        ]
        edges = []
        for a, b, e, s in candidates:
            if (
                e not in frames
                or s not in frames
                or any((e < cut <= s for cut in cuts))
            ):
                continue
            fa = feat(frames[e], a["frames"][str(e)])
            fb = feat(frames[s], b["frames"][str(s)])
            if fa is None or fb is None:
                continue
            edges.append(
                dict(
                    a=a["person_id"],
                    b=b["person_id"],
                    gap=s - e,
                    iou=iou(a["frames"][str(e)], b["frames"][str(s)]),
                    appearance=float(fa @ fb),
                )
            )
        rows.append(dict(**c, baseline=o["person_count"], edges=edges))
    (D / "TEMPORAL_EVIDENCE.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )


def conservative_temporal(D, ledger, shot_directory=None, dense_directory=None):
    rows = json.load(open(D / "TEMPORAL_EVIDENCE.json"))
    results = []
    for threshold in [0.99, 0.995, 0.999]:
        out = []
        for c in rows:
            edges = sorted(
                [
                    x
                    for x in c["edges"]
                    if x["appearance"] >= threshold
                    and x["gap"] <= 2
                    and (x["iou"] >= 0.95)
                ],
                key=lambda x: -x["appearance"],
            )
            parents = {}
            selected = []

            def root(x):
                while x in parents:
                    x = parents[x]
                return x

            obs = json.load(open(c["source"]))
            members = {p["person_id"]: set(p["frames"]) for p in obs["persons"]}
            for x in edges:
                (a, b) = (root(x["a"]), root(x["b"]))
                if a != b and (not members[a] & members[b]):
                    parents[b] = a
                    members[a] |= members[b]
                    selected.append(x)
            n = c["baseline"] - len(parents)
            out.append(
                dict(id=c["id"], baseline=c["baseline"], candidate=n, edges=selected)
            )
        results.append(dict(threshold=threshold, rows=out))
    (D / "CONSERVATIVE_TEMPORAL_CANDIDATES.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2)
    )


def refine_tracks(D, ledger, shot_directory=None, dense_directory=None):
    rs = json.load(open(D / "gap_mask_export_candidates.json"))["rows"]
    out = []
    for r in rs:
        o = json.load(open(Path(r["output"]) / "observations.json"))
        cap = cv2.VideoCapture(o["video"])
        H = cap.get(4)
        cap.release()
        ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
        acts = []
        median = np.median(
            [np.median([b[3] - b[1] for b in p["frames"].values()]) for p in ps]
        )
        for p in ps:
            bs = np.array(list(p["frames"].values()))
            h = bs[:, 3] - bs[:, 1]
            if (
                np.quantile(h, 0.9) / H < 0.08
                and np.quantile(h, 0.9) / max(1, median) < 0.25
            ):
                acts.append(
                    dict(
                        person=p["person_id"],
                        reason="persistent very small relative scale",
                        height_q90=float(np.quantile(h, 0.9) / H),
                    )
                )
                continue
            if len(p["frames"]) > 2:
                continue
            proof = []
            for f, b in p["frames"].items():
                candidates = []
                for q in ps:
                    if (
                        q["person_id"] == p["person_id"]
                        or len(q["frames"]) < 10
                        or f not in q["frames"]
                    ):
                        continue
                    a = q["frames"][f]
                    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                        0, min(a[3], b[3]) - max(a[1], b[1])
                    )
                    v = inter / max(1, (b[2] - b[0]) * (b[3] - b[1]))
                    if v >= 0.9:
                        candidates.append(q["person_id"])
                proof.append(dict(frame=f, containers=candidates))
            if proof and all((x["containers"] for x in proof)):
                acts.append(
                    dict(
                        person=p["person_id"],
                        reason="one/two-frame contained duplicate candidate",
                        proof=proof,
                    )
                )
        n = r["candidate"] - len(acts)
        out.append(dict(id=r["id"], before=r["candidate"], after=n, actions=acts))
    res = dict(total=len(out), changes=[x for x in out if x["actions"]], rows=out)
    (D / "short_track_scale.json").write_text(json.dumps(res, indent=2))


def split_tracks(D, ledger, shot_directory=None, dense_directory=None):
    E = {e["id"]: e for e in json.load(open(D / "SHOT_CLOTHING_EVIDENCE.json"))}
    E.update(
        {e["id"]: e for e in json.load(open(D / "reassociation/SHOT_CLOTHING_EVIDENCE.json"))}
    )
    base = json.load(open(D / "reassociated_export_candidates.json"))
    actions = {}
    for k, e in E.items():
        for p in e["pairs"]:
            (a, b) = (e["nodes"][p["a"]], e["nodes"][p["b"]])
            if (
                a["pid"] == b["pid"]
                and p["face"] is not None
                and (0.2 <= p["face"] < 0.35)
                and (p["color"] < 0.2)
                and (min(a["nface"], b["nface"]) >= 3)
            ):
                actions.setdefault(k, []).append(
                    dict(
                        pid=a["pid"],
                        shot=max(a["shot"], b["shot"]),
                        face=p["face"],
                        color=p["color"],
                    )
                )
    for r in base["rows"]:
        if r["id"] not in actions:
            continue
        e = E[r["id"]]
        cuts = json.load(open(Path(e["source"]) / "RESULT.json"))["shot_boundaries"]
        o = json.load(open(Path(r["output"]) / "observations.json"))
        for act in actions[r["id"]]:
            p = next((p for p in o["persons"] if p["person_id"] == act["pid"]))
            newid = max((x["person_id"] for x in o["persons"])) + 1
            q = copy.deepcopy(p)
            q["person_id"] = newid
            frames = [
                f
                for f in p["frames"]
                if cuts[act["shot"]] <= int(f) < cuts[act["shot"] + 1]
            ]
            assert frames and len(frames) < len(p["frames"])
            for field in ["frames", "frame_sources", "observation_ids"]:
                q[field] = {
                    f: p.get(field, {}).pop(f) for f in frames if f in p.get(field, {})
                }
            for f in frames:
                k = str(p["person_id"]) + "/" + f
                if k in o["candidate_region_index"]:
                    o["candidate_region_index"][str(newid) + "/" + f] = o[
                        "candidate_region_index"
                    ].pop(k)
            o["persons"].append(q)
        o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
        o["gap_r9_actions"] = actions[r["id"]]
        out = D / "candidate_split_tracks" / r["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "observations.json").write_text(json.dumps(o))
        r["output"] = str(out)
        r["candidate"] = o["person_count"]
    (D / "split_track_export_candidates.json").write_text(json.dumps(base, indent=2))


def shot_identity(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    evidence = []

    def unit(v):
        return v / max(1e-08, np.linalg.norm(v))

    for c in cohort:
        key = c["id"]
        o = json.load(open(c["source"]))
        sd = shot_directory
        if sd is None:
            continue
        rows = json.load(open(sd / "rows.json"))
        F = np.load(sd / "face_probe.npz")["vectors"]
        E = np.load(sd / "features.npz")["vectors"]
        fr = json.load(open(sd / "face_rows.json"))
        fm = {r["row"]: i for (i, r) in enumerate(fr)}
        segments = {}
        ps = [p for p in o["persons"] if p.get("role", "main") == "main"]
        for f in sorted({r["frame"] for r in rows}):
            A = [i for (i, r) in enumerate(rows) if r["frame"] == f]
            Q = [p for p in ps if str(f) in p["frames"]]
            score = np.array(
                [[iou(rows[i]["box"], p["frames"][str(f)]) for p in Q] for i in A]
            )
            if not score.size:
                continue
            (xx, yy) = linear_sum_assignment(-score)
            for x, y in zip(xx, yy):
                if score[x, y] >= 0.5:
                    segments.setdefault(
                        (Q[y]["person_id"], rows[A[x]]["shot"]), []
                    ).append(A[x])
        nodes = []
        for (pid, shot), ids in segments.items():
            face = [fm[i] for i in ids if i in fm]
            nodes.append(
                dict(
                    pid=pid,
                    shot=shot,
                    body=unit(E[ids].mean(0)).tolist(),
                    face=unit(F[face].mean(0)).tolist() if len(face) >= 2 else None,
                    nface=len(face),
                    rows=ids,
                )
            )
        pairs = []
        for i, a in enumerate(nodes):
            for j, b in enumerate(nodes[:i]):
                if a["shot"] == b["shot"]:
                    continue
                pairs.append(
                    dict(
                        a=i,
                        b=j,
                        face=(
                            float(np.dot(a["face"], b["face"]))
                            if a["face"] is not None and b["face"] is not None
                            else None
                        ),
                        body=float(np.dot(a["body"], b["body"])),
                    )
                )
        evidence.append(
            dict(
                id=key,
                baseline=o["person_count"],
                nodes=nodes,
                pairs=pairs,
                source=str(sd),
            )
        )
    (D / "SHOT_IDENTITY_EVIDENCE.json").write_text(json.dumps(evidence, indent=2))
    results = []
    ev = {r["id"]: r for r in evidence}
    temporal = {
        r["id"]: r
        for r in json.load(open(D / "CONSERVATIVE_TEMPORAL_CANDIDATES.json"))[-1][
            "rows"
        ]
    }
    for split in [0.1, 0.2, 0.3, 0.4]:
        for merge in [0.6, 0.7, 0.8]:
            out = []
            for c in cohort:
                key = c["id"]
                baseline = temporal[key]["baseline"]
                n = temporal[key]["candidate"]
                actions = []
                if key in ev:
                    e = ev[key]
                    nodes = e["nodes"]
                    groups = []
                    for i, a in enumerate(nodes):
                        options = []
                        for g in groups:
                            if any((nodes[j]["shot"] == a["shot"] for j in g)):
                                continue
                            tests = [
                                next(
                                    (
                                        p
                                        for p in e["pairs"]
                                        if {p["a"], p["b"]} == {i, j}
                                    )
                                )
                                for j in g
                            ]
                            same = all((nodes[j]["pid"] == a["pid"] for j in g))
                            if same and (
                                not any(
                                    (
                                        p["face"] is not None and p["face"] < split
                                        for p in tests
                                    )
                                )
                            ):
                                options.append(g)
                            elif all(
                                (
                                    p["face"] is not None
                                    and p["face"] >= merge
                                    and (p["body"] >= 0.65)
                                    for p in tests
                                )
                            ):
                                options.append(g)
                        if options:
                            options[0].append(i)
                        else:
                            groups.append([i])
                    n += len(groups) - len({a["pid"] for a in nodes})
                    actions = groups
                out.append(dict(id=key, baseline=baseline, candidate=n, groups=actions))
            results.append(dict(split=split, merge=merge, rows=out))
    (D / "SHOT_IDENTITY_CANDIDATES.json").write_text(json.dumps(results, indent=2))


def shot_context(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    evidence = json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))
    results = []
    ev = {r["id"]: r for r in evidence}
    temporal = {
        r["id"]: r
        for r in json.load(open(D / "CONSERVATIVE_TEMPORAL_CANDIDATES.json"))[-1][
            "rows"
        ]
    }
    for split in [0.2]:
        for merge in [0.15, 0.2, 0.25, 0.3]:
            out = []
            for c in cohort:
                key = c["id"]
                baseline = temporal[key]["baseline"]
                n = temporal[key]["candidate"]
                actions = []
                if key in ev:
                    e = ev[key]
                    nodes = e["nodes"]
                    groups = []

                    def distinct(p):
                        if (
                            p["face"] is not None
                            and p["face"] >= 0.7
                            and (p["body"] >= 0.65)
                        ):
                            return True
                        if p["face"] is None or p["face"] < 0.3 or p["body"] < 0.5:
                            return False
                        shots = {nodes[p["a"]]["shot"], nodes[p["b"]]["shot"]}
                        anchors = [
                            q
                            for q in e["pairs"]
                            if {nodes[q["a"]]["shot"], nodes[q["b"]]["shot"]} == shots
                            and nodes[q["a"]]["pid"] == nodes[q["b"]]["pid"]
                            and (q["face"] is not None)
                            and (q["face"] >= 0.6)
                            and (q["body"] >= 0.5)
                        ]
                        if not anchors:
                            return False
                        for a, b in [(p["a"], p["b"]), (p["b"], p["a"])]:
                            others = [
                                q["face"]
                                for q in e["pairs"]
                                if q["face"] is not None
                                and a in [q["a"], q["b"]]
                                and (b not in [q["a"], q["b"]])
                                and (
                                    nodes[q["b"] if q["a"] == a else q["a"]]["shot"]
                                    == nodes[b]["shot"]
                                )
                            ]
                            if p["face"] - max(others, default=0) < merge:
                                return False
                        return True

                    for i, a in enumerate(nodes):
                        options = []
                        for g in groups:
                            if any((nodes[j]["shot"] == a["shot"] for j in g)):
                                continue
                            tests = [
                                next(
                                    (
                                        p
                                        for p in e["pairs"]
                                        if {p["a"], p["b"]} == {i, j}
                                    )
                                )
                                for j in g
                            ]
                            same = all((nodes[j]["pid"] == a["pid"] for j in g))
                            if same and (
                                not any(
                                    (
                                        p["face"] is not None and p["face"] < split
                                        for p in tests
                                    )
                                )
                            ):
                                options.append(g)
                            elif all((distinct(p) for p in tests)):
                                options.append(g)
                        if options:
                            options[0].append(i)
                        else:
                            groups.append([i])
                    n += len(groups) - len({a["pid"] for a in nodes})
                    actions = groups
                out.append(dict(id=key, baseline=baseline, candidate=n, groups=actions))
            results.append(dict(split=split, merge=merge, rows=out))
    (D / "SHOT_CONTEXT_CANDIDATES.json").write_text(json.dumps(results, indent=2))


def shot_clothing(D, ledger, shot_directory=None, dense_directory=None):
    E = json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    for e in E:
        d = Path(e["source"])
        rows = json.load(open(d / "rows.json"))
        o = json.load(open(cohort[e["id"]]["source"]))
        wanted = {r["frame"] for r in rows}
        cap = cv2.VideoCapture(o["video"])
        frames = {}
        f = 0
        while f <= max(wanted):
            (ok, im) = cap.read()
            if not ok:
                break
            if f in wanted:
                frames[f] = im
            f += 1
        cap.release()
        features = {}
        for i, r in enumerate(rows):
            im = frames[r["frame"]]
            z = np.load(d / (str(r["frame"]) + ".npz"))
            (_, H, W) = map(int, z["shape"])
            mask = np.unpackbits(z["packed"][r["mask_index"]], axis=-1)[:, :W].astype(
                "uint8"
            )
            (x, y, X, Y) = r["box"]
            yy = int(y + (Y - y) * 0.2)
            YY = int(y + (Y - y) * 0.65)
            mm = mask[yy:YY, x:X]
            a = im[yy:YY, x:X]
            if not a.size or not mm.any():
                continue
            hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
            v = cv2.calcHist(
                [hsv], [0, 1, 2], mm, [12, 4, 4], [0, 180, 0, 256, 0, 256]
            ).flatten()
            features[i] = v / max(1e-08, np.linalg.norm(v))
        for n in e["nodes"]:
            vs = [features[i] for i in n["rows"] if i in features]
            v = np.mean(vs, 0) if vs else np.zeros(192)
            n["color"] = (v / max(1e-08, np.linalg.norm(v))).tolist()
        for p in e["pairs"]:
            p["color"] = float(
                np.dot(e["nodes"][p["a"]]["color"], e["nodes"][p["b"]]["color"])
            )
    (D / "SHOT_CLOTHING_EVIDENCE.json").write_text(json.dumps(E, indent=2))


def shot_color_test(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    evidence = json.load(open(D / "SHOT_CLOTHING_EVIDENCE.json"))
    results = []
    ev = {r["id"]: r for r in evidence}
    temporal = {
        r["id"]: r
        for r in json.load(open(D / "CONSERVATIVE_TEMPORAL_CANDIDATES.json"))[-1][
            "rows"
        ]
    }
    for split in [0.2]:
        for merge in [0.15, 0.2, 0.25, 0.3]:
            out = []
            for c in cohort:
                key = c["id"]
                baseline = temporal[key]["baseline"]
                n = temporal[key]["candidate"]
                actions = []
                if key in ev:
                    e = ev[key]
                    nodes = e["nodes"]
                    groups = []

                    def distinct(p):
                        if (
                            p["face"] is not None
                            and p["face"] >= 0.7
                            and (p["body"] >= 0.65)
                        ):
                            return True
                        if (
                            (p["face"] is None or p["face"] >= 0.3)
                            and p["body"] >= 0.5
                            and (p["color"] >= 0.7)
                        ):
                            unique = True
                            for a, b in [(p["a"], p["b"]), (p["b"], p["a"])]:
                                other = [
                                    q["color"]
                                    for q in e["pairs"]
                                    if a in [q["a"], q["b"]]
                                    and b not in [q["a"], q["b"]]
                                    and (
                                        nodes[q["b"] if q["a"] == a else q["a"]]["shot"]
                                        == nodes[b]["shot"]
                                    )
                                ]
                                if p["color"] - max(other, default=0) < merge:
                                    unique = False
                            context = any(
                                (
                                    nodes[q["a"]]["pid"] == nodes[q["b"]]["pid"]
                                    and q["color"] >= 0.7
                                    and (q["body"] >= 0.6)
                                    and (
                                        {nodes[q["a"]]["shot"], nodes[q["b"]]["shot"]}
                                        == {
                                            nodes[p["a"]]["shot"],
                                            nodes[p["b"]]["shot"],
                                        }
                                    )
                                    for q in e["pairs"]
                                )
                            )
                            if unique and context:
                                return True
                        if p["face"] is None or p["face"] < 0.3 or p["body"] < 0.5:
                            return False
                        shots = {nodes[p["a"]]["shot"], nodes[p["b"]]["shot"]}
                        anchors = [
                            q
                            for q in e["pairs"]
                            if {nodes[q["a"]]["shot"], nodes[q["b"]]["shot"]} == shots
                            and nodes[q["a"]]["pid"] == nodes[q["b"]]["pid"]
                            and (q["face"] is not None)
                            and (q["face"] >= 0.6)
                            and (q["body"] >= 0.5)
                        ]
                        if not anchors:
                            return False
                        for a, b in [(p["a"], p["b"]), (p["b"], p["a"])]:
                            others = [
                                q["face"]
                                for q in e["pairs"]
                                if q["face"] is not None
                                and a in [q["a"], q["b"]]
                                and (b not in [q["a"], q["b"]])
                                and (
                                    nodes[q["b"] if q["a"] == a else q["a"]]["shot"]
                                    == nodes[b]["shot"]
                                )
                            ]
                            if p["face"] - max(others, default=0) < merge:
                                return False
                        return True

                    for i, a in enumerate(nodes):
                        options = []
                        for g in groups:
                            if any((nodes[j]["shot"] == a["shot"] for j in g)):
                                continue
                            tests = [
                                next(
                                    (
                                        p
                                        for p in e["pairs"]
                                        if {p["a"], p["b"]} == {i, j}
                                    )
                                )
                                for j in g
                            ]
                            same = all((nodes[j]["pid"] == a["pid"] for j in g))
                            if same and (
                                not any(
                                    (
                                        p["face"] is not None and p["face"] < split
                                        for p in tests
                                    )
                                )
                            ):
                                options.append(g)
                            elif all((distinct(p) for p in tests)):
                                options.append(g)
                        if options:
                            options[0].append(i)
                        else:
                            groups.append([i])
                    n += len(groups) - len({a["pid"] for a in nodes})
                    actions = groups
                out.append(dict(id=key, baseline=baseline, candidate=n, groups=actions))
            results.append(dict(split=split, merge=merge, rows=out))
    (D / "SHOT_CLOTHING_CANDIDATES.json").write_text(json.dumps(results, indent=2))


def gap_identity(D, ledger, shot_directory=None, dense_directory=None):
    E = {e["id"]: e for e in json.load(open(D / "SHOT_CLOTHING_EVIDENCE.json"))}
    E.update(
        {e["id"]: e for e in json.load(open(D / "reassociation/SHOT_CLOTHING_EVIDENCE.json"))}
    )
    report = []
    for key, e in E.items():
        rows = json.load(open(Path(e["source"]) / "rows.json"))
        nodes = e["nodes"]
        groups = {}
        for n in nodes:
            if n["face"] is not None and n["nface"] >= 2:
                groups.setdefault(n["pid"], []).append(
                    dict(
                        **n,
                        start=min((rows[i]["frame"] for i in n["rows"])),
                        end=max((rows[i]["frame"] for i in n["rows"]))
                    )
                )
        for pid, ns in groups.items():
            ns.sort(key=lambda n: n["start"])
            for i in range(2, len(ns) - 1):
                left = ns[i - 2 : i]
                right = ns[i : i + 2]
                gap = right[0]["start"] - left[-1]["end"]
                intra = [
                    float(np.dot(a["face"], b["face"]))
                    for (a, b) in [(left[0], left[1]), (right[0], right[1])]
                ]
                cross = [
                    float(np.dot(a["face"], b["face"])) for a in left for b in right
                ]
                if gap >= 10 and min(intra) >= 0.6 and (max(cross) < 0.35):
                    report.append(
                        dict(
                            id=key,
                            person=pid,
                            boundary=right[0]["start"],
                            gap=gap,
                            intra=intra,
                            cross=cross,
                        )
                    )
    (D / "gap_identity.json").write_text(json.dumps(report, indent=2))


def recover_novel(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    ev = json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))
    results = []

    for e in ev:
        d = Path(e["source"])
        o = json.load(open(cohort[e["id"]]["source"]))
        rows = json.load(open(d / "rows.json"))
        fr = {r["row"] for r in json.load(open(d / "face_rows.json"))}
        groups = json.load(open(d / "LINKED.json"))["groups"]
        mapped = {i for n in e["nodes"] for i in n["rows"]}
        candidates = []
        for gi, g in enumerate(groups):
            ids = [
                i
                for (i, r) in enumerate(rows)
                if any(
                    (
                        r["frame"] == q["frame"] and r["mask_index"] == q["mask_index"]
                        for q in g
                    )
                )
            ]
            missing = [i for i in ids if i not in mapped]
            faces = sum((i in fr for i in ids))
            if (
                len(missing) >= 2
                and len(missing) / max(1, len(ids)) >= 0.8
                and (faces >= 2)
            ):
                overlap = max(
                    [
                        iou(rows[i]["box"], p["frames"][str(rows[i]["frame"])])
                        for i in ids
                        for p in o["persons"]
                        if str(rows[i]["frame"]) in p["frames"]
                    ]
                    + [0]
                )
                if overlap < 0.3:
                    ff = json.load(open(d / "face_rows.json"))
                    fv = np.load(d / "face_probe.npz")["vectors"]
                    fm = {r["row"]: j for (j, r) in enumerate(ff)}
                    a = fv[[fm[i] for i in ids if i in fm]].mean(0)
                    a = a / max(1e-08, np.linalg.norm(a))
                    existing = [n for n in e["nodes"] if n["face"] is not None]
                    similarity = max(
                        [float(a @ np.array(n["face"])) for n in existing] + [-1]
                    )
                    if similarity < 0.4:
                        candidates.append(
                            dict(
                                group=gi,
                                rows=ids,
                                faces=faces,
                                max_overlap=overlap,
                                max_existing_face=similarity,
                            )
                        )
        results.append(dict(id=e["id"], recover=candidates))
    (D / "RECOVER_NOVEL.json").write_text(json.dumps(results, indent=2))


def recover_novel_single(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    ev = json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))
    results = []

    for e in ev:
        d = Path(e["source"])
        o = json.load(open(cohort[e["id"]]["source"]))
        rows = json.load(open(d / "rows.json"))
        fr = {r["row"] for r in json.load(open(d / "face_rows.json"))}
        groups = json.load(open(d / "LINKED.json"))["groups"]
        mapped = {i for n in e["nodes"] for i in n["rows"]}
        candidates = []
        for gi, g in enumerate(groups):
            ids = [
                i
                for (i, r) in enumerate(rows)
                if any(
                    (
                        r["frame"] == q["frame"] and r["mask_index"] == q["mask_index"]
                        for q in g
                    )
                )
            ]
            missing = [i for i in ids if i not in mapped]
            faces = sum((i in fr for i in ids))
            if (
                len(missing) >= 2
                and len(missing) / max(1, len(ids)) >= 0.8
                and (faces >= 1)
            ):
                overlap = max(
                    [
                        iou(rows[i]["box"], p["frames"][str(rows[i]["frame"])])
                        for i in ids
                        for p in o["persons"]
                        if str(rows[i]["frame"]) in p["frames"]
                    ]
                    + [0]
                )
                if overlap < 0.5:
                    ff = json.load(open(d / "face_rows.json"))
                    fv = np.load(d / "face_probe.npz")["vectors"]
                    fm = {r["row"]: j for (j, r) in enumerate(ff)}
                    a = fv[[fm[i] for i in ids if i in fm]].mean(0)
                    a = a / max(1e-08, np.linalg.norm(a))
                    existing = [n for n in e["nodes"] if n["face"] is not None]
                    similarity = max(
                        [float(a @ np.array(n["face"])) for n in existing] + [-1]
                    )
                    if similarity < 0.4:
                        candidates.append(
                            dict(
                                group=gi,
                                rows=ids,
                                faces=faces,
                                max_overlap=overlap,
                                max_existing_face=similarity,
                            )
                        )
        results.append(dict(id=e["id"], recover=candidates))
    (D / "RECOVER_NOVEL.json").write_text(json.dumps(results, indent=2))


def surface_decisions(D, ledger, shot_directory=None, dense_directory=None):
    OUT = D / "surface_reflection"
    cv2.setNumThreads(2)

    def surface(path):
        z = np.load(path)
        (h, w) = map(int, z["shape"][-2:])
        a = np.unpackbits(z["packed"], axis=-1)[..., :w]
        m = a.any(0).astype("uint8") if len(a) else np.zeros((h, w), "uint8")
        out = np.zeros_like(m)
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) > 0.03 * m.size:
                cv2.fillConvexPoly(out, cv2.convexHull(c), 1)
        return out

    def warp(im1, im2, m):
        scale = min(1.0, 720 / im1.shape[1])
        a = cv2.resize(im1, None, fx=scale, fy=scale)
        b = cv2.resize(im2, None, fx=scale, fy=scale)
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        detector = cv2.SIFT_create(nfeatures=3000)
        (ka, da) = detector.detectAndCompute(a, None)
        (kb, db) = detector.detectAndCompute(b, None)
        if da is None or db is None:
            return (None, None)
        pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
        matches = [
            m
            for pair in pairs
            if len(pair) == 2
            for (m, n) in [pair]
            if m.distance < 0.7 * n.distance
        ]
        if len(matches) < 60:
            return (None, None)
        p = np.float32([ka[m.queryIdx].pt for m in matches]) / scale
        q = np.float32([kb[m.trainIdx].pt for m in matches]) / scale
        (H, inl) = cv2.findHomography(p, q, cv2.RANSAC, 2.0)
        valid = inl.ravel().astype(bool) if inl is not None else np.zeros(len(p), bool)
        if H is None or valid.sum() < 60 or valid.mean() < 0.6:
            return (None, None)
        area = cv2.contourArea(cv2.convexHull(p[valid])) / m.size
        if area < 0.15:
            return (None, None)
        return (
            cv2.warpPerspective(
                m, H, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST
            ),
            dict(
                matches=len(matches),
                inliers=int(valid.sum()),
                inlier_ratio=float(valid.mean()),
                spatial_coverage=area,
            ),
        )

    def cov(m, b):
        (x, y, X, Y) = np.rint(b).astype(int)
        return float(m[max(y, 0) : Y, max(x, 0) : X].mean())

    allrows = []
    for r in json.load(open(D / "region_export_candidates.json"))["rows"]:
        evpath = OUT / (r["id"] + ".json")
        if not evpath.exists():
            continue
        o = json.load(open(Path(r["output"]) / "observations.json"))
        ps = {p["person_id"]: p for p in o["persons"]}
        ev = json.load(open(evpath))
        surfaces = {
            int(p.name.split("_")[0]): surface(p)
            for p in (OUT / r["id"]).glob("*_glass pane.npz")
        }
        good = [f for (f, m) in surfaces.items() if m.mean() > 0.03]
        ims = {}
        cap = None

        def im(f):
            nonlocal cap
            if f not in ims:
                if cap is None:
                    cap = cv2.VideoCapture(o["video"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                (ok, x) = cap.read()
                assert ok
                ims[f] = x
            return ims[f]

        for e in ev:
            p = ps[e["person"]]
            if len(p["frames"]) >= 0.4 * o["frame_count"]:
                continue
            evidence = []
            for z in e["frames"]:
                f = z["frame"]
                m = surfaces[f]
                direct = cov(m, p["frames"][str(f)])
                support = direct
                proof = []
                if support < 0.8 and good:
                    for g in sorted(good, key=lambda g: abs(g - f))[:4]:
                        if g == f:
                            continue
                        (wm, info) = warp(im(g), im(f), surfaces[g])
                        if wm is not None:
                            proof.append(
                                dict(
                                    source_frame=g,
                                    coverage=cov(wm, p["frames"][str(f)]),
                                    **info
                                )
                            )
                    if len(proof) >= 2:
                        support = max(
                            support, sorted((q["coverage"] for q in proof))[-2]
                        )
                c = z["coverage"]
                reflection = c["reflection of a person"]
                person = c["person"]
                passed = (
                    support >= 0.8
                    and reflection > 0.2
                    and (reflection >= 0.75 * max(person, 0.01))
                )
                evidence.append(
                    dict(
                        frame=f,
                        direct_surface=direct,
                        surface=support,
                        propagation=proof,
                        reflection=reflection,
                        person=person,
                        passed=bool(passed),
                    )
                )
            votes = sum((z["passed"] for z in evidence))
            accepted = len(evidence) >= 2 and votes >= 2
            allrows.append(
                dict(
                    id=r["id"],
                    person=p["person_id"],
                    accepted=accepted,
                    votes=votes,
                    evidence=evidence,
                )
            )
        if cap:
            cap.release()
    (D / "surface_decisions.json").write_text(json.dumps(allrows, indent=2))
