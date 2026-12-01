from pathlib import Path
import copy
import json
import numpy as np


def export_candidate(D, ledger, shot_directory=None, dense_directory=None):
    r = next(
        (
            x
            for x in json.load(open(D / "CONSERVATIVE_TEMPORAL_CANDIDATES.json"))
            if x["threshold"] == 0.999
        )
    )
    cohort = {x["id"]: x for x in json.load(open(D / "COHORT.json"))}
    done = []
    for row in r["rows"]:
        if not row["edges"]:
            continue
        src = Path(cohort[row["id"]]["source"])
        o = json.load(open(src))
        ps = {p["person_id"]: p for p in o["persons"]}
        aliases = {}

        def root(k):
            while k in aliases:
                k = aliases[k]
            return k

        for e in row["edges"]:
            (a, b) = (root(e["a"]), root(e["b"]))
            assert not set(ps[a]["frames"]) & set(ps[b]["frames"])
            for field in ["frames", "frame_sources", "observation_ids"]:
                ps[a].setdefault(field, {}).update(ps[b].get(field, {}))
            aliases[b] = a
            del ps[b]
        index = {}
        for k, v in o.get("candidate_region_index", {}).items():
            (pid, f) = k.split("/")
            index[f"{root(int(pid))}/{f}"] = v
        o["candidate_region_index"] = index
        o["persons"] = list(ps.values())
        o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
        assert o["person_count"] == row["candidate"]
        o["algorithm_version"] = "gap_candidate"
        o["gap_source"] = str(src)
        o["gap_edges"] = row["edges"]
        o["gap_aliases"] = aliases
        o["candidate_only_not_formal_metrics"] = True
        out = D / "candidate_initial" / row["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "observations.json").write_text(json.dumps(o))
        (out / "REPAIR.json").write_text(json.dumps(row, indent=2))
        done.append(
            dict(
                id=row["id"],
                before=row["baseline"],
                after=row["candidate"],
                output=str(out),
            )
        )
    (D / "CANDIDATE_INITIAL_EXPORT.json").write_text(json.dumps(done, indent=2))


def export_shots(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    ev = {r["id"]: r for r in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    reg = next(
        (
            r
            for r in json.load(open(D / "SHOT_CONTEXT_CANDIDATES.json"))
            if r["split"] == 0.2 and r["merge"] == 0.2
        )
    )
    reports = []
    for r in reg["rows"]:
        if r["candidate"] == r["baseline"]:
            continue
        key = r["id"]
        src = Path(cohort[key]["source"])
        o = json.load(open(src))
        out = D / "candidate_shots" / key
        out.mkdir(parents=True, exist_ok=True)
        if key not in ev or (
            (D / "candidate_initial" / key / "observations.json").exists()
            and len(r["groups"]) == len({n["pid"] for n in ev[key]["nodes"]})
        ):
            p = D / "candidate_initial" / key / "observations.json"
            o = json.load(open(p))
            mapping = {}
        else:
            e = ev[key]
            nodes = e["nodes"]
            cuts = json.load(open(Path(e["source"]) / "RESULT.json"))["shot_boundaries"]
            nextid = max((p["person_id"] for p in o["persons"])) + 1
            mapping = {}
            used = set()
            for g in r["groups"]:
                ids = sorted({nodes[i]["pid"] for i in g})
                owner = next((i for i in ids if i not in used), nextid)
                if owner == nextid:
                    nextid += 1
                used.add(owner)
                for i in g:
                    mapping[nodes[i]["pid"], nodes[i]["shot"]] = owner
            new = {}
            index = {}
            source_map = []
            for p in o["persons"]:
                for f, b in p["frames"].items():
                    shot = sum((int(f) >= k for k in cuts)) - 1
                    owner = mapping.get((p["person_id"], shot), p["person_id"])
                    q = new.setdefault(
                        owner,
                        {
                            **copy.deepcopy(p),
                            "person_id": owner,
                            "frames": {},
                            "frame_sources": {},
                            "observation_ids": {},
                        },
                    )
                    assert f not in q["frames"], ("overlapping entities", key, owner, f)
                    q["frames"][f] = b
                    for field in ["frame_sources", "observation_ids"]:
                        if f in p.get(field, {}):
                            q[field][f] = p[field][f]
                    oldkey = f"{p['person_id']}/{f}"
                    newkey = f"{owner}/{f}"
                    if oldkey in o.get("candidate_region_index", {}):
                        index[newkey] = o["candidate_region_index"][oldkey]
                    source_map.append(dict(frame=int(f), old=p["person_id"], new=owner))
            o["persons"] = list(new.values())
            o["candidate_region_index"] = index
            o["person_count"] = sum(
                (p.get("role", "main") == "main" for p in new.values())
            )
            o["gap_frame_mapping"] = source_map
        assert o["person_count"] == r["candidate"], (
            key,
            o["person_count"],
            r["candidate"],
        )
        o["algorithm_version"] = "gap_candidate_shots"
        o["gap_source"] = str(src)
        o["candidate_only_not_formal_metrics"] = True
        o["gap_region_note"] = (
            "Native mask rows reused without alteration; entity/frame keys remapped. Downstream metrics not rerun."
        )
        (out / "observations.json").write_text(json.dumps(o))
        (out / "REPAIR.json").write_text(json.dumps(r, indent=2))
        reports.append(
            dict(id=key, before=r["baseline"], after=r["candidate"], output=str(out))
        )
    (D / "CANDIDATE_SHOTS_EXPORT.json").write_text(json.dumps(reports, indent=2))


def export_color(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    ev = {r["id"]: r for r in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    reg = next(
        (
            r
            for r in json.load(open(D / "SHOT_CLOTHING_CANDIDATES.json"))
            if r["split"] == 0.2 and r["merge"] == 0.2
        )
    )
    reports = []
    for r in reg["rows"]:
        if r["candidate"] == r["baseline"]:
            continue
        key = r["id"]
        src = Path(cohort[key]["source"])
        o = json.load(open(src))
        out = D / "candidate_color" / key
        out.mkdir(parents=True, exist_ok=True)
        if key not in ev or (
            (D / "candidate_initial" / key / "observations.json").exists()
            and len(r["groups"]) == len({n["pid"] for n in ev[key]["nodes"]})
        ):
            p = D / "candidate_initial" / key / "observations.json"
            o = json.load(open(p))
            mapping = {}
        else:
            e = ev[key]
            nodes = e["nodes"]
            cuts = json.load(open(Path(e["source"]) / "RESULT.json"))["shot_boundaries"]
            nextid = max((p["person_id"] for p in o["persons"])) + 1
            mapping = {}
            used = set()
            for g in r["groups"]:
                ids = sorted({nodes[i]["pid"] for i in g})
                owner = next((i for i in ids if i not in used), nextid)
                if owner == nextid:
                    nextid += 1
                used.add(owner)
                for i in g:
                    mapping[nodes[i]["pid"], nodes[i]["shot"]] = owner
            new = {}
            index = {}
            source_map = []
            for p in o["persons"]:
                for f, b in p["frames"].items():
                    shot = sum((int(f) >= k for k in cuts)) - 1
                    owner = mapping.get((p["person_id"], shot), p["person_id"])
                    q = new.setdefault(
                        owner,
                        {
                            **copy.deepcopy(p),
                            "person_id": owner,
                            "frames": {},
                            "frame_sources": {},
                            "observation_ids": {},
                        },
                    )
                    assert f not in q["frames"], ("overlapping entities", key, owner, f)
                    q["frames"][f] = b
                    for field in ["frame_sources", "observation_ids"]:
                        if f in p.get(field, {}):
                            q[field][f] = p[field][f]
                    oldkey = f"{p['person_id']}/{f}"
                    newkey = f"{owner}/{f}"
                    if oldkey in o.get("candidate_region_index", {}):
                        index[newkey] = o["candidate_region_index"][oldkey]
                    source_map.append(dict(frame=int(f), old=p["person_id"], new=owner))
            o["persons"] = list(new.values())
            o["candidate_region_index"] = index
            o["person_count"] = sum(
                (p.get("role", "main") == "main" for p in new.values())
            )
            o["gap_frame_mapping"] = source_map
        assert o["person_count"] == r["candidate"], (
            key,
            o["person_count"],
            r["candidate"],
        )
        o["algorithm_version"] = "gap_candidate_color"
        o["gap_source"] = str(src)
        o["candidate_only_not_formal_metrics"] = True
        o["gap_region_note"] = (
            "Native mask rows reused without alteration; entity/frame keys remapped. Downstream metrics not rerun."
        )
        (out / "observations.json").write_text(json.dumps(o))
        (out / "REPAIR.json").write_text(json.dumps(r, indent=2))
        reports.append(
            dict(id=key, before=r["baseline"], after=r["candidate"], output=str(out))
        )
    (D / "CANDIDATE_COLOR_EXPORT.json").write_text(json.dumps(reports, indent=2))


def export_shot_tracks(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    recover = {r["id"]: r["recover"] for r in json.load(open(D / "RECOVER_NOVEL.json"))}
    clip = {
        r["id"]: r["candidates"] for r in json.load(open(D / "CLIPPED_FRAGMENT.json"))
    }
    ev = {r["id"]: r for r in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    reports = []
    for c in cohort:
        key = c["id"]
        prior = D / "candidate_shots" / key / "observations.json"
        source = prior if prior.exists() else Path(c["source"])
        o = json.load(open(source))
        original_count = json.load(open(c["source"]))["person_count"]
        out = D / "candidate_tracks" / key
        out.mkdir(parents=True, exist_ok=True)
        actions = []
        for reject in clip.get(key, []):
            for p in o["persons"]:
                if p["person_id"] == reject["pid"]:
                    p["role"] = "partial_unattributed"
                    actions.append(dict(type="exclude_partial", **reject))
        new_masks = []
        if recover.get(key):
            sd = Path(ev[key]["source"])
            dd = dense_directory
            rows = json.load(open(sd / "rows.json"))
            unassigned = json.load(open(dd / "UNASSIGNED.json"))
            cuts = json.load(open(sd / "RESULT.json"))["shot_boundaries"]
            E = np.load(sd / "features.npz")["vectors"]
            nextid = max((p["person_id"] for p in o["persons"])) + 1
            for candidate in recover[key]:
                ids = candidate["rows"]
                shots = {rows[i]["shot"] for i in ids}
                mean = E[ids].mean(0)
                mean /= max(1e-08, np.linalg.norm(mean))
                p = dict(
                    person_id=nextid,
                    role="main",
                    frames={},
                    frame_sources={},
                    observation_ids={},
                )
                last = None
                for r in unassigned:
                    shot = sum((r["frame"] >= k for k in cuts)) - 1
                    if shot not in shots:
                        continue
                    cache = Path(r["cache"])
                    z = np.load(cache)
                    (_, H, W) = map(int, z["shape"])
                    packed = z["packed"]
                    idxs = [j for (j, m) in enumerate(packed) if m.any()]
                    V = np.load(dd / (str(r["frame"]) + "_features.npz"))["vectors"]
                    v = V[idxs.index(r["mask"])]
                    sim = float(v @ mean / max(1e-08, np.linalg.norm(v)))
                    if sim < 0.8:
                        continue
                    if str(r["frame"]) in p["frames"]:
                        raise ValueError("ambiguous recovery")
                    p["frames"][str(r["frame"])] = r["box"]
                    p["frame_sources"][str(r["frame"])] = [
                        dict(fresh_mask=str(cache), index=r["mask"], frame=r["frame"])
                    ]
                    new_masks.append((f"{nextid}/{r['frame']}", packed[r["mask"]]))
                assert len(p["frames"]) >= 3, (key, candidate)
                o["persons"].append(p)
                actions.append(
                    dict(
                        type="recover",
                        person=nextid,
                        frames=len(p["frames"]),
                        proof=candidate,
                    )
                )
                nextid += 1
        if new_masks:
            z = np.load(o["candidate_region_bundle"])
            packed = list(z["packed"])
            shape = z["shape"]
            index = o["candidate_region_index"]
            for key2, m in new_masks:
                index[key2] = dict(row=len(packed))
                packed.append(m)
            packed = np.array(packed)
            frames = {}
            for k, r in index.items():
                frames.setdefault(k.split("/")[1], []).append(r["row"])
            for f, rs in frames.items():
                seen = np.zeros_like(packed[rs[0]])
                overlap = np.zeros_like(seen)
                for row in rs:
                    overlap |= seen & packed[row]
                    seen |= packed[row]
                for row in rs:
                    packed[row] &= ~overlap
            np.savez_compressed(out / "regions.npz", packed=packed, shape=shape)
            o["candidate_region_bundle"] = str(out / "regions.npz")
        o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
        o["algorithm_version"] = "gap_candidate_tracks"
        o["gap_source"] = str(source)
        o["gap_r5_actions"] = actions
        (out / "observations.json").write_text(json.dumps(o))
        reports.append(
            dict(
                id=c["id"],
                baseline=original_count,
                candidate=o["person_count"],
                output=str(out),
                actions=actions,
            )
        )
    res = dict(total=len(reports), rows=reports)
    (D / "shot_track_candidates.json").write_text(json.dumps(res, indent=2))


def export_gap_masks(D, ledger, shot_directory=None, dense_directory=None):
    cohort = json.load(open(D / "COHORT.json"))
    target = {r["id"]: r for r in json.load(open(D / "gap_mask_candidates.json"))["rows"]}
    restore = {
        r["id"]: r["restore"] for r in json.load(open(D / "BACKGROUND_RECHECK.json"))
    }
    exclude = {r["id"]: r["exclude"] for r in json.load(open(D / "BORDER_SLIVER.json"))}
    a = json.load(open(D / "SHOT_CONTEXT_CANDIDATES.json"))[1]
    b = json.load(open(D / "SHOT_CLOTHING_CANDIDATES.json"))[1]
    color = {
        x["id"] for (x, y) in zip(a["rows"], b["rows"]) if x["groups"] != y["groups"]
    }
    report = []
    for c in cohort:
        key = c["id"]
        src = (
            D
            / ("candidate_color" if key in color else "candidate_tracks")
            / key
            / "observations.json"
        )
        o = json.load(open(src))
        r = target[key]
        out = D / "candidate_gap_masks" / key
        out.mkdir(parents=True, exist_ok=True)
        ps = {p["person_id"]: p for p in o["persons"]}
        index = copy.deepcopy(o.get("candidate_region_index", {}))
        archive = []
        changes = []
        for p in restore.get(key, []):
            ps[p["person"]]["role"] = "main"
            changes.append(dict(type="restore_persistent_subject", **p))
        for p in exclude.get(key, []):
            ps[p["person"]]["role"] = "partial_unattributed"
            changes.append(dict(type="border_sliver", **p))
        aliases = r.get("new_actions", []) + [
            dict(type="occluded_continuous_alias", **p)
            for p in r.get("occluded_aliases", [])
        ]
        for act in aliases:
            old = act["person"]
            p = ps[old]
            archive.append(dict(person=copy.deepcopy(p), reason=act["type"], proof=act))
            frameowners = {
                str(v["frame"]): v["owners"][0]
                for v in act.get("proof", {}).get("evidence", [])
                if len(v["owners"]) == 1
            }
            unknown = []
            for f, box in p["frames"].items():
                owner = (
                    frameowners.get(f) if act["type"] == "mixed_track" else act["owner"]
                )
                if owner is None:
                    unknown.append(f)
                    continue
                q = ps[owner]
                if f not in q["frames"]:
                    q["frames"][f] = box
                    for field in ["frame_sources", "observation_ids"]:
                        if f in p.get(field, {}):
                            q.setdefault(field, {})[f] = p[field][f]
                    if f"{old}/{f}" in index:
                        index[f"{owner}/{f}"] = copy.deepcopy(index[f"{old}/{f}"])
            changes.append(
                dict(
                    type=act["type"],
                    person=old,
                    owner=act.get("owner"),
                    owners=act.get("owners"),
                    unattributed_frames=unknown,
                )
            )
            del ps[old]
        o["persons"] = list(ps.values())
        valid = {f"{pid}/{f}" for (pid, p) in ps.items() for f in p["frames"]}
        index = {k: v for (k, v) in index.items() if k in valid}
        missing = sorted(valid - set(index))
        o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
        assert o["person_count"] == r["candidate"], (
            key,
            o["person_count"],
            r["candidate"],
        )
        z = np.load(o["candidate_region_bundle"])
        oldpacked = z["packed"]
        shape = z["shape"]
        packed = []
        newindex = {}
        for k, entry in index.items():
            newindex[k] = {**entry, "row": len(packed)}
            packed.append(oldpacked[entry["row"]])
        packed = np.array(packed, dtype=np.uint8)
        np.savez_compressed(out / "regions.npz", packed=packed, shape=shape)
        o["candidate_region_bundle"] = str(out / "regions.npz")
        o["candidate_region_index"] = newindex
        o["regions_path"] = str(out / "REGIONS.json")
        o["algorithm_version"] = "gap_candidate_gap_masks"
        o["all_person_count"] = len(ps)
        o["gap_r6_changes"] = changes
        o["gap_r6_archive"] = archive
        o["gap_source"] = str(src)
        o["candidate_only_not_formal_metrics"] = True
        (out / "REGIONS.json").write_text(
            json.dumps(
                dict(
                    version="gap_candidate_gap_masks",
                    bundle=o["candidate_region_bundle"],
                    index=newindex,
                    missing=missing,
                )
            )
        )
        (out / "observations.json").write_text(json.dumps(o))
        report.append(
            dict(
                id=key,
                baseline=r["baseline"],
                candidate=o["person_count"],
                missing_regions=len(missing),
                changes=changes,
                output=str(out),
            )
        )
    res = dict(
        total=len(report),
        missing_region_observations=sum((r["missing_regions"] for r in report)),
        rows=report,
    )
    (D / "gap_mask_export_candidates.json").write_text(json.dumps(res, indent=2))


def export_reassociated(D, ledger, shot_directory=None, dense_directory=None):
    cohort = {r["id"]: r for r in json.load(open(D / "COHORT.json"))}
    ev = {r["id"]: r for r in json.load(open(D / "SHOT_IDENTITY_EVIDENCE.json"))}
    reg = next(
        (
            r
            for r in json.load(open(D / "SHOT_CLOTHING_CANDIDATES.json"))
            if r["split"] == 0.2 and r["merge"] == 0.2
        )
    )
    reports = []
    for r in reg["rows"]:
        if r["candidate"] == r["baseline"]:
            continue
        key = r["id"]
        src = Path(cohort[key]["source"])
        o = json.load(open(src))
        out = D / "candidate_color" / key
        out.mkdir(parents=True, exist_ok=True)
        if key not in ev or (
            (D / "candidate_initial" / key / "observations.json").exists()
            and len(r["groups"]) == len({n["pid"] for n in ev[key]["nodes"]})
        ):
            p = D / "candidate_initial" / key / "observations.json"
            o = json.load(open(p))
            mapping = {}
        else:
            e = ev[key]
            nodes = e["nodes"]
            cuts = json.load(open(Path(e["source"]) / "RESULT.json"))["shot_boundaries"]
            nextid = max((p["person_id"] for p in o["persons"])) + 1
            mapping = {}
            used = set()
            for g in r["groups"]:
                ids = sorted({nodes[i]["pid"] for i in g})
                owner = next((i for i in ids if i not in used), nextid)
                if owner == nextid:
                    nextid += 1
                used.add(owner)
                for i in g:
                    mapping[nodes[i]["pid"], nodes[i]["shot"]] = owner
            new = {}
            index = {}
            source_map = []
            for p in o["persons"]:
                for f, b in p["frames"].items():
                    shot = sum((int(f) >= k for k in cuts)) - 1
                    owner = mapping.get((p["person_id"], shot), p["person_id"])
                    q = new.setdefault(
                        owner,
                        {
                            **copy.deepcopy(p),
                            "person_id": owner,
                            "frames": {},
                            "frame_sources": {},
                            "observation_ids": {},
                        },
                    )
                    assert f not in q["frames"], ("overlapping entities", key, owner, f)
                    q["frames"][f] = b
                    for field in ["frame_sources", "observation_ids"]:
                        if f in p.get(field, {}):
                            q[field][f] = p[field][f]
                    oldkey = f"{p['person_id']}/{f}"
                    newkey = f"{owner}/{f}"
                    if oldkey in o.get("candidate_region_index", {}):
                        index[newkey] = o["candidate_region_index"][oldkey]
                    source_map.append(dict(frame=int(f), old=p["person_id"], new=owner))
            o["persons"] = list(new.values())
            o["candidate_region_index"] = index
            o["person_count"] = sum(
                (p.get("role", "main") == "main" for p in new.values())
            )
            o["gap_frame_mapping"] = source_map
        assert o["person_count"] == r["candidate"], (
            key,
            o["person_count"],
            r["candidate"],
        )
        o["algorithm_version"] = "gap_candidate_color"
        o["gap_source"] = str(src)
        o["candidate_only_not_formal_metrics"] = True
        o["gap_region_note"] = (
            "Native mask rows reused without alteration; entity/frame keys remapped. Downstream metrics not rerun."
        )
        (out / "observations.json").write_text(json.dumps(o))
        (out / "REPAIR.json").write_text(json.dumps(r, indent=2))
        reports.append(
            dict(id=key, before=r["baseline"], after=r["candidate"], output=str(out))
        )
    (D / "CANDIDATE_COLOR_EXPORT.json").write_text(json.dumps(reports, indent=2))


def publish_reassociated(D, ledger, shot_directory=None, dense_directory=None):
    old = json.load(open(D / "gap_mask_export_candidates.json"))
    short = {x["id"]: x for x in json.load(open(D / "short_track_confirmed.json"))["rows"]}
    out = []
    for r in old["rows"]:
        key = r["id"]
        s = D / "reassociation/candidate_color" / key / "observations.json"
        s = s if s.exists() else Path(r["output"]) / "observations.json"
        o = json.load(open(s))
        acts = short[key]["actions"]
        ids = {a["person"] for a in acts}
        for p in o["persons"]:
            if p["person_id"] in ids:
                p["role"] = "unconfirmed_or_background"
        o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
        o["gap_refinement_actions"] = acts
        o["algorithm_version"] = "gap_reassociated_candidate"
        dest = D / "candidate_reassociated" / key
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "observations.json").write_text(json.dumps(o))
        out.append(
            dict(
                **{
                    k: v
                    for (k, v) in r.items()
                    if k not in ["candidate", "correct", "output"]
                },
                candidate=o["person_count"],
                output=str(dest),
            )
        )
    res = dict(total=len(out), rows=out)
    (D / "reassociated_export_candidates.json").write_text(json.dumps(res, indent=2))


def export_regions(D, ledger, shot_directory=None, dense_directory=None):
    base = json.load(open(D / "split_track_export_candidates.json"))
    ev = {
        x["id"]: x for x in json.load(open(D / "recovery/SHOT_IDENTITY_EVIDENCE.json"))
    }
    rec = {
        x["id"]: x["recover"] for x in json.load(open(D / "recovery/RECOVER_NOVEL.json"))
    }
    prior = {x["id"]: x["recover"] for x in json.load(open(D / "RECOVER_NOVEL.json"))}
    for r in base["rows"]:
        added = [a for a in rec.get(r["id"], []) if a not in prior.get(r["id"], [])]
        if not added:
            continue
        o = json.load(open(Path(r["output"]) / "observations.json"))
        sd = Path(ev[r["id"]]["source"])
        rows = json.load(open(sd / "rows.json"))
        z = np.load(o["candidate_region_bundle"])
        packed = list(z["packed"])
        shape = z["shape"]
        out = D / "candidate_regions" / r["id"]
        out.mkdir(parents=True, exist_ok=True)
        for a in added:
            pid = max((p["person_id"] for p in o["persons"])) + 1
            p = dict(
                person_id=pid,
                role="main",
                frames={},
                frame_sources={},
                observation_ids={},
            )
            for i in a["rows"]:
                row = rows[i]
                f = str(row["frame"])
                p["frames"][f] = row["box"]
                path = sd / (f + ".npz")
                p["frame_sources"][f] = [
                    dict(fresh_mask=str(path), index=row["mask_index"])
                ]
                m = np.load(path)["packed"][row["mask_index"]]
                o["candidate_region_index"][str(pid) + "/" + f] = dict(row=len(packed))
                packed.append(m)
            o["persons"].append(p)
        np.savez_compressed(out / "regions.npz", packed=np.array(packed), shape=shape)
        o["candidate_region_bundle"] = str(out / "regions.npz")
        o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
        o["gap_recovery_proof"] = added
        o["gap_recovery_limitation"] = (
            "Recovered detections exported at actual sampled frames only; dense propagation not yet verified."
        )
        (out / "observations.json").write_text(json.dumps(o))
        r["candidate"] = o["person_count"]
        r["output"] = str(out)
    (D / "region_export_candidates.json").write_text(json.dumps(base, indent=2))


def export_final(D, ledger, shot_directory=None, dense_directory=None):
    base = json.load(open(D / "region_export_candidates.json"))
    old = copy.deepcopy(base)
    gaps = json.load(open(D / "gap_identity.json"))
    surfaces = json.load(open(D / "surface_decisions.json"))
    changes = []
    for r in base["rows"]:
        ga = [x for x in gaps if x["id"] == r["id"]]
        su = [x for x in surfaces if x["id"] == r["id"] and x["accepted"]]
        if not ga and (not su):
            continue
        o = json.load(open(Path(r["output"]) / "observations.json"))
        acts = []
        for a in ga:
            p = next((p for p in o["persons"] if p["person_id"] == a["person"]))
            q = copy.deepcopy(p)
            newid = max((p["person_id"] for p in o["persons"])) + 1
            q["person_id"] = newid
            fs = [f for f in p["frames"] if int(f) >= a["boundary"]]
            assert fs and len(fs) < len(p["frames"])
            for field in ["frames", "frame_sources", "observation_ids", "region_keys"]:
                if isinstance(p.get(field), dict):
                    q[field] = {f: p[field].pop(f) for f in fs if f in p[field]}
            for f in fs:
                key = str(p["person_id"]) + "/" + f
                if key in o["candidate_region_index"]:
                    o["candidate_region_index"][str(newid) + "/" + f] = o[
                        "candidate_region_index"
                    ].pop(key)
            q["split_source_person"] = p["person_id"]
            q["split_evidence"] = a
            o["persons"].append(q)
            acts.append(dict(kind="gap_identity_split", new_person=newid, **a))
        for a in su:
            p = next((p for p in o["persons"] if p["person_id"] == a["person"]))
            p["role"] = "nonphysical_surface_candidate"
            p["role_evidence"] = a
            acts.append(dict(kind="exclude_surface_image", **a))
        o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
        o["gap_r11_actions"] = acts
        o["candidate_revision"] = "gap_final"
        o["candidate_only_not_formal_metrics"] = True
        out = D / "candidate_final" / r["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "observations.json").write_text(json.dumps(o))
        r["output"] = str(out)
        r["candidate"] = o["person_count"]
        changes.append(
            dict(
                id=r["id"],
                old=next((x["candidate"] for x in old["rows"] if x["id"] == r["id"])),
                new=r["candidate"],
                actions=acts,
            )
        )
    base["changes"] = changes
    base["version"] = "gap_final"
    base["surface_evidence_candidates"] = len(surfaces)
    (D / "final_export_candidates.json").write_text(json.dumps(base, indent=2))
