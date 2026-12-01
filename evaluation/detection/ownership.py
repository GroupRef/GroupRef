from pathlib import Path
import collections
import copy
import cv2
import itertools
import json
import numpy as np
import statistics
from evaluation.models import preserve_autocast


def read_optional(p, default=None):
    return json.load(open(p)) if Path(p).exists() else default


def export_repaired(source, d, out, ledger):
    (source, d, out) = map(Path, (source, d, out))
    o = read_optional(source / "observations.json")
    original = copy.deepcopy(o)
    reg = read_optional(source / "REGIONS.json", {"contours": {}, "index": {}})
    ps = {p["person_id"]: copy.deepcopy(p) for p in o["persons"]}
    aliases = {}
    actions = []
    retire = {}
    missing = []
    if not (d / "SEMANTIC_COMPLETE.json").exists():
        missing.append("reflection stage incomplete")
    if not (d / "SHORT_COMPLETE.json").exists():
        missing.append("mixed-box stage incomplete")

    def alias(a, b, why):
        if a == b:
            raise ValueError("Self alias")
        if a in aliases and aliases[a] != b:
            raise ValueError("Conflicting alias")
        aliases[a] = b
        actions.append({"type": "alias", "person": a, "owner": b, "evidence": why})

    from evaluation.detection.fragments import propose
    from evaluation.detection.fragments import bridge

    for e in propose(o) + bridge(o):
        alias(e["id"], e["owner"], e)
    raw = ledger.get("raw_candidates", [])
    for p in ps.values():
        if (
            p.get("role", "main") != "main"
            or p.get("pose_ids")
            or len(p["frames"]) < 5
            or (
                statistics.median(
                    ((b[2] - b[0]) / max(1, b[3] - b[1]) for b in p["frames"].values())
                )
                < 1.5
            )
        ):
            continue
        hits = {}
        heads = set()
        for item in raw:
            s = item.get("source", {})
            f = str(s.get("frame"))
            b = p["frames"].get(f)
            if b is None:
                continue
            kp = s.get("detection", {}).get("keypoints", [])

            def inside(k):
                return (
                    len(k) >= 3
                    and k[2] >= 0.5
                    and (b[0] <= k[0] <= b[2])
                    and (b[1] <= k[1] <= b[3])
                )

            if any((inside(k) for k in kp[:5])):
                heads.add(f)
            if any((inside(k) for k in kp[9:11])):
                hits.setdefault(str(s.get("source_physical_id")), set()).add(f)
        if hits:
            b = max(hits, key=lambda x: len(hits[x]))
            support = len(hits[b]) / len(p["frames"])
            head = len(heads) / len(p["frames"])
            if support >= 0.4 and head == 0 and (p["person_id"] not in aliases):
                retire[p["person_id"]] = {
                    "reason": "partial_limb",
                    "wrist_source": b,
                    "support": support,
                    "head_rate": head,
                }
    for fn in [
        "POSE_FRAGMENT_PROBE.json",
        "FACE_ANCHOR_DUPLICATE.json",
        "FLOW_ANCHOR.json",
        "OCCLUSION_CYCLE_BRIDGE.json",
    ]:
        rows = read_optional(d / fn)
        if rows is None:
            missing.append(fn)
            continue
        for e in rows:
            if fn == "POSE_FRAGMENT_PROBE.json":
                if not e["unique"]:
                    continue
                owner = e["owners"][0]["owner"]
            else:
                if not e["eligible"]:
                    continue
                owner = e["owner"]
            if e["person"] not in aliases:
                alias(e["person"], owner, {"module": fn, **e})
    for e in read_optional(d / "SHORT_OWNERSHIP_PROBE.json", []):
        p = ps.get(e["person"])
        if (
            p
            and e["eligible"]
            and (set(map(int, p["frames"])) == {r["frame"] for r in e["evidence"]})
            and (e["person"] not in aliases)
        ):
            retire[e["person"]] = {"reason": "mixed_duplicate", "proof": e}
    for e in read_optional(d / "STALE_CONSTANT_REGION.json", []):
        if e["eligible"]:
            retire[e["person"]] = {"reason": "stale_duplicate", "proof": e}
    for e in read_optional(d / "BACKGROUND_PROBE.json", []):
        ps[e["person"]]["role"] = "background"
        actions.append({"type": "background", "proof": e})
    for e in read_optional(d / "SURFACE_RELATION_PROBE.json", []):
        if e["eligible"]:
            retire[e["person"]] = {"reason": "reflection", "proof": e}
    sources = {pid: {f: (pid, f) for f in p["frames"]} for (pid, p) in ps.items()}
    for a in list(aliases):
        seen = {a}
        b = aliases[a]
        while b in aliases:
            if b in seen:
                raise ValueError("Alias cycle")
            seen.add(b)
            b = aliases[b]
        aliases[a] = b
    for a, b in aliases.items():
        if a in retire or b in retire:
            raise ValueError("Retired alias endpoint")
        for f, box in ps[a]["frames"].items():
            if f not in ps[b]["frames"]:
                ps[b]["frames"][f] = box
                sources[b][f] = (a, f)
                for field in ["frame_sources", "observation_ids"]:
                    if f in ps[a].get(field, {}):
                        ps[b].setdefault(field, {})[f] = ps[a][field][f]
        ps[b]["pose_ids"] = sorted(
            set(ps[b].get("pose_ids", []) + ps[a].get("pose_ids", []))
        )
    for a in aliases:
        ps.pop(a)
        sources.pop(a)
    for pid, proof in retire.items():
        if pid in ps:
            ps.pop(pid)
            sources.pop(pid)
            actions.append({"type": "retire", "person": pid, **proof})
    sd = d / "shot_repair"
    dirs = list(sd.iterdir()) if sd.exists() else []
    extra_masks = {}
    nextid = max([p["person_id"] for p in o["persons"]] + [-1]) + 1
    for shot in dirs:
        split = read_optional(shot / "EXISTING_TRACK_SPLIT_QUALITY.json")
        if split is None:
            if (shot / "RESULT.json").exists():
                missing.append("quality-filtered shot split")
            continue
        cuts = read_optional(shot / "RESULT.json")["shot_boundaries"]
        rows = read_optional(shot / "rows.json")
        for e in split["splits"]:
            pid = e["person"]
            if pid not in ps:
                raise ValueError("Split of retired/aliased person")
            p = ps[pid]
            base = copy.deepcopy(p)
            oldsrc = dict(sources[pid])
            assign = {
                s: i for (i, cluster) in enumerate(e["shot_clusters"]) for s in cluster
            }
            for i, cluster in enumerate(e["shot_clusters"]):
                newpid = pid if i == 0 else nextid
                if i:
                    nextid += 1
                fs = [
                    f
                    for f in base["frames"]
                    if assign.get(
                        int(np.searchsorted(cuts, int(f), side="right") - 1), 0
                    )
                    == i
                ]
                q = copy.deepcopy(base)
                q["person_id"] = newpid
                q["frames"] = {f: base["frames"][f] for f in fs}
                for field in ["frame_sources", "observation_ids"]:
                    q[field] = {
                        f: base.get(field, {}).get(f)
                        for f in fs
                        if f in base.get(field, {})
                    }
                if not fs:
                    raise ValueError("Empty split")
                ps[newpid] = q
                sources[newpid] = {f: oldsrc[f] for f in fs}
            actions.append({"type": "split", "proof": e})
        linked = read_optional(shot / "LINKED.json")
        for e in read_optional(d / "COVERAGE_PROBE.json", []):
            if e["face_frames"] < 2 or e["height_ratio"] < 0.35:
                continue
            group = linked["groups"][e["group"]]
            pid = nextid
            nextid += 1
            p = {
                "person_id": pid,
                "role": "main",
                "pose_ids": [],
                "frames": {},
                "frame_sources": {},
                "observation_ids": {},
                "region_kind": "standard_recovered",
            }
            sources[pid] = {}
            for r in group:
                f = str(r["frame"])
                p["frames"][f] = r["box"]
                z = np.load(shot / (f + ".npz"))
                (_, H, W) = map(int, z["shape"])
                mask = np.unpackbits(z["packed"][r["mask_index"]], axis=-1)[
                    :, :W
                ].astype("uint8")
                extra_masks[pid, f] = mask
                p["frame_sources"][f] = [
                    {
                        "fresh_mask": str(shot / (f + ".npz")),
                        "index": r["mask_index"],
                        "frame": int(f),
                    }
                ]
            ps[pid] = p
            actions.append({"type": "recover", "person": pid, "proof": e})
            missing.append("recovered entity dense temporal evidence")
    newreg = {"contours": {}, "index": {}, "unavailable_regions": []}
    frame_regions = {}
    unavailable = []
    for pid, p in ps.items():
        for f in p["frames"]:
            key = f"{pid}/{f}"
            src = sources[pid].get(f)
            sk = f"{src[0]}/{src[1]}" if src else None
            contours = reg["contours"].get(sk) if sk else None
            if (pid, f) in extra_masks:
                (cnt, _) = cv2.findContours(
                    extra_masks[pid, f], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                contours = [c[:, 0, :].tolist() for c in cnt if len(c) >= 3]
            if contours:
                newreg["contours"][key] = contours
                newreg["index"][key] = {
                    **reg.get("index", {}).get(sk, {}),
                    "source_key": sk,
                    "entity": pid,
                    "frame": int(f),
                }
            else:
                unavailable.append(
                    {
                        "key": key,
                        "reason": "no native segmentation; real detection retained, no rectangle mask invented",
                    }
                )
            frame_regions.setdefault(f, []).append(
                {
                    "entity": pid,
                    "bbox": p["frames"][f],
                    "region_key": key if contours else None,
                    "source_key": sk,
                    "role": p.get("role", "main"),
                }
            )
    cap = cv2.VideoCapture(o["video"])
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    packed = []
    disputes = []
    native = None
    if o.get("candidate_region_bundle") and Path(o["candidate_region_bundle"]).exists():
        zz = np.load(o["candidate_region_bundle"])
        native = {"packed": zz["packed"]}
        zz.close()
    for f, entries in frame_regions.items():
        masks = []
        keys = []
        for entry in entries:
            pid = entry["entity"]
            key = f"{pid}/{f}"
            sk = entry["source_key"]
            mask = extra_masks.get((pid, f))
            if (
                mask is None
                and native is not None
                and (sk in original.get("candidate_region_index", {}))
            ):
                rr = original["candidate_region_index"][sk]["row"]
                mask = np.unpackbits(native["packed"][rr], axis=-1)[:, :W].astype(
                    "uint8"
                )
            if mask is None:
                src = sources[pid].get(f)
                sp = next(
                    (
                        p
                        for p in original["persons"]
                        if src and p["person_id"] == src[0]
                    ),
                    None,
                )
                info = next(
                    (
                        v
                        for v in (sp or {}).get("frame_sources", {}).get(f, [])
                        if v.get("fresh_mask")
                    ),
                    None,
                )
                if info:
                    zz = np.load(info["fresh_mask"])
                    mask = np.unpackbits(zz["packed"][info["index"]], axis=-1)[
                        :, :W
                    ].astype("uint8")
            if mask is not None:
                if mask.shape != (H, W):
                    raise ValueError("Native mask shape mismatch")
                keys.append((key, entry))
                masks.append(mask.astype(bool))
            else:
                newreg["contours"].pop(key, None)
                newreg["index"].pop(key, None)
                entry["region_key"] = None
        if masks:
            overlap = np.sum(masks, axis=0) > 1
            if overlap.any():
                disputes.append({"frame": int(f), "pixels": int(overlap.sum())})
            for (key, entry), mask in zip(keys, masks):
                mask = mask & ~overlap
                if not mask.any():
                    newreg["contours"].pop(key, None)
                    newreg["index"].pop(key, None)
                    entry["region_key"] = None
                    continue
                (yy, xx) = np.where(mask)
                (cnt, _) = cv2.findContours(
                    mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                newreg["contours"][key] = [
                    v[:, 0, :].tolist() for v in cnt if len(v) >= 3
                ]
                newreg["index"][key] = {
                    "row": len(packed),
                    "box": [
                        int(xx.min()),
                        int(yy.min()),
                        int(xx.max() + 1),
                        int(yy.max() + 1),
                    ],
                    "source_key": entry["source_key"],
                    "disputed_pixels": int(overlap.sum()),
                }
                entry["region_key"] = key
                packed.append(np.packbits(mask, axis=-1))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "regions.npz",
        packed=(
            np.asarray(packed, dtype="uint8")
            if packed
            else np.zeros((0, H, (W + 7) // 8), dtype="uint8")
        ),
        shape=np.array([H, W]),
    )
    o["candidate_region_bundle"] = str(out / "regions.npz")
    o["candidate_region_index"] = newreg["index"]
    o["region_contract"] = (
        "standard native mask ownership; aliases select real sources; shared pixels excluded and recorded; no invented masks"
    )
    newreg["disputes"] = disputes
    unavailable = [
        {
            "key": f"{e['entity']}/{f}",
            "reason": "native region absent or fully disputed; preserved detection",
        }
        for (f, es) in frame_regions.items()
        for e in es
        if e["region_key"] is None
    ]
    retained = {v for vv in sources.values() for v in vv.values()}
    destinations = {}
    for k, v in newreg["index"].items():
        destinations.setdefault(v.get("source_key"), []).append(int(k.split("/")[0]))
    dispositions = {
        f"{p['person_id']}/{f}": {
            "owner": destinations.get(f"{p['person_id']}/{f}", []),
            "alias_owner": aliases.get(p["person_id"]),
            "retired": retire.get(p["person_id"]),
            "retained_detection": (p["person_id"], f) in retained,
        }
        for p in original["persons"]
        for f in p["frames"]
    }
    for key in [
        "ledger_sha256",
        "count_result_sha256",
        "exporter_sha256",
        "source_candidate_sha256",
    ]:
        o.pop(key, None)
    newreg["unavailable_regions"] = unavailable
    o["persons"] = list(ps.values())
    o["person_count"] = sum((p.get("role", "main") == "main" for p in ps.values()))
    o["all_person_count"] = len(ps)
    o["algorithm_version"] = "standard"
    o["regions_path"] = str(out / "REGIONS.json")
    o["release"] = "standard"
    o["source_final_observations"] = str(source / "observations.json")
    o["candidate_only_not_formal_metrics"] = bool(missing)
    o["standard_actions"] = actions
    o["standard_pending"] = sorted(set(missing))
    o["standard_aliases"] = aliases
    out.mkdir(parents=True, exist_ok=True)
    for name, value in [
        ("observations.json", o),
        ("REGIONS.json", newreg),
        ("FRAME_OWNERSHIP.json", frame_regions),
        ("SOURCE_DISPOSITIONS.json", dispositions),
        ("SOURCE_ARCHIVE.json", original),
    ]:
        tmp = out / (name + ".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(out / name)
    report = {
        "old_count": original["person_count"],
        "new_count": o["person_count"],
        "actions": actions,
        "observed_frames": len(frame_regions),
        "regions": len(newreg["index"]),
        "unavailable_regions": len(unavailable),
        "pending": o["standard_pending"],
        "exported": True,
        "fullstandard": not missing,
    }
    (out / "EXPORT.json").write_text(json.dumps(report, indent=2))
    return report


def export(o, destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(o["candidate_region_bundle"]) as z:
        packed = z["packed"].copy()
        (h, w) = map(int, z["shape"][-2:])
    contours = {}
    for key, idx in o["candidate_region_index"].items():
        mask = np.unpackbits(packed[idx["row"]], axis=-1)[:, :w].astype(np.uint8)
        (cs, _) = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours[key] = [c[:, 0, :].tolist() for c in cs if len(c) >= 3]
    o["regions_path"] = str(out / "REGIONS.json")
    save(
        out / "REGIONS.json",
        dict(index=o["candidate_region_index"], contours=contours, width=w, height=h),
    )
    save(out / "observations.json", o)
    return o


@preserve_autocast
def run(
    observations, ledger, prior_temporal, face_directory, runtime, body_encoder, output
):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    o = copy.deepcopy(observations)
    infer = SemanticFrames(o["video"], runtime, out / "semantic_frames")
    bg = apply_background(o, ledger)
    furniture = apply_furniture(o, infer, ledger)
    export(o, out / "background")
    save(out / "BACKGROUND.json", dict(background=bg, furniture=furniture))
    faces_dir = Path(face_directory)
    meta = read(faces_dir / "meta.json")
    with np.load(faces_dir / "identity.npz") as z:
        faces = z["frames"].copy()
    (o, face_conflicts) = conflict.split_face_conflicts(o, ledger, faces)
    save(out / "FACE_CONFLICTS.json", face_conflicts)
    (o, body_conflicts) = conflict.split_body_conflicts(o, ledger, face_conflicts["crossshot"])
    save(out / "BODY_CONFLICTS.json", body_conflicts)
    (o, head_alias) = conflict.independent_head_alias(o, ledger)
    save(out / "HEAD_ALIAS.json", head_alias)
    export(o, out / "head_alias")
    probes = poster.scene_probe(o, infer)
    save(out / "SCENE_PROBE.json", probes)
    seeds = [
        r
        for r in probes
        if r["prompt"] == "poster"
        and r["score"] >= 0.5
        and (r["coverage"] >= 0.98)
        and (r["area_ratio"] >= 3)
    ]
    tracked = None
    if seeds:
        poster.track_poster(o, runtime, out / "poster_track")
        tracked = out / "poster_track"
    (o, gap_flow) = poster.gap_flow_aliases(o, ledger)
    save(out / "GAP_FLOW.json", gap_flow)
    o = poster.install(o, gap_flow["changes"], tracked, out / "poster_owned")
    export(o, out / "poster_owned")
    before_shots = copy.deepcopy(o)
    if any((r["accepted"] for r in ledger["shot_boundary_evidence"])):
        (rows, vectors, unavailable) = shot.shot_features(o, ledger, body_encoder)
    else:
        (rows, vectors, unavailable) = ([], np.empty((0, 768), np.float32), [])
    save(out / "SHOT_FEATURE_ROWS.json", rows)
    np.savez_compressed(out / "SHOT_VECTORS.npz", vectors=vectors)
    save(out / "UNAVAILABLE_SHOT_REGIONS.json", unavailable)
    scanned = shot.scan(o, ledger, prior_temporal, meta, faces, rows, vectors)
    save(out / "SHOT_CONFLICTS.json", scanned)
    (o, relinked) = shot.relink(o, scanned)
    save(out / "SHOT_RELINK.json", relinked)
    (o, repaired) = shot.repair_contiguous_fragments(
        o, ledger, prior_temporal, meta, faces
    )
    save(out / "FRAGMENT_REPAIR.json", repaired)
    colors = shot.color_evidence(o, ledger, before_shots, rows, vectors)
    save(out / "COLOR_EVIDENCE.json", colors)
    window = flow_window.evidence(o, ledger, colors["tests"])
    save(out / "FLOW_WINDOW.json", window)
    (o, merges) = flow_window.merge(o, window)
    save(out / "MERGE_PROOF.json", merges)
    export(o, out / "final")
    save(
        out / "COMPLETE.json",
        dict(
            state="complete",
            count=o["person_count"],
            reference_used=False,
            labels_used=False,
        ),
    )
    return o


MIN_CONT_ADJ = 0.6
MIN_CONT_SEQ = 0.5
MAX_MOTION_SEQ = 0.2
MAX_GAP_SEQ = 40
FACE_VETO = 0.3
FACE_STRONG = 0.45
MARGIN = 0.03
SPLIT_COLOUR = 0.3
SPLIT_DINO_MAX = 0.82
SPLIT_WITHIN = 0.8
SPLIT_FACE_MAX = 0.3
SPLIT_MOTION_MAX = 0.35
SPLIT_MIN_OBS = 2
SPLIT_WINDOW = 3
SPLIT_SPAN = 20
MAX_SPLITS_PER_PERSON = 2
SPLIT_SINGLETON = True
SINGLE_GAP = 2
SINGLE_COLOUR = 0.45
SINGLE_DINO = 0.7
SINGLE_FILL = 0.3
SINGLE_IOU = 0.5
SINGLE_NZ = 0.5


def bh(p, q):
    return float(np.sum(np.sqrt(np.maximum(p, 0) * np.maximum(q, 0))))


def hist_parts(h):
    n = h.size // 3
    return (h[:n], h[n : 2 * n], h[2 * n :])


def colour_dist(a, b):
    ds = []
    for p, q in zip(hist_parts(a), hist_parts(b)):
        if p.sum() > 0.5 and q.sum() > 0.5:
            ds.append(1.0 - bh(p, q))
    return float(np.mean(ds)) if ds else None


def containment(a, b):
    (ix1, iy1) = (max(a[0], b[0]), max(a[1], b[1]))
    (ix2, iy2) = (min(a[2], b[2]), min(a[3], b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def motion_residual(left_obs, right_obs):
    if len(left_obs) < 2 or not right_obs:
        return None
    joints = (0, 1, 2, 5, 6, 11, 12)

    def kp(o):
        k = np.asarray(o["keypoints"], dtype=float)
        vis = (k[:, 2] >= 0.3) & (k[:, :2] > 0).all(axis=1)
        return (k, vis)

    lk = [kp(o) for o in left_obs]
    valid = [j for j in joints if all((v[1][j] for v in lk))]
    if not valid:
        return None
    tf = [o["frame"] for o in left_obs]
    target = right_obs[0]["frame"]
    (pred, obs) = ([], [])
    for j in valid:
        xs = np.asarray(tf, dtype=float)
        Y = np.asarray([k[0][j, :2] for k in lk], dtype=float)
        A = np.column_stack([xs, np.ones(len(xs))])
        coef = np.linalg.lstsq(A, Y, rcond=None)[0]
        p = np.array([target, 1.0]) @ coef
        (kr, visr) = kp(right_obs[0])
        if not visr[j]:
            continue
        pred.append(p)
        obs.append(kr[j, :2])
    if not pred:
        return None
    heights = [o["box"][3] - o["box"][1] for o in left_obs + right_obs]
    height = max(1.0, float(np.median(heights)))
    resid = np.linalg.norm(np.asarray(pred) - np.asarray(obs), axis=1) / height
    return float(np.median(resid))


class Case:

    def __init__(self, feature_dir, cuts, shape):
        d = Path(feature_dir)
        self.case_id = "current"
        self.shape = shape
        self.split_evidence = None
        self.meta = json.loads((d / "meta.json").read_text())
        with np.load(d / "appearance.npz", allow_pickle=False) as z:
            self.dino = z["dino"].astype(np.float64)
            self.colour = z["colour"].astype(np.float64)
            self.faces = z["faces"].astype(np.float64)
        self.obs = self.meta["observations"]
        self.cuts = sorted(map(int, cuts))
        self.shared = collections.defaultdict(set)
        for o in self.obs:
            m = o.get("mask")
            if m and (not o.get("missing_ledger")):
                self.shared[o["frame"], m["direction"], m["mask_id"]].add(
                    o["person_id"]
                )
        self.face_by_obs = collections.defaultdict(list)
        self.by_person = collections.defaultdict(list)
        for i, o in enumerate(self.obs):
            if not o.get("missing_ledger") and self.usable(i):
                self.by_person[o["person_id"]].append(i)
        for pid in self.by_person:
            self.by_person[pid].sort(key=lambda i: self.obs[i]["frame"])
        self.meta_person = {p["person_id"]: p for p in self.meta["persons"]}

    def usable(self, i):
        o = self.obs[i]
        m = o.get("mask")
        if m is None:
            return False
        bb = m.get("bbox")
        if bb:
            w = bb[2] - bb[0] + 1
            h = bb[3] - bb[1] + 1
            if w < 32 or h < 64 or m.get("nz", 0) < 1200:
                return False
        if len(self.shared[o["frame"], m["direction"], m["mask_id"]]) > 1:
            return False
        return True

    def shot(self, f):
        return int(np.searchsorted(self.cuts, int(f), side="right"))

    def cue(self, ia, ib):
        la = sorted(ia, key=lambda i: self.obs[i]["frame"])
        lb = sorted(ib, key=lambda i: self.obs[i]["frame"])
        dino = float(np.median(np.einsum("ik,jk->ij", self.dino[la], self.dino[lb])))
        col = colour_dist(self.colour[la].mean(0), self.colour[lb].mean(0))
        fa = [e for i in la for e in self.face_by_obs.get(i, [])]
        fb = [e for i in lb for e in self.face_by_obs.get(i, [])]
        face = (
            float(np.median(np.einsum("ik,jk->ij", np.asarray(fa), np.asarray(fb))))
            if fa and fb
            else None
        )
        return (dino, col, face)

    def within(self, idx):
        if len(idx) < 2:
            return 1.0
        v = self.dino[idx]
        return float(np.median(np.einsum("ik,jk->ij", v, v)))

    def faces_mid(self, idx):
        e = [e for i in idx for e in self.face_by_obs.get(i, [])]
        if len(e) < 2:
            return None
        a = np.asarray(e)
        return float(np.median(np.einsum("ik,jk->ij", a, a)))

    def border_median(self, idx):
        (H, W) = self.shape
        counts = []
        for i in idx:
            (x1, y1, x2, y2) = self.obs[i]["box"]
            counts.append(
                int(x1 <= 2) + int(y1 <= 2) + int(x2 >= W - 3) + int(y2 >= H - 3)
            )
        counts.sort()
        return counts[len(counts) // 2] if counts else 0


def mask_complete(case, one, peers):
    o = case.obs[one[0]]
    m = o.get("mask") or {}
    mb = m.get("bbox")
    bb = o["box"]
    nz = float(m.get("nz", 0))
    if not mb or nz <= 0:
        return False
    w = max(1.0, mb[2] - mb[0] + 1)
    h = max(1.0, mb[3] - mb[1] + 1)
    fill = nz / (w * h)
    (ix1, iy1) = (max(bb[0], mb[0]), max(bb[1], mb[1]))
    (ix2, iy2) = (min(bb[2], mb[2]), min(bb[3], mb[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    uni = (bb[2] - bb[0]) * (bb[3] - bb[1]) + w * h - inter
    iou = inter / uni if uni > 0 else 0.0
    peer = [
        float(case.obs[i]["mask"].get("nz", 0))
        for i in peers
        if i != one[0] and case.obs[i].get("mask")
    ]
    med = float(np.median(peer)) if peer else 0.0
    return (
        fill >= SINGLE_FILL
        and iou >= SINGLE_IOU
        and (med <= 0 or nz >= SINGLE_NZ * med)
    )


def boundary_rows(case, pid):
    idx = case.by_person.get(pid, [])
    rows = []
    for j in range(1, len(idx)):
        (left_all, right_all) = (idx[:j], idx[j:])
        (fb, fa) = (case.obs[idx[j - 1]]["frame"], case.obs[idx[j]]["frame"])
        left = [i for i in left_all if fb - SPLIT_SPAN <= case.obs[i]["frame"] <= fb][
            -SPLIT_WINDOW:
        ]
        right = [i for i in right_all if fa <= case.obs[i]["frame"] <= fa + SPLIT_SPAN][
            :SPLIT_WINDOW
        ]
        singleton = None
        if len(left) < SPLIT_MIN_OBS or len(right) < SPLIT_MIN_OBS:
            if not SPLIT_SINGLETON:
                continue
            (n_l, n_r) = (len(left), len(right))
            if (
                min(n_l, n_r) == 1
                and max(n_l, n_r) >= SPLIT_MIN_OBS
                and (fa - fb - 1 >= SINGLE_GAP)
            ):
                singleton = "left" if n_l == 1 else "right"
            else:
                continue
        (dino, col, face) = case.cue(left, right)
        if singleton is not None:
            (one, peers) = (left, idx) if singleton == "left" else (right, idx)
            if (
                col is None
                or dino is None
                or col < SINGLE_COLOUR
                or (dino > SINGLE_DINO)
                or (not mask_complete(case, one, peers))
            ):
                continue
        crossed = any((fb < c <= fa for c in case.cuts))
        rows.append(
            dict(
                person_id=pid,
                before=int(fb),
                after=int(fa),
                gap=int(fa - fb - 1),
                crossed_cut=bool(crossed),
                dino=dino,
                colour=col,
                face=face,
                within_left=case.within(left),
                within_right=case.within(right),
                motion=motion_residual(
                    [case.obs[i] for i in left], [case.obs[j] for j in right]
                ),
                n_left=len(left),
                n_right=len(right),
                singleton=singleton,
                left_idx=left,
                right_idx=right,
                clip_left=case.border_median(left),
                clip_right=case.border_median(right),
            )
        )
    return rows


def split_ok(row):
    if row["colour"] is None or row["dino"] is None:
        return False
    decisive = row["colour"] >= 0.45 and row["dino"] <= 0.7
    return bool(
        row["colour"] >= SPLIT_COLOUR
        and row["dino"] <= SPLIT_DINO_MAX
        and (row["within_left"] >= SPLIT_WITHIN)
        and (row["within_right"] >= SPLIT_WITHIN)
        and (row["face"] is None or row["face"] < SPLIT_FACE_MAX)
        and (row["clip_left"] < 2)
        and (row["clip_right"] < 2)
        and (
            row["crossed_cut"]
            or row["motion"] is None
            or decisive
            or (row["motion"] <= SPLIT_MOTION_MAX)
        )
    )


def segment_person(case, pid):
    (segs, _) = segment_person_full(case, pid)
    return segs


def segment_person_full(case, pid):
    idx = case.by_person.get(pid, [])
    if len(idx) < 2 * SPLIT_MIN_OBS:
        return ([idx] if idx else [], [])
    rows = boundary_rows(case, pid)
    accepted = [r for r in rows if split_ok(r)]
    if case.split_evidence is not None:
        accepted = [
            r
            for r in accepted
            if r.get("singleton") or case.split_evidence.get((pid, r["before"]), False)
        ]
    if not accepted:
        return ([idx], [])
    accepted.sort(key=lambda r: -r["colour"])
    (chosen, budget) = ([], MAX_SPLITS_PER_PERSON)
    for r in accepted:
        if budget <= 0:
            break
        if any((abs(r["before"] - c["before"]) < 4 for c in chosen)):
            continue
        pts = sorted([r["before"]] + [c["before"] for c in chosen])
        bounds = [-1] + pts + [10**9]
        sizes = [
            sum((1 for i in idx if lo < case.obs[i]["frame"] <= hi))
            for (lo, hi) in zip(bounds, bounds[1:])
        ]
        if min(sizes) < SPLIT_MIN_OBS and (
            not (r.get("singleton") and min(sizes) >= 1)
        ):
            continue
        chosen.append(r)
        budget -= 1
    if not chosen:
        return ([idx], [])
    chosen.sort(key=lambda r: r["before"])
    (segs, start) = ([], 0)
    for c in chosen:
        segs.append([i for i in idx if start <= case.obs[i]["frame"] <= c["before"]])
        start = c["before"] + 1
    segs.append([i for i in idx if case.obs[i]["frame"] >= start])
    return ([s for s in segs if s], chosen)


def segments(case):
    out = []
    for p in case.meta["persons"]:
        pid = p["person_id"]
        parts = segment_person(case, pid)
        for k, idx in enumerate(parts):
            if not idx:
                continue
            out.append(
                dict(
                    node=f"{pid}.{k}",
                    pid=pid,
                    part=k,
                    vs=idx,
                    frames=[int(case.obs[i]["frame"]) for i in idx],
                )
            )
    return out


def split_events(case):
    ev = []
    for p in case.meta["persons"]:
        (_, chosen) = segment_person_full(case, p["person_id"])
        for r in chosen:
            ev.append(
                {k: v for (k, v) in r.items() if k not in ("left_idx", "right_idx")}
            )
    return ev


def adjacent_pairs(case, A, B):
    pairs = []
    fb = np.asarray(B["frames"])
    for ia, f in zip(A["vs"], A["frames"]):
        j = int(np.argmin(np.abs(fb - f)))
        if abs(int(fb[j]) - f) <= 3:
            pairs.append((ia, B["vs"][j], abs(int(fb[j]) - f)))
    return pairs


def pair_evidence(case, A, B):
    if set(A["frames"]) & set(B["frames"]):
        return None
    pairs = adjacent_pairs(case, A, B)
    if pairs:
        mode = "adjacent"
        la = [i for (i, _, _) in pairs]
        lb = [j for (_, j, _) in pairs]
        cont = float(
            np.median(
                [
                    containment(case.obs[i]["box"], case.obs[j]["box"])
                    for (i, j, _) in pairs
                ]
            )
        )
        (gap, motion) = (0, None)
        adj = float(np.median([x[2] for x in pairs]))
    else:
        (first, second) = (A, B) if max(A["frames"]) <= max(B["frames"]) else (B, A)
        gap = min(second["frames"]) - max(first["frames"]) - 1
        if gap < 0 or gap > MAX_GAP_SEQ:
            return None
        if case.shot(max(first["frames"])) != case.shot(min(second["frames"])):
            return None
        la = sorted(first["vs"], key=lambda i: case.obs[i]["frame"])[-3:]
        lb = sorted(second["vs"], key=lambda i: case.obs[i]["frame"])[:3]
        cont = float(
            np.median(
                [
                    containment(case.obs[i]["box"], case.obs[j]["box"])
                    for i in la
                    for j in lb
                ]
            )
        )
        lo = [case.obs[i] for i in sorted(la, key=lambda i: case.obs[i]["frame"])]
        ro = [case.obs[j] for j in sorted(lb, key=lambda j: case.obs[j]["frame"])]
        motion = motion_residual(lo, ro)
        mode = "sequential"
        adj = float(gap + 1)
    (dino, col, face) = case.cue(la, lb)
    nmin = min(len(A["vs"]), len(B["vs"]))
    if nmin < 1 or (nmin == 1 and (not (mode == "adjacent" and cont >= 0.8))):
        return None
    return dict(
        a=A["node"],
        b=B["node"],
        mode=mode,
        adj=adj,
        gap=gap,
        cont=cont,
        motion=motion,
        dino=dino,
        colour=col,
        face=face,
        dino_within_a=case.within(A["vs"]),
        dino_within_b=case.within(B["vs"]),
        n_a=len(A["vs"]),
        n_b=len(B["vs"]),
        span_a=[min(A["frames"]), max(A["frames"])],
        span_b=[min(B["frames"]), max(B["frames"])],
    )


def appearance_ok(c):
    if c["dino"] is None or c["dino"] < 0.8:
        return (False, "fixed_body_threshold")
    if c["face"] is not None and c["face"] < FACE_VETO:
        return (False, "face_veto")
    (col, dino) = (c["colour"], c["dino"])
    if col is None or dino is None:
        return (False, "no_cue")
    if c["face"] is not None and c["face"] >= FACE_STRONG:
        if col <= 0.22 and dino >= 0.35:
            return (True, "face_strong")
    if col <= 0.1 and dino >= 0.45:
        return (True, "colour_dino")
    if col <= 0.15 and dino >= 0.6:
        return (True, "colour_dino_hi")
    if col <= 0.2 and dino >= 0.75:
        return (True, "dino_hi")
    return (False, "weak_appearance")


def spatial_ok(c):
    if c["mode"] == "adjacent":
        return (c["cont"] >= MIN_CONT_ADJ, "adjacent")
    if c["cont"] >= MIN_CONT_SEQ:
        return (True, "boundary_containment")
    if c["motion"] is not None and c["motion"] <= MAX_MOTION_SEQ:
        return (True, "motion_continuity")
    return (False, "no_spatial_continuity")


def score(c):
    s = c["dino"] + 1.5 * (0.18 - (c["colour"] or 1.0)) + 0.2 * c["cont"]
    if c["face"] is not None and c["face"] >= FACE_STRONG:
        s += 0.3
    if c["motion"] is not None:
        s -= 0.5 * max(0.0, c["motion"] - 0.2)
    return float(s)


def accepted_pairs(case, nodes):
    by_node = {n["node"]: n for n in nodes}
    order = sorted(by_node, key=lambda k: tuple((int(x) for x in k.split("."))))
    accepted = []
    for a, b in itertools.combinations(order, 2):
        c = pair_evidence(case, by_node[a], by_node[b])
        if c is None:
            continue
        (app, why_app) = appearance_ok(c)
        (spa, why_spa) = spatial_ok(c)
        c["appearance"] = why_app
        c["spatial"] = why_spa
        c["score"] = score(c)
        if app and spa:
            accepted.append(c)
    return accepted


def select_frozen(accepted):
    best = {}
    for c in accepted:
        for pid, key in ((c["a"], "b"), (c["b"], "a")):
            cur = best.get(pid)
            if cur is None or c["score"] > cur["score"]:
                best[pid] = c
    picked = []
    for c in sorted(accepted, key=lambda c: -c["score"]):
        if best[c["a"]] is not c or best[c["b"]] is not c:
            continue
        for pid, other in ((c["a"], c["b"]), (c["b"], c["a"])):
            rivals = [
                x
                for x in accepted
                if pid in (x["a"], x["b"]) and other not in (x["a"], x["b"])
            ]
            if rivals and max((x["score"] for x in rivals)) > c["score"] - MARGIN:
                c["margin_fail"] = pid
                break
        else:
            picked.append(c)
    (used, merges) = (set(), [])
    for c in sorted(picked, key=lambda c: -c["score"]):
        if c["a"] in used or c["b"] in used:
            continue
        used.update((c["a"], c["b"]))
        merges.append(c)
    return merges


def _components(accepted):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    adj = collections.defaultdict(set)
    for c in accepted:
        union(c["a"], c["b"])
        adj[c["a"]].add(c["b"])
        adj[c["b"]].add(c["a"])
    comps = collections.defaultdict(list)
    for n in list(parent):
        comps[find(n)].append(n)
    return (list(comps.values()), adj)


def select_star(accepted):
    (comps, adj) = _components(accepted)
    (merges, used) = ([], set())
    for comp in sorted(comps, key=len, reverse=True):
        if len(comp) < 2:
            continue
        hub = next((n for n in comp if len(adj[n] & set(comp)) == len(comp) - 1), None)
        if hub is None:
            continue
        if any((n in used for n in comp)):
            continue
        used.update(comp)
        for n in comp:
            if n != hub:
                c = next((x for x in accepted if {x["a"], x["b"]} == {n, hub}))
                merges.append(c)
    return merges


def select_complete(accepted):
    nodes = sorted({c["a"] for c in accepted} | {c["b"] for c in accepted})
    edges = {}
    for c in accepted:
        edges[frozenset((c["a"], c["b"]))] = c
    clusters = {n: {n} for n in nodes}

    def cross_ok(A, B):
        for x in A:
            for y in B:
                if frozenset((x, y)) not in edges:
                    return None
        return max((edges[frozenset((x, y))]["score"] for x in A for y in B))

    merges = []
    while True:
        best = None
        keys = list(clusters)
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                s = cross_ok(clusters[a], clusters[b])
                if s is not None and (best is None or s > best[0]):
                    best = (s, a, b)
        if best is None:
            break
        (_, a, b) = best
        clusters[a] |= clusters[b]
        del clusters[b]
    for root, members in clusters.items():
        members = sorted(members)
        for n in members[1:]:
            c = edges.get(frozenset((members[0], n)))
            if c is not None:
                merges.append(c)
    return merges


SELECTORS = {"frozen": select_frozen, "star": select_star, "complete": select_complete}
from evaluation import read
from evaluation import save
from evaluation.detection.segmentation import SemanticFrames
from evaluation.detection.foreground import apply_background
from evaluation.detection.foreground import apply_furniture
from evaluation.detection import crossshot as conflict
from evaluation.detection import context as poster
from evaluation.detection import crossshot as shot
from evaluation.detection import continuity as flow_window
