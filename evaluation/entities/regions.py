from collections import Counter
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import copy
import hashlib
import json
import numpy as np
import re


def mask_tracks(observations, evidence_dir):
    folder = Path(evidence_dir)
    tracks = []
    last = {}
    for f in sorted((int(p.name.split("_")[0]) for p in folder.glob("*_person.npz"))):
        z = np.load(folder / f"{f}_person.npz")
        mm = np.unpackbits(z["packed"], axis=-1)[..., : int(z["shape"][-1])].astype(
            bool
        )
        items = []
        for i, m in enumerate(mm):
            (y, x) = np.where(m)
            if not len(x):
                continue
            items.append(
                dict(
                    mask=i,
                    box=[
                        int(x.min()),
                        int(y.min()),
                        int(x.max() + 1),
                        int(y.max() + 1),
                    ],
                    area=int(m.sum()),
                    small=m[::8, ::8],
                )
            )
        active = [t for t in tracks if f - t["last"] <= 12]
        cost = np.ones((len(active), len(items))) * 10000.0
        for ai, t in enumerate(active):
            a = last[t["id"]]
            for bi, b in enumerate(items):
                i = (a & b["small"]).sum()
                u = (a | b["small"]).sum()
                iou = i / max(1, u)
                if iou >= 0.2:
                    cost[ai, bi] = 1 - iou
        used = set()
        if cost.size:
            (ii, jj) = linear_sum_assignment(cost)
            for a, b in zip(ii, jj):
                if cost[a, b] >= 1000.0:
                    continue
                t = active[a]
                q = items[b]
                t["last"] = f
                t["frames"][str(f)] = {x: q[x] for x in ["mask", "box", "area"]}
                last[t["id"]] = q["small"]
                used.add(b)
        for j, q in enumerate(items):
            if j in used:
                continue
            t = dict(
                id=len(tracks),
                first=f,
                last=f,
                frames={str(f): {x: q[x] for x in ["mask", "box", "area"]}},
            )
            tracks.append(t)
            last[t["id"]] = q["small"]
    o = observations
    for t in tracks:
        votes = {}
        for p in o["persons"]:
            scores = []
            for sf, q in t["frames"].items():
                b = p["frames"].get(sf)
                if not b:
                    continue
                a = q["box"]
                i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                    0, min(a[3], b[3]) - max(a[1], b[1])
                )
                aa = (a[2] - a[0]) * (a[3] - a[1])
                bb = (b[2] - b[0]) * (b[3] - b[1])
                scores.append(i / max(1, min(aa, bb)))
            if scores:
                votes[p["person_id"]] = [len(scores), round(float(np.mean(scores)), 3)]
        t["source_overlap"] = votes
    return tracks


def canonical_tracks(observations, tracks, semantic, evidence_dir):
    ts = copy.deepcopy(tracks)
    sem = semantic
    sf = {str(f["frame"]): f for f in sem["frames"]}
    o = observations
    cache = {}
    for f in sf:
        z = np.load(Path(evidence_dir) / (f + "_person.npz"))
        a = np.unpackbits(z["packed"], axis=-1)[..., : int(z["shape"][-1])].astype(bool)
        z = np.load(Path(evidence_dir) / (f + "_head.npz"))
        b = np.unpackbits(z["packed"], axis=-1)[..., : int(z["shape"][-1])].astype(bool)
        cache[f] = [[float((x & y).sum() / max(1, y.sum())) for y in b] for x in a]
    for t in ts:
        heads = []
        for f, q in t["frames"].items():
            b = q["box"]
            hh = []
            for h in sf[f]["parts"]["head"]:
                a = h["box"]
                inter = regions_area(
                    [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
                )
                if cache[f][q["mask"]][h["mask"]] > 0.7:
                    hh.append(h["mask"])
            if len(hh) == 1:
                heads.append(int(f))
        t["head_frames"] = heads
    valid = [t for t in ts if len(t["frames"]) >= 20 and len(t["head_frames"]) >= 3]
    ps = o["persons"]
    scores = np.zeros((len(valid), len(ps)))
    for i, t in enumerate(valid):
        for j, p in enumerate(ps):
            vv = [
                regions_iou(q["box"], p["frames"][f])
                for (f, q) in t["frames"].items()
                if f in p["frames"]
            ]
            scores[i, j] = np.mean(vv) if vv else 0
    ids = {}
    for i, j in zip(*linear_sum_assignment(-scores)):
        ids[valid[i]["id"]] = ps[j]["person_id"]
    return dict(
        tracks=ts,
        valid=[t["id"] for t in valid],
        mapping=ids,
        scores=scores.tolist(),
        source_pids=[p["person_id"] for p in ps],
    )


def head_links(tracks, semantic, evidence_dir):
    ts = tracks
    sem = semantic
    heads = []
    owner = {}
    proof = {}
    for fr in sorted(sem["frames"], key=lambda r: r["frame"]):
        f = fr["frame"]
        hh = fr["parts"]["head"]
        active = [h for h in heads if f - h["last"] <= 3]
        cost = np.full((len(active), len(hh)), 10000.0)
        used = set()
        for i, h in enumerate(active):
            for j, q in enumerate(hh):
                v = regions_iou(h["box"], q["box"])
                if v > 0.3:
                    cost[i, j] = 1 - v
        if cost.size:
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] >= 1000.0:
                    continue
                h = active[i]
                h.update(last=f, box=hh[j]["box"])
                h["frames"].append(f)
                owner[f, hh[j]["mask"]] = h["id"]
                used.add(j)
        for j, q in enumerate(hh):
            if j not in used:
                h = dict(id=len(heads), last=f, box=q["box"], frames=[f])
                heads.append(h)
                owner[f, q["mask"]] = h["id"]

        def load(kind):
            z = np.load(Path(evidence_dir) / f"{f}_{kind}.npz")
            return np.unpackbits(z["packed"], axis=-1)[
                ..., : int(z["shape"][-1])
            ].astype(bool)

        (pm, hm) = (load("person"), load("head"))
        for t in ts:
            q = t["frames"].get(str(f))
            if not q:
                continue
            matches = [
                owner[f, h["mask"]]
                for h in hh
                if (pm[q["mask"]] & hm[h["mask"]]).sum() / max(1, hm[h["mask"]].sum())
                > 0.7
            ]
            if len(matches) == 1:
                proof.setdefault(t["id"], []).append(dict(frame=f, head=matches[0]))
    return dict(heads=heads, proof={str(k): v for (k, v) in proof.items()})


class NoStableTracks(ValueError):
    pass


from evaluation.ops import box_area as regions_area


def regions_iou(a, b):
    n = regions_area(
        [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    )
    return n / max(1, regions_area(a) + regions_area(b) - n)


def refine(o, canonical, headlinks, evidence_dir, dest):
    ts = copy.deepcopy(canonical["tracks"])
    proof = headlinks["proof"]
    heads = {h["id"]: h for h in headlinks["heads"]}
    parent = {t["id"]: t["id"] for t in ts}
    events = []

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(ts):
        for b in ts[i + 1 :]:
            if set(a["frames"]) & set(b["frames"]):
                continue
            (x, y) = sorted([a, b], key=lambda t: t["first"])
            gap = y["first"] - x["last"]
            if not 0 < gap <= 12:
                continue
            aa = Counter(
                (
                    z["head"]
                    for z in proof.get(str(x["id"]), [])
                    if z["frame"] >= x["last"] - 12
                )
            )
            bb = Counter(
                (
                    z["head"]
                    for z in proof.get(str(y["id"]), [])
                    if z["frame"] <= y["first"] + 12
                )
            )
            common = [
                h
                for h in set(aa) & set(bb)
                if aa[h] >= 3
                and bb[h] >= 3
                and (set(range(x["last"], y["first"] + 1)) <= set(heads[h]["frames"]))
            ]
            if len(common) == 1:
                (ra, rb) = (root(a["id"]), root(b["id"]))
                ga = [t for t in ts if root(t["id"]) == ra]
                gb = [t for t in ts if root(t["id"]) == rb]
                if any((set(u["frames"]) & set(v["frames"]) for u in ga for v in gb)):
                    continue
                parent[rb] = ra
                events.append(
                    dict(
                        type="continuous_head_bridge",
                        tracks=[a["id"], b["id"]],
                        head=common[0],
                        gap=gap,
                    )
                )
    groups = {}
    for t in ts:
        g = groups.setdefault(
            root(t["id"]), dict(id=root(t["id"]), members=[], frames={}, head_frames=[])
        )
        g["members"].append(t["id"])
        g["frames"].update(t["frames"])
        g["head_frames"] += t.get("head_frames", [])
    valid = [
        t
        for t in groups.values()
        if len(t["frames"]) >= 20 and len(t["head_frames"]) >= 3
    ]
    ps = o["persons"]
    scores = np.zeros((len(valid), len(ps)))
    for i, t in enumerate(valid):
        for j, p in enumerate(ps):
            vv = [
                regions_iou(q["box"], p["frames"][f])
                for (f, q) in t["frames"].items()
                if f in p["frames"]
            ]
            scores[i, j] = np.mean(vv) if vv else 0
    matches = list(zip(*linear_sum_assignment(-scores)))
    if not valid:
        raise NoStableTracks("No stable canonical tracks: preserve input and diagnose")
    if len(matches) != len(valid) or any((scores[i, j] < 0.65 for (i, j) in matches)):
        raise ValueError("Unanchored canonical track: preserve input")
    out = copy.deepcopy(o)
    out.setdefault("final_archive", []).extend(copy.deepcopy(ps))
    out["persons"] = []
    index = {}
    masks = []
    cache = {}
    mapping = {}
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    bundle = dest / "canonical_regions.npz"
    for i, j in matches:
        (t, p) = (valid[i], copy.deepcopy(ps[j]))
        pid = p["person_id"]
        mapping[t["id"]] = pid
        p["frames"] = {}
        p["role"] = "main"
        p["region_kind"] = "final_sam31_continuous_regions"
        p["canonical_track_members"] = t["members"]
        for field in ["frame_sources", "observation_ids", "region_keys"]:
            p.pop(field, None)
        for f, q in sorted(t["frames"].items(), key=lambda x: int(x[0])):
            if f not in cache:
                z = np.load(Path(evidence_dir) / f"{f}_person.npz")
                cache[f] = np.unpackbits(z["packed"], axis=-1)[
                    ..., : int(z["shape"][-1])
                ].astype(bool)
            m = cache[f][q["mask"]]
            (yy, xx) = np.where(m)
            assert len(xx) > 0
            b = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            p["frames"][f] = b
            index[f"{pid}/{f}"] = dict(
                row=len(masks),
                box=b,
                source_key=f"sam31/{f}/{q['mask']}",
                disputed_pixels=0,
            )
            masks.append(np.packbits(m, axis=-1))
        out["persons"].append(p)
    np.savez_compressed(bundle, packed=np.array(masks), shape=[len(masks), *m.shape])
    out["candidate_region_bundle"] = str(bundle)
    out["candidate_region_index"] = index
    out["person_count"] = len(valid)
    out["all_person_count"] = len(valid)
    out["algorithm_version"] = "final_regions_canonical"
    out["candidate_only_not_formal_metrics"] = True
    out["final_unresolved_fragments"] = [t for t in groups.values() if t not in valid]
    out.setdefault("final_actions", []).append(
        dict(
            type="canonical_region_ownership",
            mapping=mapping,
            head_bridges=events,
            anchor_scores=[float(scores[i, j]) for (i, j) in matches],
            discarded_data="none; original observations archived; short fragments retained separately",
        )
    )
    return out


def restore(observations, accept, evidence, evidence_dir, output):
    o = copy.deepcopy(observations)
    (actions, masks) = ([], [])
    bundle = Path(output) / "restored_regions.npz"
    if accept and bundle.exists():
        raise FileExistsError(
            "Preserve existing restored regions; choose a new directory"
        )
    active = {p["person_id"] for p in o["persons"] if p.get("role", "main") == "main"}
    archive = {p["person_id"]: p for p in o.get("before_mixed_region_archive", [])}
    restored = set()
    for candidate in accept:
        pid = candidate["pid"]
        if pid in active or pid in restored:
            raise ValueError("Restoration would duplicate an active person")
        p = copy.deepcopy(archive[pid])
        targets = evidence["targets"]
        times = set(
            map(int, targets[str(pid)] if str(pid) in targets else targets[pid])
        )
        if not times:
            raise ValueError("Restoration requires target frames")
        entries = []
        for frame in evidence["frames"]:
            f = frame["frame"]
            if f not in times:
                continue
            heads = [
                h
                for h in frame["parts"]["head"]
                if next((s["inside"] for s in h["supports"] if s["pid"] == pid), 0)
                >= 0.8
                and max(
                    [s["inside"] for s in h["supports"] if s["pid"] in active] + [0]
                )
                < 0.3
            ]
            if len(heads) != 1:
                raise ValueError((f, "ambiguous head"))

            def load(kind):
                with np.load(
                    Path(evidence_dir) / f"{f}_{kind}.npz", allow_pickle=False
                ) as z:
                    return np.unpackbits(z["packed"], axis=-1)[
                        ..., : int(z["shape"][-1])
                    ].astype(bool)

            hm = load("head")[heads[0]["mask"]]
            pm = load("person")
            choices = []
            for region in frame["parts"]["person"]:
                inside = next(
                    (s["inside"] for s in region["supports"] if s["pid"] == pid), 0
                )
                head_coverage = (pm[region["mask"]] & hm).sum() / max(1, hm.sum())
                if inside >= 0.7 and head_coverage >= 0.7:
                    choices.append((head_coverage * inside, region))
            if not choices:
                raise ValueError((f, "no independent person mask"))
            region = max(choices, key=lambda x: x[0])[1]
            entries.append((f, region["box"]))
            o["candidate_region_index"][f"{pid}/{f}"] = dict(
                row=len(masks),
                box=region["box"],
                extra_bundle=str(bundle),
                source_key=f"{pid}/{f}",
            )
            masks.append(pm[region["mask"]])
        if {f for (f, _) in entries} != times or len(entries) != len(times):
            raise ValueError(
                "Restoration evidence has missing or duplicate target frames"
            )
        p["role"] = "main"
        p["frames"] = {str(f): box for (f, box) in entries}
        p["region_kind"] = "final_sam31_independent_head"
        o["persons"] = [
            person for person in o["persons"] if person["person_id"] != pid
        ] + [p]
        restored.add(pid)
        active.add(pid)
        actions.append(
            dict(
                type="restore_independent_head_person",
                pid=pid,
                frames=len(entries),
                evidence=candidate,
            )
        )
    if masks:
        bundle.parent.mkdir(parents=True, exist_ok=True)
        array = np.asarray(masks)
        np.savez_compressed(
            bundle, packed=np.packbits(array, axis=-1), shape=array.shape
        )
    o["person_count"] = sum((p.get("role", "main") == "main" for p in o["persons"]))
    o["algorithm_version"] = "final_regions_restored"
    o.setdefault("final_actions", []).extend(actions)
    return o


def recover(observations, tasks, sem, evidence_dir, output):
    o = copy.deepcopy(observations)
    ps = {p["person_id"]: p for p in o["persons"]}
    rows = []
    proof = []
    prev = {}
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    bundle = dest / "recovered_missing_regions.npz"
    for fr in sorted(sem["frames"], key=lambda x: x["frame"]):
        f = fr["frame"]
        z = np.load(Path(evidence_dir) / f"{f}_person.npz")
        mm = np.unpackbits(z["packed"], axis=-1)[..., : int(z["shape"][-1])].astype(
            bool
        )
        for spid, times in tasks.items():
            pid = int(spid)
            if f not in times:
                continue
            cand = [
                q
                for q in fr["parts"]["person"]
                if next((s["inside"] for s in q["supports"] if s["pid"] == pid), 0)
                > 0.8
            ]
            if len(cand) == 1:
                q = cand[0]
                score = None
            elif cand and pid in prev:
                rated = sorted(
                    [
                        (
                            (mm[q["mask"]] & prev[pid]).sum()
                            / max(1, (mm[q["mask"]] | prev[pid]).sum()),
                            q,
                        )
                        for q in cand
                    ],
                    key=lambda x: x[0],
                    reverse=True,
                )
                assert rated[0][0] > 0.2 and (
                    len(rated) == 1 or rated[0][0] - rated[1][0] > 0.1
                ), "Ambiguous missing region"
                (score, q) = rated[0]
            else:
                raise ValueError("No unique missing region")
            m = mm[q["mask"]]
            prev[pid] = m
            rows.append(m)
            ps[pid]["frames"][str(f)] = q["box"]
            o["candidate_region_index"][f"{pid}/{f}"] = dict(
                row=len(rows) - 1,
                box=q["box"],
                extra_bundle=str(bundle),
                source_key=f"sam31_missing/{f}/{q['mask']}",
            )
            proof.append(
                dict(
                    pid=pid,
                    frame=f,
                    mask=q["mask"],
                    continuity_iou=None if score is None else float(score),
                )
            )
    arr = np.array(rows)
    np.savez_compressed(bundle, packed=np.packbits(arr, axis=-1), shape=arr.shape)
    o.setdefault("final_actions", []).append(
        dict(type="recover_missing_region_index", proof=proof)
    )
    o["algorithm_version"] = "final-regions"
    return o


def _integer(value, name, minimum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _key_integer(value, name):
    if isinstance(value, str) and re.fullmatch("-?[0-9]+", value):
        return int(value)
    return _integer(value, name)


def _frame(value, frame_count):
    value = _key_integer(value, "frame")
    if not 0 <= value < frame_count:
        raise ValueError("Frame out of range")
    return value


def _path(value, base=None):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Expected a nonempty file path")
    path = Path(value)
    if not path.is_absolute():
        if base is None:
            raise ValueError("Relative candidate path: call validate_source first")
        path = base / path
    return path.resolve()


from evaluation import digest as _sha256


def _video(o, base, override):
    expected = o.get("video_sha256")
    if "video_sha256" in o:
        if not isinstance(expected, str) or not re.fullmatch(
            "[0-9a-fA-F]{64}", expected
        ):
            raise ValueError("Invalid video_sha256")
        expected = expected.lower()
    source = _path(o["video"], base) if "video" in o else None
    selected = _path(override, base) if override is not None else source
    if selected is None or not selected.is_file():
        raise ValueError(f"Video is not an actual file: {selected}")
    actual = _sha256(selected)
    if expected is not None and actual != expected:
        raise ValueError("video_sha256 mismatch")
    if source != selected:
        if source is not None and source.is_file():
            if _sha256(source) != actual:
                raise ValueError(
                    "Video override is not the same source (SHA256 mismatch)"
                )
        elif expected is None:
            raise ValueError("Video override requires source file or video_sha256")
    o["video"] = str(selected)
    o["video_sha256"] = actual


def _shape(value):
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise ValueError("Expected region shape [height, width]")
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise ValueError("Expected region shape [height, width]")
    return tuple((_integer(v, "shape dimension", 1) for v in value))


def _box(value, shape):
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise ValueError("Invalid bbox: expected four coordinates")
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 4:
        raise ValueError("Invalid bbox: expected four coordinates")
    if any(
        (
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, float, np.integer, np.floating))
            for v in value
        )
    ):
        raise ValueError("Invalid bbox coordinates")
    box = [v.item() if isinstance(v, np.generic) else v for v in value]
    if not all(np.isfinite(box)) or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
        raise ValueError("Invalid bbox geometry")
    if shape is not None and (box[2] > shape[1] or box[3] > shape[0]):
        raise ValueError("Bbox outside region shape")
    return box


def _header(o):
    if not isinstance(o, dict):
        raise ValueError("Observations must be an object")
    o["frame_count"] = _integer(o.get("frame_count"), "frame_count", 1)
    o["person_count"] = _integer(o.get("person_count"), "person_count", 0)
    if not isinstance(o.get("algorithm_version"), str) or not o["algorithm_version"]:
        raise ValueError("Missing algorithm_version")


def _persons(persons, frame_count, shape):
    if not isinstance(persons, list):
        raise ValueError("Persons must be a list")
    seen = set()
    for person in persons:
        if not isinstance(person, dict):
            raise ValueError("Person must be an object")
        pid = _integer(person.get("person_id"), "person_id")
        if pid in seen:
            raise ValueError("Duplicate person ID")
        seen.add(pid)
        person["person_id"] = pid
        role = person.setdefault("role", "main")
        if not isinstance(role, str) or not role:
            raise ValueError("Invalid person role")
        frames = person.get("frames")
        if not isinstance(frames, dict) or not frames:
            raise ValueError("Person has no observed frames")
        normalized = {}
        for frame, box in frames.items():
            key = str(_frame(frame, frame_count))
            if key in normalized:
                raise ValueError("Duplicate observed frame")
            normalized[key] = _box(box, shape)
        person["frames"] = normalized
        policy = person.get("box_contract")
        if "box_contract" in person and policy not in (
            "mask_tight",
            "observed_detection",
        ):
            raise ValueError("Unknown box_contract")
        kind = person.get("region_kind", "")
        if not isinstance(kind, str):
            raise ValueError("Invalid region_kind")
        if "native_region" in person and (
            not isinstance(person["native_region"], bool)
        ):
            raise ValueError("native_region must be boolean")
        if kind.startswith("final"):
            person["box_contract"] = "mask_tight"
            person["native_region"] = True
        else:
            person["box_contract"] = policy or "observed_detection"
            if person["box_contract"] == "observed_detection":
                person["native_region"] = False
            else:
                person.setdefault("native_region", True)


class _Candidates:

    def __init__(self, o, base=None):
        self.cache = {}
        self.shape = _shape(o["shape"]) if "shape" in o else None
        self.default = None
        if "candidate_region_bundle" in o:
            self.default = str(_path(o["candidate_region_bundle"], base))
            o["candidate_region_bundle"] = self.default
            self._bundle(self.default)
        index = o.setdefault("candidate_region_index", {})
        if not isinstance(index, dict):
            raise ValueError("candidate_region_index must be an object")
        self.index = {}
        for key, entry in index.items():
            if not isinstance(key, str) or len(key.split("/")) != 2:
                raise ValueError("Invalid candidate index key")
            (pid, frame) = key.split("/")
            key = f"{_key_integer(pid, 'index person_id')}/{_frame(frame, o['frame_count'])}"
            if key in self.index:
                raise ValueError("Duplicate normalized candidate index key")
            if not isinstance(entry, dict):
                raise ValueError("Candidate index entry must be an object")
            entry["row"] = _integer(entry.get("row"), "candidate row", 0)
            if "extra_bundle" in entry:
                entry["extra_bundle"] = str(_path(entry["extra_bundle"], base))
            self.index[key] = entry
            path = entry.get("extra_bundle", self.default)
            if path is None:
                raise ValueError("Existing index has no candidate bundle")
            packed = self._bundle(path)
            if entry["row"] >= len(packed):
                raise ValueError(f"Candidate row out of range: {key}")
        o["candidate_region_index"] = self.index
        for key, entry in self.index.items():
            (mask, _) = self.get(key)
            if "box" in entry:
                entry["box"] = _box(entry["box"], self.shape)
                if entry["box"] != tight_box(mask):
                    raise ValueError(
                        f"Candidate index box and actual mask disagree: {key}"
                    )

    def _bundle(self, path):
        if path in self.cache:
            return self.cache[path]
        try:
            with np.load(path, allow_pickle=False) as bundle:
                shape = bundle["shape"]
                packed = bundle["packed"]
        except Exception as error:
            raise ValueError(f"Cannot read candidate bundle: {path}") from error
        if shape.ndim != 1 or len(shape) not in (2, 3) or shape.dtype.kind not in "iu":
            raise ValueError(f"Invalid candidate bundle shape: {path}")
        (h, w) = map(int, shape[-2:])
        n = int(shape[0]) if len(shape) == 3 else len(packed)
        if n < 0 or h <= 0 or w <= 0:
            raise ValueError(f"Invalid candidate bundle dimensions: {path}")
        if n == 0 and packed.dtype == np.uint8 and (packed.shape == (0,)):
            packed = packed.reshape(0, h, (w + 7) // 8)
        if packed.dtype != np.uint8 or packed.shape != (n, h, (w + 7) // 8):
            raise ValueError(f"Packed candidate shape/dtype mismatch: {path}")
        if self.shape is not None and self.shape != (h, w):
            raise ValueError(f"Candidate bundle dimensions differ: {path}")
        self.shape = (h, w)
        self.cache[path] = packed
        return packed

    def get(self, key):
        if key not in self.index:
            return None
        entry = self.index[key]
        packed = self.cache[entry.get("extra_bundle", self.default)]
        (h, w) = self.shape
        mask = np.unpackbits(packed[entry["row"]], axis=-1)[:, :w].astype(bool)
        if mask.shape != (h, w) or not mask.any():
            raise ValueError(f"Empty or invalid actual region: {key}")
        return (mask, (0, 0, w, h))


def _validate_people(o, candidates):
    _persons(o.get("persons"), o["frame_count"], candidates.shape)
    _persons(
        o.get("before_mixed_region_archive", []), o["frame_count"], candidates.shape
    )
    main = [p for p in o["persons"] if p["role"] == "main"]
    if len(main) != o["person_count"]:
        raise ValueError("person_count differs from main persons")
    for person in main:
        if person["box_contract"] != "mask_tight":
            continue
        for frame, box in person["frames"].items():
            loaded = candidates.get(f"{person['person_id']}/{frame}")
            if loaded is not None and tight_box(loaded[0]) != box:
                raise ValueError("mask_tight person box and actual mask disagree")


def validate_source(observations, observations_path, video=None):
    o = copy.deepcopy(observations)
    _header(o)
    if o["algorithm_version"] != "base_refined":
        raise ValueError(
            "Automatic final requires the complete base_refined Count base"
        )
    base = Path(observations_path).resolve().parent
    _video(o, base, video)
    if "ledger_path" in o:
        o["ledger_path"] = str(_path(o["ledger_path"], base))
    candidates = _Candidates(o, base)
    _validate_people(o, candidates)
    return o


def missing_regions(o):
    index = o.get("candidate_region_index", {})
    if not isinstance(index, dict):
        raise ValueError("candidate_region_index must be an object")
    missing = {}
    for person in o["persons"]:
        if person.get("role", "main") != "main":
            continue
        pid = person["person_id"]
        frames = sorted(
            (int(f) for f in person["frames"] if f"{pid}/{int(f)}" not in index)
        )
        if frames:
            missing[str(pid)] = frames
    return missing


def _boundary_seeds(o):
    if "shot_boundary_seeds" in o:
        seeds = o["shot_boundary_seeds"]
        if not isinstance(seeds, list):
            raise ValueError("shot_boundary_seeds must be a list")
        return [_frame(f, o["frame_count"]) for f in seeds]
    if "shot_boundary_evidence" not in o:
        return None
    evidence = o["shot_boundary_evidence"]
    if not isinstance(evidence, list):
        raise ValueError("shot_boundary_evidence must be a list")
    seeds = []
    for entry in evidence:
        if not isinstance(entry, dict):
            raise ValueError("Invalid shot boundary evidence entry")
        if entry.get("accepted") is not True:
            continue
        frame = entry.get("transnet_peak")
        if frame is None:
            frame = entry.get("boundary")
        seeds.append(_frame(frame, o["frame_count"]))
    return sorted(set(seeds))


def export_final(o, output, *, unavailable_regions=None):
    destination = Path(output).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination = destination.resolve()
    final = copy.deepcopy(o)
    _header(final)
    candidates = _Candidates(final)
    _validate_people(final, candidates)
    if unavailable_regions is not None and (not isinstance(unavailable_regions, dict)):
        raise ValueError("Unavailable regions must be a map")
    proofs = copy.deepcopy(unavailable_regions) if unavailable_regions else {}
    missing = {
        f"{pid}/{frame}"
        for (pid, frames) in missing_regions(final).items()
        for frame in frames
    }
    if missing - proofs.keys():
        raise ValueError("Missing main actual regions; run region recovery before export")
    if candidates.shape is None or (not candidates.cache and (not proofs)):
        raise ValueError("No candidate bundle shape available for final export")
    final["persons"] = [p for p in final["persons"] if p["role"] == "main"]
    seeds = _boundary_seeds(final)
    if seeds is not None:
        final["shot_boundary_seeds"] = seeds
    clean = materialize(
        final,
        candidates.shape,
        lambda pid, frame: candidates.get(f"{pid}/{frame}"),
        destination,
        unavailable_regions=proofs,
    )
    return dict(
        persons=clean["person_count"],
        regions=len(clean["regions"]),
        shape=clean["shape"],
        path=str(destination),
    )


from evaluation.regions import materialize
from evaluation.regions import tight_box
