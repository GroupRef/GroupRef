from pathlib import Path
import copy
import ctypes
import errno
import json
import numpy as np
import os
import shutil
import sys
import tempfile
from evaluation.regions import RegionStore

SCHEMA = "intermediate-regions-v1"


def _integer(value, label, minimum=0):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError("Invalid " + label)
    return int(value)


def _shape(value):
    if (
        not isinstance(value, (list, tuple, np.ndarray))
        or np.ndim(value) != 1
        or len(value) != 2
    ):
        raise ValueError("Invalid video dimensions")
    return tuple((_integer(dimension, "video dimension", 1) for dimension in value))


def _native(person):
    return person.get(
        "native_region",
        person.get("region_kind") in ("component_npz", "reciprocal_npz"),
    )


def _geometry(observations):
    (h, w) = _shape(observations.get("shape"))
    count = _integer(observations.get("frame_count"), "frame count", 1)
    person_count = _integer(observations.get("person_count"), "person count")
    persons = observations.get("persons")
    if not isinstance(persons, list):
        raise ValueError("Invalid persons")
    (seen, entries, main) = (set(), {}, 0)
    for person in persons:
        if not isinstance(person, dict):
            raise ValueError("Invalid person")
        pid = _integer(person.get("person_id"), "person ID")
        if pid in seen:
            raise ValueError("Duplicate person ID")
        seen.add(pid)
        role = person.get("role", "main")
        if not isinstance(role, str) or not role:
            raise ValueError("Invalid person role")
        main += role == "main"
        if person.get("box_contract", "observed_detection") not in (
            "observed_detection",
            "mask_tight",
        ):
            raise ValueError("Unknown box contract")
        if not isinstance(_native(person), (bool, np.bool_)):
            raise ValueError("Invalid native region flag")
        frames = person.get("frames")
        if not isinstance(frames, dict) or not frames:
            raise ValueError("Person has no detection frames")
        for frame, box in frames.items():
            if isinstance(frame, str):
                if not frame.isdecimal() or str(int(frame)) != frame:
                    raise ValueError("Invalid frame ID")
                frame = int(frame)
            frame = _integer(frame, "frame ID")
            if frame >= count:
                raise ValueError("Frame out of range")
            key = str(pid) + "/" + str(frame)
            if key in entries:
                raise ValueError("Duplicate detection frame")
            bounds = np.asarray(box)
            if (
                bounds.shape != (4,)
                or bounds.dtype.kind not in "iuf"
                or any((isinstance(value, (bool, np.bool_)) for value in box))
                or (not np.isfinite(bounds).all())
                or (
                    not (
                        0 <= bounds[0] < bounds[2] <= w
                        and 0 <= bounds[1] < bounds[3] <= h
                    )
                )
            ):
                raise ValueError("Invalid observation box")
            entries[key] = (person, box)
    if main != person_count:
        raise ValueError("Count differs from main entities")
    return entries


class IntermediateRegions(RegionStore):

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.observations = json.loads((self.root / "observations.json").read_text())
        if (
            not isinstance(self.observations, dict)
            or self.observations.get("schema") != SCHEMA
        ):
            raise ValueError("Unsupported intermediate region schema")
        (self.height, self.width) = _shape(self.observations.get("shape"))
        (self.h, self.w) = (self.height, self.width)
        self._validate()

    def _validate(self):
        obs = self.observations
        entries = _geometry(obs)
        (regions, missing) = (obs.get("regions"), obs.get("missing_regions"))
        if (
            not isinstance(regions, dict)
            or not isinstance(missing, list)
            or (not all((isinstance(k, str) for k in missing)))
        ):
            raise ValueError("Invalid region declarations")
        self.missing_regions = frozenset(missing)
        if (
            len(self.missing_regions) != len(missing)
            or set(regions) & self.missing_regions
        ):
            raise ValueError("Duplicate region declarations")
        if set(regions) | self.missing_regions != set(entries):
            raise ValueError(
                "Regions must account for every detection frame exactly once"
            )
        for person in obs["persons"]:
            person.setdefault("native_region", _native(person))
            person.setdefault("box_contract", "observed_detection")
        for key, (person, box) in entries.items():
            if key in self.missing_regions:
                if person["box_contract"] == "mask_tight":
                    raise ValueError("Missing actual region for mask_tight detection")
                continue
            ref = regions[key]
            if (
                not isinstance(ref, str)
                or not ref
                or Path(ref).is_absolute()
                or (Path(ref).suffix != ".npz")
            ):
                raise ValueError("Invalid relative region path")
            with np.load(self._path(ref), allow_pickle=False) as data:
                if not {"shape", "packed"} <= set(data.files):
                    raise ValueError("Invalid region encoding")
                if _shape(data["shape"]) != (self.height, self.width):
                    raise ValueError("Region dimensions differ")
                packed = data["packed"]
                if packed.dtype != np.uint8 or packed.shape != (
                    self.height,
                    (self.width + 7) // 8,
                ):
                    raise ValueError("Invalid packed region")
                padding = -self.width % 8
                if padding and (packed[:, -1] & (1 << padding) - 1).any():
                    raise ValueError("Region has pixels outside frame bounds")
            (pid, frame) = map(int, key.split("/"))
            (mask, _) = self.get(pid, frame)
            if person["box_contract"] == "mask_tight" and tight_box(mask) != list(box):
                raise ValueError("Geometry does not match actual mask")

    def is_native(self, pid):
        return next(
            (
                p["native_region"]
                for p in self.observations["persons"]
                if p["person_id"] == pid
            )
        )

    def get(self, pid, frame):
        key = str(pid) + "/" + str(frame)
        if key in self.observations["regions"]:
            return super().get(pid, frame)
        if key in self.missing_regions:
            return None
        raise KeyError(key)


from evaluation.regions import _publish


def materialize(observations, shape, load_region, destination):
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    (h, w) = _shape(shape)
    if "shape" in observations and _shape(observations["shape"]) != (h, w):
        raise ValueError("Observation dimensions differ")
    _geometry(dict(observations, shape=[h, w]))
    clean = dict(
        schema=SCHEMA,
        algorithm_version=observations["algorithm_version"],
        frame_count=int(observations["frame_count"]),
        shape=[h, w],
        person_count=int(observations["person_count"]),
        persons=[],
        regions={},
        missing_regions=[],
    )
    if "shot_boundary_seeds" in observations:
        clean["shot_boundary_seeds"] = copy.deepcopy(
            observations["shot_boundary_seeds"]
        )
    for person in observations["persons"]:
        clean["persons"].append(
            dict(
                person_id=int(person["person_id"]),
                role=person.get("role", "main"),
                frames={
                    str(f): copy.deepcopy(box) for (f, box) in person["frames"].items()
                },
                box_contract=person.get("box_contract", "observed_detection"),
                native_region=bool(_native(person)),
            )
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(prefix=".intermediate-regions-", dir=destination.parent)
    )
    try:
        (stage / "masks").mkdir()
        for person in clean["persons"]:
            pid = person["person_id"]
            for frame, box in sorted(
                person["frames"].items(), key=lambda item: int(item[0])
            ):
                key = str(pid) + "/" + frame
                loaded = load_region(pid, int(frame))
                if loaded is None:
                    if person["box_contract"] == "mask_tight":
                        raise ValueError(
                            "Missing actual region for mask_tight detection"
                        )
                    clean["missing_regions"].append(key)
                    continue
                (mask, crop) = loaded
                if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
                    raise ValueError("Region must be boolean")
                bounds = np.asarray(crop)
                if (
                    bounds.shape != (4,)
                    or bounds.dtype.kind not in "iu"
                    or any((isinstance(value, (bool, np.bool_)) for value in crop))
                ):
                    raise ValueError("Invalid crop geometry")
                (x, y, X, Y) = map(int, bounds)
                if not (0 <= x < X <= w and 0 <= y < Y <= h) or mask.shape != (
                    Y - y,
                    X - x,
                ):
                    raise ValueError("Invalid crop geometry")
                if not mask.any():
                    raise ValueError("Empty person mask")
                full = np.zeros((h, w), bool)
                full[y:Y, x:X] = mask
                if person["box_contract"] == "mask_tight" and tight_box(full) != list(
                    box
                ):
                    raise ValueError("Detection box and mask disagree")
                ref = "masks/" + str(len(clean["regions"])) + ".npz"
                np.savez_compressed(
                    stage / ref,
                    packed=np.packbits(full, axis=-1),
                    shape=np.array([h, w]),
                )
                clean["regions"][key] = ref
        (stage / "observations.json").write_text(json.dumps(clean, indent=2))
        IntermediateRegions(stage)
        _publish(stage, destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return clean


class CandidateRegions:

    def __init__(self, observations, ledger, inherited=None):
        self.observations = dict(
            observations, shape=[ledger["height"], ledger["width"]]
        )
        (self.h, self.w) = (ledger["height"], ledger["width"])
        self.people = {p["person_id"]: p for p in observations["persons"]}
        self.ledger = ledger
        self.legacy = {r["id"]: r for r in ledger["observations"]}
        self.inherited = inherited
        with np.load(observations["candidate_region_bundle"], allow_pickle=False) as z:
            self.packed = z["packed"].copy()
            if tuple(z["shape"][-2:]) != (self.h, self.w):
                raise ValueError("Candidate mask dimensions differ")

    def is_native(self, pid):
        return True

    def get(self, pid, frame):
        f = str(frame)
        person = self.people[pid]
        index = self.observations["candidate_region_index"].get(f"{pid}/{f}")
        if index is not None:
            mask = np.unpackbits(self.packed[index["row"]], axis=-1)[
                :, : self.w
            ].astype(bool)
            if not mask.any():
                raise ValueError("Empty measured candidate region")
            return (mask, (0, 0, self.w, self.h))
        if person.get("region_kind") in ("component_npz", "reciprocal_npz"):
            if self.inherited is None:
                raise ValueError("Native provenance reader required")
            original = self.inherited.observations
            candidates = [
                q
                for q in original["persons"]
                if q.get("region_keys", {}).get(f)
                == person.get("region_keys", {}).get(f)
                and q["frames"].get(f) == person["frames"][f]
            ]
            if len(candidates) != 1:
                raise ValueError("Native geometry has no unique preserved source")
            return self.inherited.get(candidates[0]["person_id"], frame)
        row = self.legacy.get(person.get("observation_ids", {}).get(f))
        if (
            row is None
            or int(row["frame"]) != int(frame)
            or row["box"] != person["frames"][f]
        ):
            recovered = person.get("recovered_region_paths", {}).get(f)
            if not recovered:
                raise ValueError("No exact inherited region for current observation")
            with np.load(recovered, allow_pickle=False) as z:
                mask = z["mask"].copy()
            if (
                mask.dtype != np.bool_
                or mask.shape != (self.h, self.w)
                or (not mask.any())
            ):
                raise ValueError("Invalid recovered mask")
            (yy, xx) = np.where(mask)
            if [
                int(xx.min()),
                int(yy.min()),
                int(xx.max()) + 1,
                int(yy.max()) + 1,
            ] != person["frames"][f]:
                raise ValueError("Recovered geometry mismatch")
            return (mask, (0, 0, self.w, self.h))
        region = row["visible_region"]
        if region is None:
            return None
        from evaluation.detection.observations import Regions

        return Regions(self.ledger["source_root"]).load(row)

    def face_coverage(self, region, box):
        return 0.0 if region is None else face_coverage(*region, box)


class CanonicalRegions:

    def __init__(self, source, candidate, original):
        self.source = source
        self.h = source.h
        self.w = source.w
        self.people = {p["person_id"]: p for p in candidate["persons"]}
        expected = {
            (p["person_id"], str(f)): b
            for p in original["persons"]
            for (f, b) in p["frames"].items()
        }
        seen = set()
        for p in self.people.values():
            if set(p["frames"]) != set(p["frame_sources"]):
                raise ValueError("Missing canonical frame provenance")
            for f, rows in p["frame_sources"].items():
                if not rows:
                    raise ValueError("Empty source route")
                for r in rows:
                    key = (r["source_person"], f)
                    if key in seen or expected.get(key) != r["bbox"]:
                        raise ValueError("Invalid or repeated source geometry")
                    seen.add(key)
        if seen != set(expected):
            raise ValueError("Lost source observations")

    def sources(self, pid, frame):
        return self.people[pid]["frame_sources"][str(frame)]

    def get(self, pid, frame):
        p = self.people[pid]
        f = str(frame)
        rows = self.sources(pid, frame)
        path = p.get("recovered_region_paths", {}).get(f)
        if path:
            with np.load(path, allow_pickle=False) as z:
                mask = z["mask"].copy()
            if (
                mask.dtype != np.bool_
                or mask.shape != (self.h, self.w)
                or (not mask.any())
            ):
                raise ValueError("Invalid canonical recovery")
            return (mask, (0, 0, self.w, self.h))
        return self.source.get(rows[0]["source_person"], frame)

    def evidence(self, pid, frame):
        return {
            "canonical_person_id": pid,
            "source_observations": self.sources(pid, frame),
            "recovered_region": self.people[pid]
            .get("recovered_region_paths", {})
            .get(str(frame)),
        }

    def face_coverage(self, region, face_box):
        return self.source.face_coverage(region, face_box)

    def receipt(self):
        return {
            "adapter": "canonical_regions_v1",
            "source": self.source.receipt(),
            "source_accounting_valid": True,
        }


class RecoveredRegions:

    def __init__(self, source, accepted_rows):
        self.source = source
        self.rows = {}
        for row in accepted_rows:
            key = (int(row["person"]), int(row["frame"]))
            if key in self.rows:
                raise ValueError("Duplicate recovered region key")
            if row.get("collisions"):
                raise ValueError("Unresolved ownership collision")
            self.rows[key] = row

    def get(self, pid, frame):
        original = self.source.get(pid, frame)
        if original is not None:
            return original
        row = self.rows.get((int(pid), int(frame)))
        if row is None:
            return None
        with np.load(Path(row["region"]), allow_pickle=False) as z:
            mask = z["mask"].copy()
        if (
            mask.dtype != np.bool_
            or mask.shape != (self.source.h, self.source.w)
            or (not mask.any())
        ):
            raise ValueError(
                "Recovered region must be a nonempty full-image boolean mask"
            )
        return (mask, (0, 0, self.source.w, self.source.h))

    def evidence(self, pid, frame):
        base = self.source.evidence(pid, frame)
        if self.source.get(pid, frame) is not None:
            return base
        row = self.rows.get((int(pid), int(frame)))
        return (
            {**base, "candidate_recovery": row, "formal_region_changed": False}
            if row
            else base
        )

    def face_coverage(self, region, face_box):
        return self.source.face_coverage(region, face_box)

    def receipt(self):
        return dict(
            source=self.source.receipt(),
            overlay="cached_head_region_candidate",
            candidate_rows=len(self.rows),
            original_regions_preserved=True,
        )


class ConservationRegions:

    def __init__(self, observations, ledger, work, native_root, checkpoint_sha256):
        self.people = {p["person_id"]: p for p in observations["persons"]}
        self.rows = {o["id"]: o for o in ledger["observations"]}
        self.shape = (int(ledger["height"]), int(ledger["width"]))
        self.shot_boundary_seeds = [
            r.get("transnet_peak", r["boundary"])
            for r in ledger["shot_boundary_evidence"]
            if r.get("accepted")
        ]
        self.work = Path(work)
        self.region_reader = Regions(ledger["source_root"])
        self.native = NativeMasks(
            native_root, ledger["video_sha256"], checkpoint_sha256
        )
        self.recovery = read(self.work / "components/RAW_RECOVERY.json")
        self.audit = read(self.work / "DECISION.json")
        self.component_decision = read(self.work / "components/DECISION.json")

    def get(self, pid, frame):
        person = self.people[pid]
        keyframe = str(frame)
        box = person["frames"][keyframe]
        if person.get("provenance") == "raw_pose_and_bidirectional_SAM31":
            recovered = [e for e in self.recovery["entities"] if 1000 + e["id"] == pid]
            if len(recovered) != 1 or recovered[0]["frames"] != person["frames"]:
                raise ValueError("Recovered entity does not match raw evidence")
            (a, b) = recovered[0]["native_pair"]
            mask = (
                self.native.load("forward", frame)[a]
                & self.native.load("backward", frame)[b]
            )
        elif person.get("native_pair") is not None:
            events = self.audit["events"]
            changed = any(
                (
                    event["kind"] == "component_fragment_reassembly"
                    and pid == min(event["entities"])
                    or (
                        event["kind"] == "conserve_missing_physical_component"
                        and pid == event["entity"]
                    )
                    for event in events
                )
            )
            folder = self.work / ("native" if changed else "components") / "masks"
            path = folder / f"{frame:05d}.npz"
            if not path.exists():
                path = folder / (keyframe + ".npz")
            with np.load(path, allow_pickle=False) as data:
                if tuple(map(int, data["shape"])) != self.shape:
                    raise ValueError("Component dimensions changed")
                key = "p" + person["native_pair"].replace(":", "_")
                mask = np.unpackbits(data[key], axis=1)[:, : self.shape[1]].astype(bool)
        else:
            oid = person["observation_ids"][keyframe]
            row = self.rows[oid]
            if row["frame"] != frame or list(row["box"]) != list(box):
                raise ValueError("Canonical frame or region ownership changed")
            return self.region_reader.load(row)
        if mask.shape != self.shape or bbox(mask) != list(box):
            raise ValueError("Component mask disagrees with exported geometry")
        return (mask, (0, 0, self.shape[1], self.shape[0]))

    def _observations(self, observations):
        clean = copy.deepcopy(observations)
        clean["algorithm_version"] = "physical-conservation-intermediate"
        clean["shot_boundary_seeds"] = self.shot_boundary_seeds
        for person in clean["persons"]:
            is_component = (
                person.get("native_pair") is not None
                or person.get("provenance") == "raw_pose_and_bidirectional_SAM31"
            )
            person["box_contract"] = (
                "mask_tight" if is_component else "observed_detection"
            )
            person["native_region"] = is_component
        return clean

    def export(self, observations, destination):
        return region_readers_materialize(
            self._observations(observations), self.shape, self.get, destination
        )

    def export_available(self, observations, destination):
        intermediate = materialize
        return intermediate(
            self._observations(observations), self.shape, self.get, destination
        )


def declared_region(reader, pid, frame):
    (pid, frame) = (int(pid), int(frame))
    f = str(frame)
    if isinstance(reader, CanonicalRegions):
        person = reader.people[pid]
        sources = reader.sources(pid, frame)
        if person.get("recovered_region_paths", {}).get(f):
            return True
        return declared_region(reader.source, sources[0]["source_person"], frame)
    if isinstance(reader, RecoveredRegions):
        if declared_region(reader.source, pid, frame):
            return True
        return (pid, frame) in reader.rows
    from evaluation.regions import RegionStore

    if isinstance(reader, RegionStore):
        return str(pid) + "/" + f in reader.observations["regions"]
    person = reader.persons[pid]
    box = person["frames"][f]
    if reader.is_native(pid):
        row = reader.manifest["frames"][f]
        if not row["path"] or not person["region_keys"][f]:
            raise ValueError("Incomplete native region declaration")
        return True
    observation = reader.legacy[person["observation_ids"][f]]
    if int(observation["frame"]) != frame or list(observation["box"]) != list(box):
        raise ValueError("Observation does not match source person/frame")
    region = observation["visible_region"]
    override = observation.get("region_override")
    if override and override["region"] != region:
        raise ValueError("Uninstalled region override")
    if region is None:
        return False
    (x, y, X, Y) = map(int, region["crop_box"])
    if not region["mask_file"] or not (
        0 <= x < X <= reader.w and 0 <= y < Y <= reader.h
    ):
        raise ValueError("Invalid region declaration bounds")
    return True


from evaluation.regions import tight_box
from evaluation.ops import face_coverage
from evaluation import read
from evaluation.detection.observations import Regions
from evaluation.detection.native import NativeMasks
from evaluation.detection.native import bbox
from evaluation.regions import materialize as region_readers_materialize
