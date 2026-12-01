from pathlib import Path
import copy
import json
import numpy as np
import os
import re
import shutil
import tempfile


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate region metadata key")
        result[key] = value
    return result


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{64}", value) is not None


def _observed_regions(obs, height, width):
    observed = {}
    seen = set()
    main = 0
    if height <= 0 or width <= 0 or obs["frame_count"] <= 0:
        raise ValueError("Invalid video dimensions")
    for person in obs["persons"]:
        pid = person["person_id"]
        if type(pid) is not int:
            raise ValueError("Invalid person ID")
        if pid in seen:
            raise ValueError("Duplicate person ID")
        seen.add(pid)
        main += person["role"] == "main"
        if not person["frames"]:
            raise ValueError("Person has no region evidence")
        if person.get("box_contract", "mask_tight") not in (
            "mask_tight",
            "observed_detection",
        ):
            raise ValueError("Unknown box contract")
        for f, box in person["frames"].items():
            frame = int(f)
            key = str(pid) + "/" + str(frame)
            if key in observed:
                raise ValueError("Duplicate observed key")
            if str(frame) != str(f) or not 0 <= frame < obs["frame_count"]:
                raise ValueError("Frame out of range")
            if (
                not isinstance(box, (list, tuple))
                or len(box) != 4
                or any((type(v) not in (int, float) for v in box))
                or (not all(np.isfinite(box)))
                or (
                    not (
                        0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
                    )
                )
            ):
                raise ValueError("Invalid observation box")
            observed[key] = (person, frame, box)
    if main != obs["person_count"]:
        raise ValueError("Count differs from main entities")
    return observed


def _unavailable_keys(obs, observed):
    if obs["schema"] == "final-regions-v1":
        if "unavailable_regions" in obs:
            raise ValueError("Unavailable regions require v2")
        return frozenset()
    proofs = obs.get("unavailable_regions")
    if not isinstance(proofs, dict) or not proofs:
        raise ValueError("v2 requires unavailable region proofs")
    if not _sha256(obs.get("video_sha256")):
        raise ValueError("Invalid video_sha256")
    fields = {
        "reason",
        "person_id",
        "frame",
        "observation_id",
        "box",
        "source_ledger_sha256",
        "source_video_sha256",
    }
    for key, proof in proofs.items():
        if key not in observed:
            raise ValueError("Unused unavailable region proof")
        (person, frame, box) = observed[key]
        if not isinstance(proof, dict) or set(proof) != fields:
            raise ValueError("Invalid unavailable region proof fields")
        if (
            proof["reason"] != "visible_region_null"
            or type(proof["person_id"]) is not int
            or proof["person_id"] != person["person_id"]
            or (type(proof["frame"]) is not int)
            or (proof["frame"] != frame)
            or (
                not (
                    type(proof["observation_id"]) is int
                    and proof["observation_id"] >= 0
                    or (
                        isinstance(proof["observation_id"], str)
                        and re.fullmatch("S:[0-9]+:[0-9]+", proof["observation_id"])
                    )
                )
            )
            or (not isinstance(proof["box"], (list, tuple)))
            or any((type(v) not in (int, float) for v in proof["box"]))
            or (list(proof["box"]) != list(box))
            or (not _sha256(proof["source_ledger_sha256"]))
            or (not _sha256(proof["source_video_sha256"]))
            or (proof["source_video_sha256"] != obs["video_sha256"])
        ):
            raise ValueError("Invalid unavailable region proof")
        if person.get("box_contract", "mask_tight") == "mask_tight":
            raise ValueError("Unavailable region forbidden under mask_tight contract")
    return frozenset(proofs)


def tight_box(mask):
    (y, x) = np.where(mask)
    if not len(x):
        raise ValueError("Empty person mask")
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


class RegionStore:

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.observations = json.loads(
            (self.root / "observations.json").read_text(),
            object_pairs_hook=_unique_object,
        )
        if self.observations.get("schema") not in (
            "final-regions-v1",
            "final-regions-v2",
        ):
            raise ValueError("Unsupported final region schema")
        (self.height, self.width) = map(int, self.observations["shape"])
        self._validate()

    def _path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Region path escapes self-contained store")
        return path

    def _validate(self):
        obs = self.observations
        observed = _observed_regions(obs, self.height, self.width)
        unavailable = _unavailable_keys(obs, observed)
        if not isinstance(obs["regions"], dict):
            raise ValueError("Invalid regions map")
        actual = set(obs["regions"])
        if actual & unavailable:
            raise ValueError("Actual and unavailable regions overlap")
        if actual | unavailable != set(observed):
            raise ValueError("Region accounting mismatch")
        self._unavailable = unavailable
        for key, (person, frame, box) in observed.items():
            region = self.get(person["person_id"], frame)
            if (
                region is not None
                and person.get("box_contract", "mask_tight") == "mask_tight"
                and (tight_box(region[0]) != box)
            ):
                raise ValueError("Geometry does not match actual mask")

    def get(self, pid, frame):
        key = str(pid) + "/" + str(frame)
        if (
            self.observations["schema"] == "final-regions-v2"
            and key in self._unavailable
        ):
            return None
        ref = self.observations["regions"][key]
        with np.load(self._path(ref), allow_pickle=False) as z:
            shape = tuple(map(int, z["shape"]))
            if shape != (self.height, self.width):
                raise ValueError("Region dimensions differ")
            mask = np.unpackbits(z["packed"], axis=-1)[:, : self.width].astype(bool)
        if mask.shape != shape or not mask.any():
            raise ValueError("Invalid actual region")
        return (mask, (0, 0, self.width, self.height))

    def is_native(self, pid):
        return True

    def face_coverage(self, region, box):
        if region is None:
            return 0.0
        from evaluation.ops import face_coverage

        return face_coverage(*region, box)


def materialize(
    observations, shape, load_region, destination, *, unavailable_regions=None
):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if unavailable_regions is not None and (not isinstance(unavailable_regions, dict)):
        raise ValueError("Unavailable regions must be a map")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".regions-", dir=destination.parent))
    try:
        (h, w) = map(int, shape)
        clean = dict(
            schema="final-regions-v1",
            algorithm_version=observations["algorithm_version"],
            frame_count=int(observations["frame_count"]),
            shape=[h, w],
            person_count=int(observations["person_count"]),
            persons=[],
            regions={},
        )
        if unavailable_regions:
            clean.update(
                schema="final-regions-v2",
                video_sha256=observations.get("video_sha256"),
                unavailable_regions=unavailable_regions,
            )
        if "shot_boundary_seeds" in observations:
            clean["shot_boundary_seeds"] = list(observations["shot_boundary_seeds"])
        for p in observations["persons"]:
            clean["persons"].append(
                dict(
                    person_id=p["person_id"],
                    role=p.get("role", "main"),
                    frames=p["frames"],
                    box_contract=p.get("box_contract", "mask_tight"),
                    native_region=p.get("native_region", True),
                )
            )
        observed = _observed_regions(clean, h, w)
        unavailable = _unavailable_keys(clean, observed)
        (stage / "masks").mkdir()
        for person in clean["persons"]:
            for frame, box in sorted(
                person["frames"].items(), key=lambda item: int(item[0])
            ):
                key = str(person["person_id"]) + "/" + str(int(frame))
                loaded = load_region(person["person_id"], int(frame))
                if loaded is None:
                    if key not in unavailable:
                        raise ValueError("Missing actual region")
                    continue
                if key in unavailable:
                    raise ValueError(
                        "Unavailable region proof conflicts with actual mask"
                    )
                (mask, crop) = loaded
                if mask.dtype != np.bool_:
                    raise ValueError("Region must be boolean")
                (x, y, X, Y) = map(int, crop)
                if not (0 <= x < X <= w and 0 <= y < Y <= h) or mask.shape != (
                    Y - y,
                    X - x,
                ):
                    raise ValueError("Invalid crop geometry")
                full = np.zeros((h, w), bool)
                full[y:Y, x:X] = mask
                if person["box_contract"] == "mask_tight" and tight_box(full) != list(
                    box
                ):
                    raise ValueError("Final box and mask disagree")
                ref = "masks/" + str(len(clean["regions"])) + ".npz"
                np.savez_compressed(
                    stage / ref,
                    packed=np.packbits(full, axis=-1),
                    shape=np.array([h, w]),
                )
                clean["regions"][key] = ref
        (stage / "observations.json").write_text(json.dumps(clean, indent=2))
        RegionStore(stage)
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(stage, destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return clean


_NATIVE_KINDS = ("component_npz", "reciprocal_npz")


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _track(path, sources, metadata=None, field=None):
    path = Path(path)
    try:
        actual = _entities_sha256(path)
    except OSError as error:
        raise ValueError(f"Cannot read source file: {path}") from error
    if metadata is not None and field in metadata:
        expected = metadata[field]
        if not isinstance(expected, str) or not re.fullmatch(
            "[0-9a-fA-F]{64}", expected
        ):
            raise ValueError(f"Invalid {field}: {path}")
        if actual != expected.lower():
            raise ValueError(f"{field} mismatch: {path}")
    previous = sources.setdefault(str(path), actual)
    if previous != actual:
        raise ValueError(f"Source changed during import: {path}")
    return actual


def _read_json(path, sources, metadata=None, field=None):
    _track(path, sources, metadata, field)
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
        )
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Invalid source JSON: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Source JSON must be an object: {path}")
    return value


def _verify_video(o, base, selected, sources):
    if "video" in o:
        original = _path(o["video"], base)
        if original.is_file():
            _track(original, sources)
    if selected is not None:
        _track(_path(selected, base), sources)
    _video(o, base, selected)
    _track(Path(o["video"]), sources, o, "video_sha256")


def _same_video(metadata, base, observations, sources):
    if "video" in metadata or "video_sha256" in metadata:
        identity = copy.deepcopy(metadata)
        _verify_video(identity, base, observations["video"], sources)
        if identity["video_sha256"] != observations["video_sha256"]:
            raise ValueError("Source video identity mismatch")


def _candidates(o, base, sources):
    if "candidate_region_bundle" in o:
        _track(
            _path(o["candidate_region_bundle"], base),
            sources,
            o,
            "candidate_region_bundle_sha256",
        )
    index = o.get("candidate_region_index", {})
    if isinstance(index, dict):
        for entry in index.values():
            if isinstance(entry, dict) and "extra_bundle" in entry:
                _track(
                    _path(entry["extra_bundle"], base), sources, entry, "mask_sha256"
                )
    candidates = _Candidates(o, base)
    if candidates.shape is not None:
        padding = -candidates.shape[1] % 8
        for path, packed in candidates.cache.items():
            if padding and (packed[..., -1] & (1 << padding) - 1).any():
                raise ValueError(f"Candidate pixels outside shape bounds: {path}")
    return candidates


def _observation_id(value):
    if isinstance(value, str) and re.fullmatch("S:[0-9]+:[0-9]+", value):
        return value
    return _integer(_key_integer(value, "observation ID"), "observation ID", 0)


def _ledger(o, base, sources):
    if "ledger_path" not in o:
        raise ValueError("Missing ledger_path for an unindexed observation")
    path = _path(o["ledger_path"], base)
    ledger = _read_json(path, sources, o, "ledger_sha256")
    shape = _shape([ledger.get("height"), ledger.get("width")])
    if (
        "frame_count" in ledger
        and _integer(ledger["frame_count"], "ledger frame_count", 1) != o["frame_count"]
    ):
        raise ValueError("Ledger frame_count differs")
    _same_video(ledger, path.parent, o, sources)
    rows = ledger.get("observations")
    if not isinstance(rows, list):
        raise ValueError("Ledger observations must be a list")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid ledger observation")
        oid = _observation_id(row.get("id"))
        if oid in by_id:
            raise ValueError("Duplicate ledger observation ID")
        row["frame"] = _frame(row.get("frame"), o["frame_count"])
        row["box"] = _box(row.get("box"), shape)
        by_id[oid] = row
    return (path, ledger, by_id, shape)


def _packed_mask(packed, shape):
    (h, w) = shape
    if packed.dtype != np.uint8 or packed.shape != (h, (w + 7) // 8):
        raise ValueError("Invalid packed mask shape/dtype")
    padding = -w % 8
    if padding and (packed[:, -1] & (1 << padding) - 1).any():
        raise ValueError("Packed mask pixels outside shape bounds")
    return np.unpackbits(packed, axis=-1)[:, :w].astype(bool)


def _full_mask(mask, shape, box=None):
    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.bool_
        or mask.shape != shape
    ):
        raise ValueError("Invalid full boolean mask shape/dtype")
    if not mask.any():
        raise ValueError("Empty actual region")
    if box is not None and tight_box(mask) != box:
        raise ValueError("Actual mask tight box differs from observation box")
    return mask


def _ledger_mask(descriptor, ledger, ledger_path, shape, sources):
    if not isinstance(descriptor, dict):
        raise ValueError("Invalid visible_region descriptor")
    crop = _box(descriptor.get("crop_box"), shape)
    (x, y, X, Y) = [_integer(v, "crop coordinate", 0) for v in crop]
    crop_shape = (Y - y, X - x)
    if "mask_shape" in descriptor and _shape(descriptor["mask_shape"]) != crop_shape:
        raise ValueError("Descriptor mask_shape differs from crop")
    index = _integer(descriptor.get("mask_index", 0), "mask_index", 0)
    value = descriptor.get("mask_file")
    base = ledger_path.parent
    if isinstance(value, (str, Path)) and (not Path(value).is_absolute()):
        if "source_root" not in ledger:
            raise ValueError("Relative ledger mask requires source_root")
        base = (
            _path(ledger["source_root"], ledger_path.parent) / "mask_body_association"
        )
    path = _path(value, base)
    digest = _track(path, sources, descriptor, "mask_sha256")
    if "mask_file_sha256" in descriptor:
        _track(path, sources, descriptor, "mask_file_sha256")
    try:
        with np.load(path, allow_pickle=False) as bundle:
            key = f"m{index}"
            if key in bundle:
                mask = _packed_mask(bundle[key], crop_shape)
            elif "packed" in bundle and "shape" in bundle:
                encoded_shape = _shape(bundle["shape"])
                if encoded_shape not in (shape, crop_shape):
                    raise ValueError("Packed mask shape is neither full frame nor crop")
                mask = _packed_mask(bundle["packed"], encoded_shape)
                if encoded_shape != crop_shape:
                    mask = mask[y:Y, x:X]
            else:
                raise ValueError("Unsupported ledger mask encoding")
    except Exception as error:
        raise ValueError(f"Cannot decode ledger mask {path}: {error}") from error
    full = np.zeros(shape, dtype=bool)
    full[y:Y, x:X] = mask
    return (_full_mask(full, shape), path, digest)


def _explicit_mask(path, shape, sources, *, packed_allowed=False):
    digest = _track(path, sources)
    try:
        with np.load(path, allow_pickle=False) as bundle:
            if "mask" in bundle:
                mask = bundle["mask"]
            elif packed_allowed and "packed" in bundle and ("shape" in bundle):
                if _shape(bundle["shape"]) != shape:
                    raise ValueError("Native mask dimensions differ")
                mask = _packed_mask(bundle["packed"], shape)
            else:
                raise ValueError("Unsupported explicit full-mask encoding")
    except Exception as error:
        raise ValueError(f"Cannot decode full mask {path}: {error}") from error
    return (_full_mask(mask, shape), digest)


def _frame_map(person, field):
    value = person.get(field, {})
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    normalized = {}
    for frame, item in value.items():
        key = str(_key_integer(frame, field + " frame"))
        if key in normalized:
            raise ValueError(f"Duplicate {field} frame")
        normalized[key] = item
    return normalized


def resolve_current_regions(observations, output):
    destination = Path(output).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination = destination.resolve()
    o = copy.deepcopy(observations)
    _header(o)
    sources = {}
    _verify_video(o, None, None, sources)
    candidates = _candidates(o, None, sources)
    (ledger_path, ledger, rows, shape) = _ledger(o, None, sources)
    if candidates.shape is not None and candidates.shape != shape:
        raise ValueError("Ledger and candidate dimensions differ")
    candidates.shape = shape
    _validate_people(o, candidates)
    o["shape"] = list(shape)
    o["ledger_path"] = str(ledger_path)
    (proofs, decisions, masks) = ({}, {}, {})
    counts = dict(indexed=0, ledger=0, proven_unavailable=0, unresolved=0)
    for person in o["persons"]:
        if person["role"] != "main":
            continue
        pid = person["person_id"]
        for frame, box in sorted(
            person["frames"].items(), key=lambda item: int(item[0])
        ):
            key = f"{pid}/{frame}"
            decision = dict(
                category="unresolved", reason="ledger_row_missing_or_mismatched"
            )
            if key in candidates.index:
                entry = candidates.index[key]
                path = entry.get("extra_bundle", candidates.default)
                decision = dict(
                    category="indexed",
                    mask_path=path,
                    mask_sha256=sources[path],
                    row=entry["row"],
                )
            else:
                ids = _frame_map(person, "observation_ids")
                oid = _observation_id(ids[frame]) if frame in ids else None
                row = rows.get(oid)
                if (
                    person["box_contract"] != "observed_detection"
                    or person.get("region_kind") in _NATIVE_KINDS
                ):
                    decision["reason"] = "not_inherited_observed_detection"
                elif (
                    row is not None
                    and row["frame"] == int(frame)
                    and (row["box"] == box)
                ):
                    if "visible_region" not in row:
                        raise ValueError(f"Ledger row lacks visible_region: {key}")
                    descriptor = row["visible_region"]
                    if descriptor is None:
                        proofs[key] = dict(
                            reason="visible_region_null",
                            person_id=pid,
                            frame=int(frame),
                            observation_id=oid,
                            box=copy.deepcopy(box),
                            source_ledger_sha256=sources[str(ledger_path)],
                            source_video_sha256=o["video_sha256"],
                        )
                        decision = dict(
                            category="proven_unavailable",
                            path=str(ledger_path),
                            observation_id=oid,
                        )
                    else:
                        (mask, path, digest) = _ledger_mask(
                            descriptor, ledger, ledger_path, shape, sources
                        )
                        masks[key] = np.packbits(mask, axis=-1)
                        decision = dict(
                            category="ledger",
                            path=str(ledger_path),
                            observation_id=oid,
                            mask_path=str(path),
                            mask_sha256=digest,
                        )
                        o["candidate_region_index"][key] = dict(
                            row=len(masks) - 1,
                            box=tight_box(mask),
                            extra_bundle=str(destination / "regions.npz"),
                            provenance=copy.deepcopy(decision),
                        )
            decisions[key] = dict(
                person_id=pid, frame=int(frame), box=copy.deepcopy(box), **decision
            )
            counts[decision["category"]] += 1
    if proofs:
        proof_observations = dict(
            o,
            schema="final-regions-v2",
            unavailable_regions=proofs,
            persons=[p for p in o["persons"] if p["role"] == "main"],
        )
        _unavailable_keys(
            proof_observations, _observed_regions(proof_observations, *shape)
        )
    before = dict(sources)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".current-regions-", dir=destination.parent
    ) as temporary:
        stage = Path(temporary) / "store"
        stage.mkdir()
        if masks:
            bundle = stage / "regions.npz"
            np.savez_compressed(
                bundle,
                packed=np.stack(list(masks.values())),
                shape=[len(masks), *shape],
            )
            staged = copy.deepcopy(o)
            for key in masks:
                staged["candidate_region_index"][key]["extra_bundle"] = str(bundle)
            _validate_people(staged, _Candidates(staged))
            digest = _entities_sha256(bundle)
            for key in masks:
                o["candidate_region_index"][key]["mask_sha256"] = digest
        after = {path: _track(Path(path), sources) for path in before}
        provenance = dict(
            schema="current-region-availability-v1",
            ledger=dict(path=str(ledger_path), sha256=sources[str(ledger_path)]),
            video=dict(path=o["video"], sha256=o["video_sha256"]),
            source_hashes_before=before,
            source_hashes_after=after,
            counts=counts,
            frames=decisions,
        )
        (stage / "PROVENANCE.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for path in sources:
            _track(Path(path), sources)
        _publish(stage, destination)
    receipt = dict(
        path=str(destination),
        provenance=str(destination / "PROVENANCE.json"),
        counts=counts,
        recovered_mask_count=len(masks),
        proven_absent_count=len(proofs),
        unresolved_frames=counts["unresolved"],
    )
    return (o, proofs, receipt)


from evaluation.entities.regions import _Candidates
from evaluation.entities.regions import _boundary_seeds
from evaluation.entities.regions import _box
from evaluation.entities.regions import _frame
from evaluation.entities.regions import _header
from evaluation.entities.regions import _integer
from evaluation.entities.regions import _key_integer
from evaluation.entities.regions import _path
from evaluation.entities.regions import _persons
from evaluation.entities.regions import _sha256 as _entities_sha256
from evaluation.entities.regions import _shape
from evaluation.entities.regions import _validate_people
from evaluation.entities.regions import _video
import ctypes
import errno
import sys


def _publish_link(stage, destination):
    destination = Path(destination)
    holding = Path(
        tempfile.mkdtemp(prefix=".published-regions-", dir=destination.parent)
    )
    try:
        target = holding / "store"
        os.rename(stage, target)
        os.symlink(
            os.path.relpath(target, destination.parent),
            destination,
            target_is_directory=True,
        )
    except BaseException:
        shutil.rmtree(holding, ignore_errors=True)
        raise


def _publish(stage, destination):
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    libc = None
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        args = (os.fsencode(stage), os.fsencode(destination), 4)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        args = (-100, os.fsencode(stage), -100, os.fsencode(destination), 1)
    else:
        return _publish_link(stage, destination)
    rename.restype = ctypes.c_int
    if rename(*args) == 0:
        return
    error = ctypes.get_errno()
    if error not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
        raise OSError(error, os.strerror(error), os.fspath(destination))
    _publish_link(stage, destination)
