from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from pathlib import Path
import cv2
import hashlib
import json

COLORS = [
    "#ff5050",
    "#32df60",
    "#408cff",
    "#ffbb20",
    "#dd66ff",
    "#20dddd",
    "#ff85ba",
    "#bdce35",
    "#b99dff",
    "#ffffff",
]


def draw_frame(im, entities, bindings, frame, original_size, label_map, font_path):
    im = im.convert("RGB").copy()
    draw = ImageDraw.Draw(im)
    fnt = ImageFont.truetype(str(font_path), 18)
    (sx, sy) = (im.width / original_size[0], im.height / original_size[1])
    records = []
    for r in bindings:
        if r["entity_id"] is None:
            continue
        b = entities[r["entity_id"]]["frames"].get(str(frame))
        if b is None:
            continue
        (x1, y1, x2, y2) = [round(v * s) for (v, s) in zip(b, [sx, sy, sx, sy])]
        (x1, x2) = (max(0, min(im.width - 1, x1)), max(0, min(im.width - 1, x2)))
        (y1, y2) = (max(0, min(im.height - 1, y1)), max(0, min(im.height - 1, y2)))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("invalid scaled binding box")
        ref = label_map.get(r["reference"], r["reference"])
        label = f"R{ref}"
        color = COLORS[(ref - 1) % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        rect = draw.textbbox((0, 0), label, font=fnt)
        w = rect[2] + 8
        h = rect[3] - rect[1] + 8
        tx = min(x1, max(0, im.width - w))
        ty = max(0, y1 - h - 2)
        draw.rectangle((tx, ty, tx + w, ty + h), fill=color)
        draw.text((tx + 4, ty + 4 - rect[1]), label, font=fnt, fill="#000000")
        records.append(
            {
                "reference": ref,
                "source_reference": r["reference"],
                "entity_id": r["entity_id"],
                "box": [x1, y1, x2, y2],
            }
        )
    return (im, records)


METHOD = "face025_clothing075_available_one_to_one_no_acceptance_threshold"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False))


def prepare(sample, observations, metrics, checklist, font_path, output):
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    people = [p for p in observations["persons"] if p.get("role", "main") == "main"]
    ids = [p["person_id"] for p in people]
    mapping = metrics["person_for_ref"]
    k = len(sample["references"])
    if len(mapping) != k or metrics["count"] != len(people):
        raise ValueError("C2 output and final entities differ")
    if len([x for x in mapping if x is not None]) != len(
        set((x for x in mapping if x is not None))
    ):
        raise ValueError("Non-exclusive C2 correspondence")
    fv = metrics["Face"]["per_reference"]
    gv = metrics["Garment"]["per_reference"]
    bindings = []
    groups = {}
    for j, pid in enumerate(mapping):
        q = ids.index(pid) if pid is not None else -1
        ok = q >= 0
        (f, g) = (fv[j], gv[j])
        similarity = (
            0.25 * f + 0.75 * g
            if f is not None and g is not None
            else f if f is not None else g
        )
        bindings.append(
            dict(
                reference=j + 1,
                query_index=q,
                accepted=ok,
                similarity=similarity,
                gap=None,
                winner=None,
                entity_id=str(pid) if ok else None,
                source_status="accepted" if ok else "rejected",
                track_ids=[pid] if ok else [],
            )
        )
        if ok:
            groups[str(pid)] = dict(frames=people[q]["frames"], is_fg=True)
    cap = cv2.VideoCapture(sample["video"])
    fps = cap.get(5)
    (h, w) = (int(cap.get(4)), int(cap.get(3)))
    cap.release()
    if fps <= 0:
        raise ValueError("Invalid video FPS")
    count = observations["frame_count"]
    indices = [round(j * (count - 1) / 15) for j in range(16)]
    rows = []
    for f, bgr in frames(sample["video"], set(indices), count):
        for i in [j for (j, v) in enumerate(indices) if v == f]:
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            im.thumbnail((1024, 1024))
            (im, boxes) = draw_frame(im, groups, bindings, f, (w, h), {}, font_path)
            path = dest / f"frame_{i:02d}.jpg"
            im.save(path, quality=90)
            rows.append(
                dict(
                    frame=i,
                    source_frame=f,
                    seconds=f / fps,
                    path=str(path.resolve()),
                    sent_sha256=digest(path),
                    boxes=boxes,
                    width=im.width,
                    height=im.height,
                )
            )
    if len(rows) != 16:
        raise ValueError("Incomplete VLM visual input")
    write(
        dest / "input.json",
        dict(sample_id=sample["sample_id"], text=sample["prompt"], k=k),
    )
    write(dest / "checklist.json", checklist)
    write(dest / "groups.json", groups)
    newmap = dict(
        query_for_ref=[b["query_index"] for b in bindings],
        similarity=[b["similarity"] for b in bindings],
        gap=[None] * k,
        winner=[None] * k,
        method=METHOD,
    )
    write(
        dest / "binding.json",
        dict(
            identity_mapping=newmap,
            accepted=[b["accepted"] for b in bindings],
            bindings=bindings,
        ),
    )
    ev = dict(
        sample_id=sample["sample_id"],
        k=k,
        arm=sample["model"],
        image_count=16,
        reference_image_count=0,
        frames=rows,
        source_binding=bindings,
        binding_method=METHOD,
        mapping_path=str((dest / "binding.json").resolve()),
        mapping_sha256=digest(dest / "binding.json"),
        track_path=str((dest / "groups.json").resolve()),
        track_sha256=digest(dest / "groups.json"),
        checklist_sha256=digest(dest / "checklist.json"),
        prompt_sha256=hashlib.sha256(sample["prompt"].encode()).hexdigest(),
        limits=[
            str(observations.get("algorithm_version", "unspecified"))
            + " physical entities with global role candidate assignment; assignment is not identity fidelity.",
            "16 actual full-view frames; no reference images sent.",
        ],
    )
    write(dest / "evidence.json", ev)
    return ev


from evaluation.video import frames
