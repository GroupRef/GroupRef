from bisect import bisect_right


def frames(video, wanted=None, expected_count=None):
    import cv2

    requested = None if wanted is None else set(map(int, wanted))
    if requested is not None and any((f < 0 for f in requested)):
        raise ValueError("Negative frame index")
    cap = cv2.VideoCapture(str(video))
    index = 0
    seen = set()
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    try:
        while True:
            (ok, image) = cap.read()
            if not ok:
                break
            if requested is None or index in requested:
                seen.add(index)
                yield (index, image)
            index += 1
        if expected_count is not None and index != expected_count:
            raise ValueError("Decoded frame count differs from evidence")
        if requested is not None and requested - seen:
            raise ValueError("Requested frames missing from decoded video")
    finally:
        cap.release()


def budget_clothing(entities, records, boundaries, budget=16):
    from evaluation.metrics import source_pairs

    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("Invalid budget")
    cuts = sorted(set(boundaries))
    retained = []
    receipts = []
    seen = set()
    for person in entities:
        pairs = source_pairs(person)
        if seen & pairs:
            raise ValueError("Repeated source across entities")
        seen.update(pairs)
        rows = sorted(
            [r for r in records if (int(r["track"]), int(r["frame"])) in pairs],
            key=lambda r: int(r["frame"]),
        )
        frames = [int(r["frame"]) for r in rows]
        if len(set(frames)) != len(frames):
            raise ValueError("Simultaneous source evidence")
        shots = {}
        for f in frames:
            shots.setdefault(bisect_right(cuts, f), []).append(f)
        if len(frames) <= budget:
            selected = set(frames)
        else:
            if len(shots) > budget:
                raise ValueError("Occupied shots exceed evidence budget")
            selected = {fs[len(fs) // 2] for fs in shots.values()}
            while len(selected) < budget:
                selected.add(
                    max(
                        (f for f in frames if f not in selected),
                        key=lambda f: (min((abs(f - g) for g in selected)), -f),
                    )
                )
        retained.extend((r for r in rows if int(r["frame"]) in selected))
        receipts.append(
            dict(
                person=person["person_id"],
                available=len(rows),
                selected=sorted(selected),
                occupied_shots=len(shots),
                covered_shots=len({bisect_right(cuts, f) for f in selected}),
                budget=budget,
            )
        )
    return (retained, receipts)


def encode_stream(requests, encode, batch_size=8):
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError("Invalid batch size")
    pending = []

    def flush():
        vectors = list(encode([item for (key, item) in pending]))
        if len(vectors) != len(pending):
            raise ValueError("Encoder output length mismatch")
        return list(zip([key for (key, item) in pending], vectors))

    for request in requests:
        pending.append(request)
        if len(pending) == batch_size:
            yield from flush()
            pending.clear()
    if pending:
        yield from flush()


def encode_by_frame(requests, encode):
    from itertools import groupby

    for frame, group in groupby(requests, key=lambda r: r[0]["frame"]):
        pending = list(group)
        vectors = list(encode([item for (key, item) in pending]))
        if len(vectors) != len(pending):
            raise ValueError("Encoder output length mismatch")
        yield from zip([key for (key, item) in pending], vectors)


def read_frames(video, indices):
    import cv2

    wanted = set(map(int, indices))
    frames = {}
    cap = cv2.VideoCapture(str(video))
    try:
        for f in range(max(wanted, default=-1) + 1):
            (ok, im) = cap.read()
            if not ok:
                raise ValueError("Sequential decode failed at " + str(f))
            if f in wanted:
                frames[f] = im
    finally:
        cap.release()
    return frames


from evaluation.models import full_precision


@full_precision
def face_evidence(frame_images, det, ada):
    import cv2
    import numpy as np
    from evaluation.measurements import face as face_module

    data = []
    aligned = []
    keypoints = []
    last = None
    for f, im in frame_images:
        faces = []
        for item in det.detect(im):
            if item["px"] < 20:
                continue
            (crop, k) = face_module.align_5pt(im, item["kps"])
            idx = len(aligned)
            aligned.append(crop)
            keypoints.append(k)
            faces.append(
                dict(
                    box=list(map(float, item["box"])),
                    px=float(item["px"]),
                    det=float(item["det"]),
                    vector_index=idx,
                )
            )
        small = cv2.resize(im, (96, 54)).astype(float)
        delta = float(np.abs(small - last).mean()) if last is not None else 0.0
        last = small
        data.append(
            dict(frame=f, faces=faces, shape=list(im.shape[:2]), pixel_change=delta)
        )
    vectors = []
    for i in range(0, len(aligned), 64):
        vectors.extend(ada.embed(aligned[i : i + 64], keypoints[i : i + 64]))
    for row in data:
        for f in row["faces"]:
            f["vector"] = np.asarray(vectors[f.pop("vector_index")]).tolist()
    return dict(frames=data)


def dense_faces(observations, det, ada):
    count = int(observations["frame_count"])
    images = read_frames(observations["video"], dense_frame_indices(count))
    return face_evidence(images.items(), det, ada)


def dense_frame_indices(count):
    return set(range(0, count, 2)) | {count - 1}
