from __future__ import annotations
from PIL import Image
from pathlib import Path
import cv2
import fcntl
import hashlib
import json
import numpy as np
import os
import torch


class DinoGarment:

    def __init__(self, repo: str, device: str = "cuda", size: int = 448):
        from transformers import AutoImageProcessor
        from transformers import AutoModel

        (self.device, self.size) = (device, size)
        self.proc = AutoImageProcessor.from_pretrained(repo, local_files_only=True)
        self.m = (
            AutoModel.from_pretrained(repo, local_files_only=True).to(device).eval()
        )
        self.npre = 1 + int(self.m.config.num_register_tokens)
        self.patch = int(self.m.config.patch_size)
        if size % self.patch != 0:
            raise ValueError(
                "size %d must be divisible by patch %d" % (size, self.patch)
            )
        self.grid = size // self.patch
        self.dim = int(self.m.config.hidden_size)
        self._torch = torch

    def dense(self, bgr_square: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_square, cv2.COLOR_BGR2RGB)
        inp = self.proc(
            images=[Image.fromarray(rgb)],
            return_tensors="pt",
            do_resize=False,
            do_rescale=True,
            do_normalize=True,
        ).to(self.device)
        with self._torch.no_grad():
            lhs = self.m(**inp).last_hidden_state
        g = self.grid
        return lhs[0, self.npre :, :].reshape(g, g, self.dim).float().cpu().numpy()

    def embed_crop(self, crop_bgr, face_box_in_crop, seg_mask_crop=None):
        (canvas, padding) = S05.letterbox_body(crop_bgr, size=self.size)
        tokens = self.dense(canvas).reshape(-1, self.dim)
        out = {}
        w_box = garment_weights(self.size, self.grid, padding, face_box_in_crop, None)
        (vec, _) = S05.weighted_pool(tokens, w_box.reshape(-1))
        out["box"] = vec.astype(np.float32) if vec is not None else None
        if seg_mask_crop is not None:
            seg_S = letterbox_mask(seg_mask_crop, self.size, padding)
            w_seg = garment_weights(
                self.size, self.grid, padding, face_box_in_crop, seg_S
            )
            (vec2, _) = S05.weighted_pool(tokens, w_seg.reshape(-1))
            out["seg"] = vec2.astype(np.float32) if vec2 is not None else None
        else:
            out["seg"] = None
        return out


def letterbox_mask(mask_hw: np.ndarray, size: int, pad: dict) -> np.ndarray:
    (rh, rw) = (int(pad["resized_shape"][0]), int(pad["resized_shape"][1]))
    m = cv2.resize(mask_hw.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.float32)
    (t, l) = (int(pad["top"]), int(pad["left"]))
    canvas[t : t + rh, l : l + rw] = m
    return canvas


def garment_weights(S, grid, pad, face_box_in_crop, seg_mask_S=None) -> np.ndarray:
    if seg_mask_S is None:
        mask = np.ones((S, S), dtype=np.float32)
        (t, b, l, r) = (pad["top"], pad["bottom"], pad["left"], pad["right"])
        if t:
            mask[:t, :] = 0.0
        if b:
            mask[S - b :, :] = 0.0
        if l:
            mask[:, :l] = 0.0
        if r:
            mask[:, S - r :] = 0.0
    else:
        mask = seg_mask_S.astype(np.float32).copy()
    if face_box_in_crop is not None:
        (x0, y0, x1, y1) = [float(v) for v in face_box_in_crop]
        (fw, fh) = (max(x1 - x0, 1.0), max(y1 - y0, 1.0))
        (sc, left, top) = (pad["scale"], pad["left"], pad["top"])
        ex0 = int(max(0, left + (x0 - 0.7 * fw) * sc))
        ex1 = int(min(S, left + (x1 + 0.7 * fw) * sc))
        ey0 = int(max(0, top + (y0 - 1.1 * fh) * sc))
        ey1 = int(min(S, top + (y1 + 0.6 * fh) * sc))
        if ex1 > ex0 and ey1 > ey0:
            mask[ey0:ey1, ex0:ex1] = 0.0
    blk = S // grid
    return mask.reshape(grid, blk, grid, blk).mean(axis=(1, 3)).astype(np.float32)


def face_box_in_crop(face_box, origin):
    return [
        face_box[0] - origin[0],
        face_box[1] - origin[1],
        face_box[2] - origin[0],
        face_box[3] - origin[1],
    ]


def encode_batch(items, dino):
    import cv2
    from PIL import Image
    import torch

    if not items:
        return []
    canvases = []
    weights = []
    for crop, face_box, mask in items:
        (canvas, pad) = S05.letterbox_body(crop, size=dino.size)
        sm = letterbox_mask(mask, dino.size, pad)
        weights.append(
            garment_weights(dino.size, dino.grid, pad, face_box, sm).reshape(-1)
        )
        canvases.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
    inputs = dino.proc(
        images=canvases,
        return_tensors="pt",
        do_resize=False,
        do_rescale=True,
        do_normalize=True,
    ).to(dino.device)
    with torch.inference_mode():
        tokens = (
            dino.m(**inputs).last_hidden_state[:, dino.npre :, :].float().cpu().numpy()
        )
    vectors = []
    for t, w in zip(tokens, weights):
        (vec, _) = S05.weighted_pool(t, w)
        vectors.append(vec.astype(np.float32) if vec is not None else None)
    return vectors


from evaluation.models import preserve_autocast


@preserve_autocast
def extract_references(paths, output, cache, runtime):
    output = Path(output)
    cache = Path(cache)
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    models = runtime.video_models()
    det = models["det"]
    aligned = []
    landmarks = []
    vectors = []
    details = []
    protocol = dict(
        schema="reference-assets-sam31-v1",
        mask_policy="full_image_unique_face_anchor_mask_extent_2px",
        assets={
            k: str(runtime.assets[k])
            for k in ["scrfd", "adaface", "dino_garment", "sam31"]
        },
    )
    protocol["implementation"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("garment.py", "face.py")
    }
    namespace = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    cache = cache / namespace
    cache.mkdir(exist_ok=True)
    for i, path in enumerate(paths):
        path = Path(path)
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        target = cache / content
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Cannot decode reference image")
        detections = det.detect(image)
        if not detections:
            raise ValueError("No measurable reference face")
        face = detections[0]
        (a, k) = align_5pt(image, face["kps"])
        aligned.append(a)
        landmarks.append(k)
        with open(target.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (
                target.with_suffix(".json").exists()
                and target.with_suffix(".npz").exists()
            ):
                with np.load(target.with_suffix(".npz"), allow_pickle=False) as z:
                    vector = z["vector"].copy()
                info = json.loads(target.with_suffix(".json").read_text())
            else:
                predictor = runtime.sam(16)
                session = predictor.handle_request(
                    dict(
                        type="start_session",
                        resource_path=str(path),
                        offload_video_to_cpu=True,
                    )
                )["session_id"]
                try:
                    masks = np.asarray(
                        predictor.handle_request(
                            dict(
                                type="add_prompt",
                                session_id=session,
                                frame_index=0,
                                text="person",
                            )
                        )["outputs"]["out_binary_masks"],
                        bool,
                    )
                finally:
                    predictor.handle_request(
                        dict(type="close_session", session_id=session)
                    )
                (h, w) = image.shape[:2]
                (fx, fy, fX, fY) = map(int, face["box"])
                support = [
                    float(m[max(0, fy) : min(h, fY), max(0, fx) : min(w, fX)].mean())
                    for m in masks
                ]
                chosen = [j for (j, s) in enumerate(support) if s >= 0.5]
                if len(chosen) != 1:
                    raise ValueError(
                        "Reference face has ambiguous or missing person mask"
                    )
                mask = masks[chosen[0]]
                (yy, xx) = np.where(mask)
                box = [
                    max(0, int(xx.min()) - 2),
                    max(0, int(yy.min()) - 2),
                    min(w, int(xx.max()) + 3),
                    min(h, int(yy.max()) + 3),
                ]
                (x, y, X, Y) = box
                crop = image[y:Y, x:X]
                cm = mask[y:Y, x:X]
                if not cm.size or cm.mean() < 0.02:
                    raise ValueError("Degenerate reference clothing mask")
                vector = encode_batch(
                    [(crop, face_box_in_crop(face["box"], box), cm)], models["dino"]
                )[0]
                if vector is None or not np.isfinite(vector).all():
                    raise ValueError("No measurable reference garment")
                info = dict(
                    content_id=content,
                    face=list(map(float, face["box"])),
                    crop=box,
                    face_support=support[chosen[0]],
                    protocol=protocol,
                )
                tmp = target.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, vector=vector, mask=mask)
                tmp.replace(target.with_suffix(".npz"))
                tmp = target.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(info))
                tmp.replace(target.with_suffix(".json"))
            vectors.append(vector)
            details.append(dict(reference=i + 1, **info))
    import torch

    with isolated_precision(full=True):
        faces = models["ada"].embed(aligned, landmarks)
    np.savez_compressed(
        output / "references.npz",
        vectors=np.stack(vectors),
        valid=np.ones(len(vectors), bool),
        faces=faces,
    )
    (output / "references.json").write_text(
        json.dumps(dict(schema="reference-assets-sam31-v1", details=details), indent=2)
    )
    return faces


from evaluation import ops as S05
from evaluation.measurements.face import align_5pt
from evaluation.models import isolated_precision
