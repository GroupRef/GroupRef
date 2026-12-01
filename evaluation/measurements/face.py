import cv2
import numpy as np
import os
import sys

ORT_THREADS = 8
ORT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
ROLES = {
    "detect": "scrfd_10g_bnkps@antelopev2",
    "score": "cvlface_adaface_vit_base_kprpe@webface12m",
}
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def cap_ort_threads(n=None):
    import onnxruntime as ort

    ort.preload_dlls()
    if getattr(ort, "_thread_capped", False):
        return
    n = ORT_THREADS if n is None else n
    base = ort.InferenceSession

    class Capped(base):

        def __init__(self, *a, **kw):
            if kw.get("sess_options") is None:
                so = ort.SessionOptions()
                so.intra_op_num_threads = n
                so.inter_op_num_threads = 1
                kw["sess_options"] = so
            super().__init__(*a, **kw)

    ort.InferenceSession = Capped
    ort._thread_capped = True


def align_5pt(bgr, kps, size=112):
    from skimage import transform as sktf

    dst = ARCFACE_TEMPLATE * (size / 112.0)
    t = sktf.SimilarityTransform()
    t.estimate(np.asarray(kps, dtype=np.float32), dst)
    M = t.params[:2]
    aligned = cv2.warpAffine(bgr, M, (size, size), borderValue=0.0)
    ones = np.ones((len(kps), 1), dtype=np.float32)
    kps_aligned = np.hstack([np.asarray(kps, dtype=np.float32), ones]) @ M.T
    return (aligned, kps_aligned)


class FaceDetector:
    role = "detect"

    def __init__(self, weight, det_size=(640, 640), ctx_id=0, det_thresh=0.5):
        cap_ort_threads(4)
        from insightface.model_zoo import get_model

        path = str(weight)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        self.model = get_model(path, providers=ORT_PROVIDERS)
        self.model.prepare(ctx_id=ctx_id, input_size=det_size, det_thresh=det_thresh)
        self.key = ROLES["detect"]

    def detect(self, bgr):
        (bboxes, kpss) = self.model.detect(bgr)
        out = []
        if bboxes is None or len(bboxes) == 0:
            return out
        for i in range(len(bboxes)):
            b = bboxes[i]
            box = [float(v) for v in b[:4]]
            out.append(
                {
                    "box": box,
                    "det": float(b[4]),
                    "kps": np.asarray(kpss[i], dtype=np.float32),
                    "px": float(min(box[2] - box[0], box[3] - box[1])),
                }
            )
        out.sort(key=lambda z: -z["det"])
        return out


class AdaFaceScorer:
    role = "score"
    dim = 512

    def __init__(self, weight, device="cuda"):
        import torch
        from transformers import AutoModel

        path = str(weight)
        cwd = os.getcwd()
        os.chdir(path)
        sys.path.insert(0, path)
        try:
            model = AutoModel.from_pretrained(
                path, trust_remote_code=True, local_files_only=True
            )
        finally:
            os.chdir(cwd)
            sys.path.pop(0)
        self.torch = torch
        self.device = device
        self.model = model.to(device).eval()
        self.key = ROLES["score"]

    def embed(self, aligned_bgr, kps_aligned, batch=64):
        if not len(aligned_bgr):
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self.torch
        outs = []
        for i in range(0, len(aligned_bgr), batch):
            chunk = aligned_bgr[i : i + batch]
            kchunk = kps_aligned[i : i + batch]
            arr = np.stack([cv2.cvtColor(a, cv2.COLOR_BGR2RGB) for a in chunk])
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
            x = x.sub_(0.5).div_(0.5).to(self.device)
            k = torch.from_numpy(np.stack(kchunk).astype(np.float32) / 112.0).to(
                self.device
            )
            with torch.no_grad():
                o = self.model(x, k)
            e = o[0] if isinstance(o, (tuple, list)) else o
            outs.append(e.float().cpu().numpy())
        E = np.concatenate(outs, 0)
        n = np.linalg.norm(E, axis=1, keepdims=True)
        return (E / np.maximum(n, 1e-09)).astype(np.float32)
