from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import json

DETECTION_REQUIRED = ("pose", "sam31", "scrfd", "adaface", "dino_body", "shot_detector")
REQUIRED = (
    "scrfd",
    "adaface",
    "dino_garment",
    "musiq",
    "aesthetic_clip",
    "aesthetic_mlp",
    "sam31",
)


def load_assets(path, required=REQUIRED):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get("schema") != "evaluation-models-v1":
        raise ValueError("Unsupported model manifest")
    out = {}
    for name in required:
        value = data.get("assets", {}).get(name)
        if not isinstance(value, str) or not value:
            raise ValueError("Missing model asset: " + name)
        p = Path(value)
        p = p if p.is_absolute() else path.parent / p
        if not p.exists():
            raise FileNotFoundError("Model asset not installed: " + name)
        out[name] = p.resolve()
    return out


class Runtime:

    def __init__(self, assets, device="cuda:0"):
        self.assets = assets
        self.device = device
        self._video = None
        self._quality = None
        self._sam = {}
        self._faces = None

    def _load_visual_models(self, with_garment):
        import cv2
        import numpy as np
        import torch
        from evaluation.measurements.face import AdaFaceScorer, FaceDetector

        cv2.setNumThreads(1)
        torch.set_num_threads(4)
        torch.manual_seed(42)
        np.random.seed(42)
        ctx = int(self.device.split(":")[-1]) if self.device.startswith("cuda") else -1
        models = {}
        if with_garment:
            from evaluation.measurements.garment import DinoGarment

            models["dino"] = DinoGarment(
                str(self.assets["dino_garment"]), self.device, 448
            )
        models["det"] = FaceDetector(self.assets["scrfd"], ctx_id=ctx, det_thresh=0.5)
        models["ada"] = AdaFaceScorer(self.assets["adaface"], self.device)
        return models

    def face_models(self):
        if self._faces is None:
            self._faces = self._load_visual_models(with_garment=False)
        return self._faces

    def video_models(self):
        if self._video is None:
            self._video = self._load_visual_models(with_garment=True)
        return self._video

    def quality_models(self):
        if self._quality is None:
            import torch
            import pyiqa
            from evaluation.measurements.quality import AestheticScorer

            self._quality = dict(
                musiq=pyiqa.create_metric(
                    "musiq",
                    device=self.device,
                    pretrained_model_path=str(self.assets["musiq"]),
                ),
                aes=AestheticScorer(
                    torch.float16,
                    str(self.assets["aesthetic_clip"]),
                    str(self.assets["aesthetic_mlp"]),
                ).to(self.device),
            )
        return self._quality

    def sam(self, max_objects=32):
        if max_objects not in self._sam:
            import torch
            from sam3.model_builder import build_sam3_multiplex_video_predictor

            torch.manual_seed(0)
            with torch.cuda.device(self.device):
                predictor = build_sam3_multiplex_video_predictor(
                    checkpoint_path=str(self.assets["sam31"]),
                    max_num_objects=max_objects,
                    multiplex_count=16,
                    use_fa3=False,
                    use_rope_real=False,
                    compile=False,
                    warm_up=False,
                    default_output_prob_thresh=0.5,
                    async_loading_frames=False,
                )
            original = predictor.model.init_state

            def compat(*args, offload_state_to_cpu=False, **kwargs):
                return original(*args, **kwargs)

            predictor.model.init_state = compat
            self._sam[max_objects] = predictor
        import torch

        torch.set_autocast_enabled("cuda", True)
        torch.set_autocast_dtype("cuda", torch.bfloat16)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return self._sam[max_objects]


@contextmanager
def isolated_precision(full=False):
    import torch

    before = {
        d: (torch.is_autocast_enabled(d), torch.get_autocast_dtype(d))
        for d in ("cuda", "cpu")
    }
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        if full:
            for device in before:
                torch.set_autocast_enabled(device, False)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
        yield
    finally:
        for device, (enabled, dtype) in before.items():
            torch.set_autocast_enabled(device, enabled)
            torch.set_autocast_dtype(device, dtype)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def preserve_autocast(function):

    @wraps(function)
    def run(*args, **kwargs):
        with isolated_precision():
            return function(*args, **kwargs)

    return run


def full_precision(function):

    @wraps(function)
    def run(*args, **kwargs):
        with isolated_precision(full=True):
            return function(*args, **kwargs)

    return run
