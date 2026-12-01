from PIL import Image
from transformers import CLIPProcessor
from transformers import CLIPVisionModelWithProjection
import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    @torch.no_grad()
    def forward(self, embed):
        return self.layers(embed)


class AestheticScorer(torch.nn.Module):

    def __init__(self, dtype, aes_clip_path, aes_main_path):
        super().__init__()
        self.clip = CLIPVisionModelWithProjection.from_pretrained(aes_clip_path)
        self.processor = CLIPProcessor.from_pretrained(aes_clip_path)
        self.mlp = MLP()
        state_dict = torch.load(
            aes_main_path, weights_only=True, map_location=torch.device("cpu")
        )
        self.mlp.load_state_dict(state_dict)
        self.dtype = dtype
        self.eval()

    @torch.no_grad()
    def __call__(self, images):
        device = next(self.parameters()).device
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.dtype).to(device) for (k, v) in inputs.items()}
        embed = self.clip(**inputs)[0]
        embed = embed / torch.linalg.vector_norm(embed, dim=-1, keepdim=True)
        return self.mlp(embed).squeeze(1)


def sample_indices(total, fps):
    if total <= 0 or fps <= 0:
        raise ValueError("Invalid video metadata")
    duration = total / fps
    return [
        min(total - 1, int(round((j + 0.5) * duration / 16 * fps))) for j in range(16)
    ]


def short_resize(im, short=480):
    (w, h) = im.size
    scale = short / min(w, h)
    return (
        im
        if scale >= 1
        else im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    )


from evaluation.models import full_precision


@full_precision
def extract_quality(video, runtime):
    import cv2
    import torch

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    indices = sample_indices(total, fps)
    decoded = {
        f: Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        for (f, im) in frames(video, set(indices), total)
    }
    images = [short_resize(decoded[f]) for f in indices]
    models = runtime.quality_models()
    scores = []
    with torch.inference_mode():
        for im in images:
            tensor = (
                torch.from_numpy(np.asarray(im, dtype=np.float32) / 255)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(runtime.device)
            )
            scores.append(float(models["musiq"](tensor).item()))
        aes = models["aes"](images).float().cpu().tolist()
    return dict(
        raw=dict(
            MUSIQ=round(float(np.mean(scores)), 4),
            AesCrop=round(float(np.mean(aes)), 4),
        ),
        frames=indices,
        musiq_frame_scores=scores,
        aesthetic_crop_frame_scores=aes,
        protocol="midpoint16_short480_aes_center_crop",
        decode="sequential",
        fresh_inference=True,
    )


from evaluation.video import frames
