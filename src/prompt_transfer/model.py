"""Frozen Medical SAM3 / SAM 3 wrapper.

Uses the SAM 3 code bundled in the Medical-SAM3 repository, unmodified.
Runs on an M3 chip in 32-bit precision, as in the study, and also on CUDA
(bfloat16 autocast, as in the authors' evaluation code) or CPU.
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2] / "external" / "Medical-SAM3"
CONFIDENCE = 0.1  # detection threshold used by the Medical SAM3 evaluation code
MERGE_CHUNK = 32  # detections enlarged at a time when a text answer is merged


@dataclass
class Detections:
    masks: np.ndarray   # bool, (k, H, W) at native resolution; masks[0] is the answer to the prompt
    scores: np.ndarray  # float, (n,), descending: the scores of all n detections above the threshold

    def best(self) -> np.ndarray | None:
        """The answer mask, or None if nothing was detected."""
        return self.masks[0] if len(self.scores) else None


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _import_sam3(repo: Path):
    for p in (repo, repo / "sam3"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if not torch.cuda.is_available():
        # sam3.model.edt needs triton (CUDA only); only the video tracker calls it.
        try:
            import triton  # noqa: F401
        except ImportError:
            stub = types.ModuleType("sam3.model.edt")
            stub.edt_triton = None
            sys.modules["sam3.model.edt"] = stub
        # The decoder pre-computes a coordinate cache on "cuda" when it is built.
        from sam3.model.decoder import TransformerDecoder
        get = TransformerDecoder._get_coords
        TransformerDecoder._get_coords = staticmethod(
            lambda h, w, device: get(h, w, "cpu" if str(device) == "cuda" else device))
        # pin_memory() needs an accelerator; it is only a transfer-speed hint.
        torch.Tensor.pin_memory = lambda self, *a, **k: self
    from sam3 import build_sam3_image_model
    from sam3.model import box_ops
    from sam3.model.sam3_image_processor import Sam3Processor

    class RawProcessor(Sam3Processor):
        """Sam3Processor that returns the detections as they come out of the network.

        The original enlarges every detection above the threshold to full image size.
        On a mammogram a text prompt can give over 100 detections, and 100 masks of
        6000 x 4750 pixels do not fit in memory. Here the low-resolution masks are kept
        and Model enlarges only what it needs. Stored in the state, best first:
        "scores", "logits" (low-resolution mask logits), "boxes" (x0, y0, x1, y1 in 0..1).
        """

        @torch.inference_mode()
        def _forward_grounding(self, state):
            out = self.model.forward_grounding(backbone_out=state["backbone_out"], find_input=self.find_stage,
                                               geometric_prompt=state["geometric_prompt"], find_target=None)
            presence = out["presence_logit_dec"].sigmoid().unsqueeze(1)
            probs = (out["pred_logits"].sigmoid() * presence).squeeze(-1)
            keep = probs > self.confidence_threshold
            order = torch.argsort(probs[keep], descending=True)
            state["scores"] = probs[keep][order]
            state["logits"] = out["pred_masks"][keep][order].float()
            state["boxes"] = box_ops.box_cxcywh_to_xyxy(out["pred_boxes"][keep][order]).float()
            return state

    return build_sam3_image_model, RawProcessor


def load_state_dict(path: str | Path) -> dict:
    """Model weights from a Medical SAM3 or SAM 3 checkpoint, keys matching the image model."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = ckpt["model"] if isinstance(ckpt.get("model"), dict) else ckpt
    if any(k.startswith("detector.") for k in sd):  # SAM 3 release format
        sd = {k[len("detector."):]: v for k, v in sd.items() if k.startswith("detector.")}
    return sd


def point_decoder_state_dict(path: str | Path) -> dict:
    """All SAM 3 weights under the names the image model uses when the point decoder is on.

    The SAM 3 file has two parts: "detector.*" (text and box path) and "tracker.*"
    (the SAM-style prompt encoder and mask decoder used for clicks).
    """
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    out = {k[len("detector."):]: v for k, v in sd.items() if k.startswith("detector.")}
    out.update({"inst_interactive_predictor.model." + k[len("tracker."):]: v
                for k, v in sd.items() if k.startswith("tracker.")})
    return out


class Model:
    def __init__(self, checkpoint: str | Path | None, device: str | None = None, repo: Path = REPO,
                 point_decoder: str | Path | None = None):
        """checkpoint=None builds the network with random weights (for code checks only).

        point_decoder: path to the SAM 3 checkpoint. Medical SAM3 has no click
        decoder, so point() borrows SAM 3's. Every weight that `checkpoint` does not
        contain is then taken from SAM 3: the prompt encoder, the mask decoder and the
        small neck that feeds them. All weights that `checkpoint` does contain
        (image encoder, text and box path) stay as they are. `self.borrowed` lists
        the borrowed weight names.
        """
        self.device = device or pick_device()
        build, Processor = _import_sam3(repo)
        net = build(bpe_path=str(repo / "assets" / "bpe_simple_vocab_16e6.txt.gz"),
                    device="cpu", checkpoint_path=None, load_from_HF=False,
                    enable_inst_interactivity=point_decoder is not None)
        self.load_report, self.borrowed = None, []
        if checkpoint is not None:
            missing, unexpected = net.load_state_dict(load_state_dict(checkpoint), strict=False)
            if point_decoder is not None:
                sam3 = point_decoder_state_dict(point_decoder)
                fill = {k: sam3[k] for k in missing if k in sam3}
                net.load_state_dict(fill, strict=False)
                self.borrowed = sorted(fill)
                missing = [k for k in missing if k not in fill]
            self.load_report = {"missing": list(missing), "unexpected": list(unexpected)}
        self.net = net.to(self.device).eval()
        for m in self.net.modules():  # drop coordinate caches built on another device
            if hasattr(m, "compilable_cord_cache"):
                m.compilable_cord_cache = None
        self.proc = Processor(self.net, device=self.device, confidence_threshold=CONFIDENCE)

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda")

    def encode(self, image: np.ndarray, pad: bool = False) -> dict:
        """image: uint8 (H, W) or (H, W, 3). Returns the state reused by all prompts.

        The network takes a 1008 x 1008 square. pad=False stretches the image to it (the
        authors' setup). pad=True first adds black on the right or bottom until the image
        is square, so its shape is kept; prompts keep their pixel coordinates and the
        returned masks are cut back to the original size.
        """
        rgb = np.asarray(Image.fromarray(image).convert("RGB"))
        h, w = rgb.shape[:2]
        if pad and h != w:
            square = np.zeros((max(h, w), max(h, w), 3), dtype=np.uint8)
            square[:h, :w] = rgb
            rgb = square
        with self._amp():
            state = self.proc.set_image(Image.fromarray(rgb))
        state["size"] = (h, w)
        return state

    def text(self, state: dict, prompt: str) -> Detections:
        """The highest-scoring detection for the phrase (the Medical SAM3 authors' rule)."""
        self.proc.reset_all_prompts(state)
        with self._amp():
            state = self.proc.set_text_prompt(state=state, prompt=prompt)
        return self._answer(state, 0, merge=False)

    def merged(self, state: dict) -> Detections:
        """All detections of the last text prompt above the threshold, joined into one mask."""
        return self._answer(state, 0, merge=True)

    def box(self, state: dict, box: tuple[float, float, float, float], pick: str = "score") -> Detections:
        """box: (x0, y0, x1, y1) on pixel edges, native resolution.

        The detector may return several detections for one box.
        pick="score": keep the highest-scoring one (the authors' rule).
        pick="overlap": keep the one whose own box overlaps the given box most (highest IoU).
        """
        self.proc.reset_all_prompts(state)
        h, w = state["original_height"], state["original_width"]   # the padded size when pad=True
        x0, y0, x1, y1 = box
        norm = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
        with self._amp():
            state = self.proc.add_geometric_prompt(state=state, box=norm, label=True)
        k = 0
        if pick == "overlap" and len(state["scores"]):
            k = int(np.argmax(box_iou(state["boxes"].cpu().numpy(), np.array([x0 / w, y0 / h, x1 / w, y1 / h]))))
        return self._answer(state, k, merge=False)

    def point(self, state: dict, xy: tuple[float, float]) -> Detections:
        """One positive click at (x, y) in native pixels. Needs point_decoder.

        A single click is ambiguous (part or whole object), so the decoder proposes
        three masks with a predicted quality score each, as in SAM. They are returned
        sorted by that score; best() is the top one.
        """
        with torch.inference_mode(), self._amp():
            masks, scores, _ = self.net.predict_inst(
                state, point_coords=np.array([xy], dtype=np.float32),
                point_labels=np.array([1]), multimask_output=True)
        order = np.argsort(-scores)
        h, w = state["size"]
        return Detections(masks[order, :h, :w].astype(bool), scores[order])

    def _answer(self, state: dict, k: int, merge: bool) -> Detections:
        """Full-size answer mask from the raw detections: detection k, or all of them merged."""
        scores, logits = state["scores"].float().cpu().numpy(), state["logits"]
        (h, w), full = state["size"], (state["original_height"], state["original_width"])
        if not len(scores):
            return Detections(np.zeros((0, h, w), dtype=bool), scores)
        with torch.inference_mode():
            if merge:
                # Join at the network's own resolution, then enlarge the joined mask once.
                side, joined = self.proc.resolution, None
                for i in range(0, len(logits), MERGE_CHUNK):
                    part = (_resize(logits[i:i + MERGE_CHUNK].unsqueeze(1), (side, side)) > 0).any(dim=0)
                    joined = part if joined is None else joined | part
                mask = _resize(joined[None].float(), full) > 0.5
            else:
                mask = _resize(logits[k:k + 1].unsqueeze(1), full).sigmoid() > 0.5
        return Detections(mask[0, :, :h, :w].cpu().numpy(), scores)


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return torch.nn.functional.interpolate(x, size, mode="bilinear", align_corners=False)


def box_iou(boxes: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """IoU of each row of boxes (n, 4) with one box ref (4,), all as x0, y0, x1, y1."""
    w = np.clip(np.minimum(boxes[:, 2], ref[2]) - np.maximum(boxes[:, 0], ref[0]), 0, None)
    h = np.clip(np.minimum(boxes[:, 3], ref[3]) - np.maximum(boxes[:, 1], ref[1]), 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return w * h / (area(boxes) + area(ref) - w * h + 1e-9)
