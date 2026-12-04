"""Rolling P90 clipping for the optimizers in federated training."""
from lib.lr_trials import validation_trial

from collections import deque
import math

import torch


WINDOW = 100
QUANTILE = 0.9
_STATE_KEY = "fed_p90_gradient_clip"


def _percentile(norms):
    ordered = sorted(norms)
    position = (len(ordered) - 1) * QUANTILE
    index = int(position)
    fraction = position - index
    return ordered[index] + fraction * (ordered[min(index + 1, len(ordered) - 1)] - ordered[index])


class P90GradientClipper:
    def __init__(self, label):
        self.label = label
        self.norms = deque(maxlen=WINDOW)
        self.steps = 0
        self.clipped = 0

    def attach(self, optimizer):
        if getattr(optimizer, _STATE_KEY, None) is None:
            setattr(optimizer, _STATE_KEY, self)
            optimizer.register_step_pre_hook(self._before_step)
            optimizer.register_state_dict_post_hook(self._save)
            optimizer.register_load_state_dict_pre_hook(self._load)
        return optimizer

    @torch.no_grad()
    def _before_step(self, optimizer, args, kwargs):
        groups = {}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is not None:
                    groups.setdefault((gradient.device, gradient.dtype), []).append(gradient.detach())
        if not groups:
            return

        norms = []
        for (_, dtype), gradients in groups.items():
            accumulation = dtype if dtype in (torch.float64, torch.complex128) else torch.float32
            if dtype == torch.complex64:
                accumulation = dtype
            local_norms = torch._foreach_norm(gradients, 2.0, dtype=accumulation)
            norms.append(torch.linalg.vector_norm(torch.stack(local_norms)).item())
        raw_norm = math.hypot(*norms)
        if not math.isfinite(raw_norm):
            raise FloatingPointError(f"[GradClipP90] {self.label}: non-finite gradient norm")

        if self.steps == 0 and validation_trial():
            print(f"[LRTrial optimizer] {self.label} lr={[group['lr'] for group in optimizer.param_groups]}", flush=True)
        threshold = _percentile(self.norms) if self.norms else raw_norm
        if raw_norm > threshold:
            for gradients in groups.values():
                torch._foreach_mul_(gradients, threshold / raw_norm)
            self.clipped += 1
        self.norms.append(raw_norm)
        self.steps += 1
        if self.label is not None and (self.steps == 1 or self.steps % WINDOW == 0):
            print(
                f"[GradClipP90] {self.label} step={self.steps} "
                f"raw_norm={raw_norm:.6g} threshold={threshold:.6g} "
                f"clipped={self.clipped}/{self.steps}",
                flush=True,
            )

    def _save(self, optimizer, state):
        state[_STATE_KEY] = {
            "norms": list(self.norms),
            "steps": self.steps,
            "clipped": self.clipped,
        }
        return state

    def _load(self, optimizer, state):
        state = dict(state)
        saved = state.pop(_STATE_KEY, {})
        self.norms.clear()
        self.norms.extend(saved.get("norms", ()))
        self.steps = saved.get("steps", 0)
        self.clipped = saved.get("clipped", 0)
        return state


def enable_p90_gradient_clipping(optimizer, label=None, *, previous=None):
    clipper = getattr(optimizer, _STATE_KEY, None)
    if clipper is None:
        clipper = getattr(previous, _STATE_KEY, None)
    if clipper is None:
        clipper = P90GradientClipper(label)
    return clipper.attach(optimizer)
