"""Core operator specification schema and deterministic RNG helpers for Held-Out LLM Suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass(frozen=True)
class OpSpec:
    op_id: str
    suite: str
    category: str
    signature: str
    make_inputs: Callable[[int, torch.device | str, torch.dtype], tuple[Any, ...]]
    ref_fn: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]
    fp32_atol: float
    fp32_rtol: float
    fp16_atol: float
    fp16_rtol: float

    def tolerances(self, dtype: torch.dtype) -> tuple[float, float]:
        if dtype == torch.float16:
            return self.fp16_atol, self.fp16_rtol
        return self.fp32_atol, self.fp32_rtol


def cpu_rng(seed: int) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


def acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def randn_tensor(
    shape: tuple[int, ...],
    gen: torch.Generator,
    device: torch.device | str,
    dtype: torch.dtype,
    scale: float = 1.0,
    bias: float = 0.0,
) -> torch.Tensor:
    t = torch.randn(shape, generator=gen, dtype=torch.float32)
    if scale != 1.0:
        t = t * scale
    if bias != 0.0:
        t = t + bias
    return t.to(device=device, dtype=dtype).contiguous()


def l2_norm_randn(
    shape: tuple[int, ...],
    gen: torch.Generator,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    t = torch.randn(shape, generator=gen, dtype=torch.float32)
    t = t * torch.rsqrt((t * t).sum(dim=-1, keepdim=True) + 1e-12)
    return t.to(device=device, dtype=dtype).contiguous()


def sample_indptr(
    gen: torch.Generator,
    batch_size: int,
    choices: tuple[int, ...],
    device: torch.device | str,
) -> tuple[list[int], torch.Tensor]:
    idx = torch.randint(0, len(choices), (batch_size,), generator=gen).tolist()
    lens = [int(choices[i]) for i in idx]
    indptr = [0]
    for ln in lens:
        indptr.append(indptr[-1] + ln)
    return lens, torch.tensor(indptr, dtype=torch.int32, device=device)
