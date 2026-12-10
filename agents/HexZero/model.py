"""Board-size-agnostic KataGo-style Pre-Activation Global-Pooling SE-ResNet for Hex.

Architecture (~3.13M parameters at 10 blocks x 128 channels, ~6.3 MB in BF16):
  - Input: Canonical border-padded tensor [B, 3, N+2, N+2]
      Plane 0: current player stones + Top/Bottom borders
      Plane 1: opponent stones + Left/Right borders
      Plane 2: valid N*N interior mask (0 on frame, 1 on interior)
  - Stem: Conv3x3(3 -> C, pad=1, bias=False)
  - Trunk: Alternating Standard Pre-Act ResBlocks (blocks 1,3,5,7,9) and
           Global-Pool FiLM Pre-Act ResBlocks (blocks 2,4,6,8,10) with
           Interior-Masked Mean(÷N²) + Max pooling for exact 7x7 -> 9x9 -> 11x11 transfer
  - Trunk Exit: BN(C) -> ReLU
  - Policy Head: Conv1x1(C->32) -> BN -> ReLU (+ Global Pool Bias) -> Conv1x1(32->1)
                 -> crop interior [1:-1, 1:-1] -> flatten [B, N*N] -> mask occupied
  - Value Head:  Conv1x1(C->32) -> BN -> ReLU -> Interior-Masked Mean+Max(64)
                 -> FC(64->64) -> ReLU -> FC(64->1) -> tanh in [-1, +1]
  - Aux Win-Chain Head (train-only; skipped when return_aux=False):
                 Conv1x1(C->1) -> crop interior [1:-1, 1:-1] -> [B, N, N] logits
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


@dataclass
class ModelConfig:
    num_blocks: int = 10
    channels: int = 128
    gp_every: int = 2
    gp_bottleneck: int = 64
    policy_channels: int = 32
    policy_global_bias: bool = True
    value_channels: int = 32
    value_hidden: int = 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def interior_masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute global Mean(÷N²) and Max strictly over valid interior cells (Plane 2).

    Ensures pooled feature statistics do not shift when transferring weights across
    7x7 (49/81 = 60% interior), 9x9 (81/121 = 67%), and 11x11 (121/169 = 72%).

    Args:
        h: Feature map of shape [B, C, N+2, N+2].
        mask: Valid interior mask of shape [B, 1, N+2, N+2] (1 on interior, 0 on border).

    Returns:
        Concatenated [mean, max] tensor of shape [B, 2*C].
    """
    mask_f = mask.to(dtype=h.dtype)
    area = mask_f.sum(dim=(2, 3)).clamp_min(1.0)  # [B, 1] == N^2
    mean = (h * mask_f).sum(dim=(2, 3)) / area  # [B, C]

    neg_fill = torch.finfo(h.dtype).min
    masked_for_max = h.masked_fill(mask < 0.5, neg_fill)
    max_val = masked_for_max.amax(dim=(2, 3))  # [B, C]
    return torch.cat([mean, max_val], dim=1)


class PreActResBlock(nn.Module):
    """Standard Pre-Activation Residual Block: BN -> ReLU -> Conv3x3 -> BN -> ReLU -> Conv3x3 + X."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        out = self.conv1(F.relu(self.bn1(x), inplace=False))
        out = self.conv2(F.relu(self.bn2(out), inplace=False))
        return x + out


class GlobalPoolPreActResBlock(nn.Module):
    """KataGo-style Pre-Activation Global-Pooling / FiLM Residual Block.

    Taps F(X) into Interior-Masked Mean+Max([B, 2C]) -> FC(2C -> bottleneck) -> ReLU
    -> FC(bottleneck -> 2C) -> split(gamma, beta) -> FiLM: sigmoid(gamma) * F(X) + beta.
    Provides 1-hop global connectivity across all 11 rows/columns for ~5% extra FLOPs.
    """

    def __init__(self, channels: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

        self.fc1 = nn.Linear(channels * 2, bottleneck)
        self.fc2 = nn.Linear(bottleneck, channels * 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        fx = self.conv1(F.relu(self.bn1(x), inplace=False))
        fx = self.conv2(F.relu(self.bn2(fx), inplace=False))

        pooled = interior_masked_mean_max(fx, mask)  # [B, 2C]
        film = self.fc2(F.relu(self.fc1(pooled), inplace=False))  # [B, 2C]
        gamma, beta = film.chunk(2, dim=1)
        scale = torch.sigmoid(gamma).unsqueeze(-1).unsqueeze(-1)
        shift = beta.unsqueeze(-1).unsqueeze(-1)
        return x + (scale * fx + shift)


class HexZeroNet(nn.Module):
    """Board-size-agnostic Pre-Activation Global-Pooling SE-ResNet for Hex."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config.channels

        # Input stem: [B, 3, N+2, N+2] -> [B, C, N+2, N+2]
        self.stem = nn.Conv2d(3, c, kernel_size=3, padding=1, bias=False)

        # Alternating standard & global-pool pre-act blocks (blocks 2, 4, 6, 8, 10 are GP)
        blocks: list[nn.Module] = []
        for idx in range(1, self.config.num_blocks + 1):
            if self.config.gp_every > 0 and (idx % self.config.gp_every == 0):
                blocks.append(GlobalPoolPreActResBlock(c, self.config.gp_bottleneck))
            else:
                blocks.append(PreActResBlock(c))
        self.blocks = nn.ModuleList(blocks)

        # Trunk exit
        self.trunk_bn = nn.BatchNorm2d(c)

        # Policy head
        pc = self.config.policy_channels
        self.policy_conv1 = nn.Conv2d(c, pc, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(pc)
        self.policy_global_fc = (
            nn.Linear(pc * 2, pc) if self.config.policy_global_bias else None
        )
        self.policy_conv2 = nn.Conv2d(pc, 1, kernel_size=1, bias=True)

        # Value head
        vc = self.config.value_channels
        vh = self.config.value_hidden
        self.value_conv = nn.Conv2d(c, vc, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(vc)
        self.value_fc1 = nn.Linear(vc * 2, vh)
        self.value_fc2 = nn.Linear(vh, 1)

        # Auxiliary winning-chain head (training only; skipped during inference)
        self.aux_conv = nn.Conv2d(c, 1, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Small output heads at init keep initial policy near-uniform and value near 0
        nn.init.normal_(self.policy_conv2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.policy_conv2.bias)
        nn.init.normal_(self.value_fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.value_fc2.bias)
        nn.init.normal_(self.aux_conv.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.aux_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        mask_occupied: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on canonical border-padded input [B, 3, N+2, N+2].

        Args:
            x: Input tensor [B, 3, N+2, N+2] (uint8 or floating-point).
            return_aux: If True, also compute and return aux winning-chain logits [B, N, N].
                Keep False during MCTS inference for 0 ms aux overhead.
            mask_occupied: If True, mask occupied interior cells in policy logits to a
                large negative finite value so softmax probability is 0 without NaN in CE.

        Returns:
            If return_aux is False: (policy_logits [B, N*N], value [B, 1]).
            If return_aux is True:  (policy_logits [B, N*N], value [B, 1], aux_logits [B, N, N]).
        """
        if not x.is_floating_point():
            x = x.to(dtype=self.stem.weight.dtype)

        mask = x[:, 2:3, :, :]  # [B, 1, N+2, N+2]

        h = self.stem(x)
        for block in self.blocks:
            h = block(h, mask)
        h = F.relu(self.trunk_bn(h), inplace=False)

        # Policy head
        p = F.relu(self.policy_bn(self.policy_conv1(h)), inplace=False)
        if self.policy_global_fc is not None:
            pg = self.policy_global_fc(interior_masked_mean_max(p, mask))
            p = p + pg.unsqueeze(-1).unsqueeze(-1)
        p_logits = self.policy_conv2(p)[:, 0, 1:-1, 1:-1].reshape(x.shape[0], -1)

        if mask_occupied:
            occupied = (x[:, 0, 1:-1, 1:-1] + x[:, 1, 1:-1, 1:-1]).reshape(x.shape[0], -1) > 0.5
            # Use finite large negative mask so 0 * log_softmax never produces NaN in AMP/FP32
            neg_mask = -1e4 if p_logits.dtype in (torch.float16, torch.bfloat16) else -1e9
            p_logits = p_logits.masked_fill(occupied, neg_mask)

        # Value head
        v = F.relu(self.value_bn(self.value_conv(h)), inplace=False)
        v_pool = interior_masked_mean_max(v, mask)
        v = F.relu(self.value_fc1(v_pool), inplace=False)
        value = torch.tanh(self.value_fc2(v))

        if not return_aux:
            return p_logits, value

        # Train-only auxiliary winning-chain logits [B, N, N]
        aux_logits = self.aux_conv(h)[:, 0, 1:-1, 1:-1]
        return p_logits, value, aux_logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        def _count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        std_blocks = sum(
            _count(b) for b in self.blocks if isinstance(b, PreActResBlock)
        )
        gp_blocks = sum(
            _count(b) for b in self.blocks if isinstance(b, GlobalPoolPreActResBlock)
        )
        policy_params = (
            _count(self.policy_conv1)
            + _count(self.policy_bn)
            + _count(self.policy_conv2)
            + (_count(self.policy_global_fc) if self.policy_global_fc is not None else 0)
        )
        value_params = (
            _count(self.value_conv)
            + _count(self.value_bn)
            + _count(self.value_fc1)
            + _count(self.value_fc2)
        )
        return {
            "stem": _count(self.stem),
            "std_blocks": std_blocks,
            "gp_blocks": gp_blocks,
            "trunk_exit": _count(self.trunk_bn),
            "policy_head": policy_params,
            "value_head": value_params,
            "aux_head": _count(self.aux_conv),
            "total": self.count_parameters(),
        }


class FastAffineReLU(nn.Module):
    """Eval-only pre-folded BatchNorm2d + in-place ReLU (`F.relu(x * w + b)`)."""

    def __init__(self, bn: nn.BatchNorm2d) -> None:
        super().__init__()
        inv_std = torch.rsqrt(bn.running_var.detach() + bn.eps)
        weight = bn.weight.detach() if bn.weight is not None else torch.ones_like(inv_std)
        bias = bn.bias.detach() if bn.bias is not None else torch.zeros_like(inv_std)
        w = weight * inv_std
        b = bias - bn.running_mean.detach() * w
        self.register_buffer("w", w.view(1, -1, 1, 1).contiguous())
        self.register_buffer("b", b.view(1, -1, 1, 1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x * self.w + self.b, inplace=True)


class FastPreActResBlock(nn.Module):
    """Eval-only fused PreActResBlock (`FastAffineReLU -> fused(conv1, bn2) -> ReLU -> conv2`)."""

    def __init__(self, block: PreActResBlock) -> None:
        super().__init__()
        self.bn1_relu = FastAffineReLU(block.bn1)
        self.conv1_fused = fuse_conv_bn_eval(copy.deepcopy(block.conv1), copy.deepcopy(block.bn2))
        self.conv2 = copy.deepcopy(block.conv2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1_fused(self.bn1_relu(x)), inplace=True)
        return x + self.conv2(out)


class FastGlobalPoolPreActResBlock(nn.Module):
    """Eval-only fused GlobalPoolPreActResBlock using zero-copy interior slicing `[1:-1, 1:-1]`."""

    def __init__(self, block: GlobalPoolPreActResBlock) -> None:
        super().__init__()
        self.bn1_relu = FastAffineReLU(block.bn1)
        self.conv1_fused = fuse_conv_bn_eval(copy.deepcopy(block.conv1), copy.deepcopy(block.bn2))
        self.conv2 = copy.deepcopy(block.conv2)
        self.fc1 = copy.deepcopy(block.fc1)
        self.fc2 = copy.deepcopy(block.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fx = self.conv2(F.relu(self.conv1_fused(self.bn1_relu(x)), inplace=True))
        interior = fx[:, :, 1:-1, 1:-1]
        pooled = torch.cat([interior.mean(dim=(2, 3)), interior.amax(dim=(2, 3))], dim=1)
        gamma, beta = self.fc2(F.relu(self.fc1(pooled), inplace=True)).chunk(2, dim=1)
        return x + (
            torch.sigmoid(gamma).unsqueeze(-1).unsqueeze(-1) * fx
            + beta.unsqueeze(-1).unsqueeze(-1)
        )


class FastHexZeroInfer(nn.Module):
    """Numerically equivalent eval-only fused copy of `HexZeroNet` for fast CPU inference.

    Fuses all Conv->BN pairs (`conv1+bn2`, `policy_conv1+policy_bn`, `value_conv+value_bn`),
    folds `bn1`/`trunk_bn` into affine ReLUs, omits the train-only auxiliary head, and
    computes interior mean/max via zero-copy `[1:-1, 1:-1]` slices (matching Plane 2 mask
    identically on all canonical border-padded Hex inputs).
    """

    def __init__(self, model: HexZeroNet) -> None:
        super().__init__()
        was_training = model.training
        model.eval()
        try:
            self.stem = copy.deepcopy(model.stem)
            self.blocks = nn.ModuleList(
                [
                    FastGlobalPoolPreActResBlock(b)
                    if isinstance(b, GlobalPoolPreActResBlock)
                    else FastPreActResBlock(b)
                    for b in model.blocks
                ]
            )
            self.trunk_bn_relu = FastAffineReLU(model.trunk_bn)
            self.policy_conv1_fused = fuse_conv_bn_eval(
                copy.deepcopy(model.policy_conv1), copy.deepcopy(model.policy_bn)
            )
            self.policy_global_fc = (
                copy.deepcopy(model.policy_global_fc)
                if model.policy_global_fc is not None
                else None
            )
            self.policy_conv2 = copy.deepcopy(model.policy_conv2)
            self.value_conv_fused = fuse_conv_bn_eval(
                copy.deepcopy(model.value_conv), copy.deepcopy(model.value_bn)
            )
            self.value_fc1 = copy.deepcopy(model.value_fc1)
            self.value_fc2 = copy.deepcopy(model.value_fc2)
        finally:
            if was_training:
                model.train()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        h = self.trunk_bn_relu(h)

        p = F.relu(self.policy_conv1_fused(h), inplace=True)
        if self.policy_global_fc is not None:
            p_int = p[:, :, 1:-1, 1:-1]
            pg = self.policy_global_fc(
                torch.cat([p_int.mean(dim=(2, 3)), p_int.amax(dim=(2, 3))], dim=1)
            )
            p = p + pg.unsqueeze(-1).unsqueeze(-1)
        p_logits = self.policy_conv2(p)[:, 0, 1:-1, 1:-1].reshape(x.shape[0], -1)
        occupied = (x[:, 0, 1:-1, 1:-1] + x[:, 1, 1:-1, 1:-1]).reshape(x.shape[0], -1) > 0.5
        p_logits = p_logits.masked_fill(occupied, -1e9)

        v = F.relu(self.value_conv_fused(h), inplace=True)
        v_int = v[:, :, 1:-1, 1:-1]
        v_pool = torch.cat([v_int.mean(dim=(2, 3)), v_int.amax(dim=(2, 3))], dim=1)
        v = F.relu(self.value_fc1(v_pool), inplace=True)
        value = torch.tanh(self.value_fc2(v))
        return p_logits, value


@torch.inference_mode()
def build_fast_cpu_model(
    model: HexZeroNet,
    board_size: int = 11,
    leaves_per_tree: int = 4,
    use_jit: bool = True,
    warmup: bool = True,
) -> nn.Module:
    """Build a channels-last, Conv-BN-fused, JIT-optimized CPU inference module + warmup."""
    fast_mod: nn.Module = FastHexZeroInfer(model).eval().to(memory_format=torch.channels_last)
    padded = board_size + 2
    batch_b = max(1, leaves_per_tree)
    dummy = torch.zeros((batch_b, 3, padded, padded), dtype=torch.float32)
    dummy[:, 2, 1:-1, 1:-1] = 1.0
    dummy = dummy.to(memory_format=torch.channels_last)

    if use_jit:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                traced = torch.jit.trace(fast_mod, dummy, check_trace=False)
                fast_mod = torch.jit.optimize_for_inference(traced)
        except Exception:
            pass

    if warmup:
        fast_mod(dummy[:1])
        if batch_b > 1:
            fast_mod(dummy)

    return fast_mod
