import dataclasses

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import PrefixContext


@dataclasses.dataclass(frozen=True)
class FlatPrefixContext:
    prefix_pad_masks: torch.Tensor
    prefix_offsets: torch.Tensor
    state: torch.Tensor
    key_cache: tuple[torch.Tensor, ...]
    value_cache: tuple[torch.Tensor, ...]

    @property
    def num_layers(self) -> int:
        return len(self.key_cache)

    def as_wrapper_args(self, x_t: torch.Tensor, timestep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            x_t,
            timestep,
            self.prefix_pad_masks,
            self.prefix_offsets,
            self.state,
            *self.key_cache,
            *self.value_cache,
        )

    def pack_kv_cache(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.stack(self.key_cache, dim=0), torch.stack(self.value_cache, dim=0)

    def as_packed_wrapper_args(self, x_t: torch.Tensor, timestep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        key_cache, value_cache = self.pack_kv_cache()
        return (
            x_t,
            timestep,
            self.prefix_pad_masks,
            self.prefix_offsets,
            self.state,
            key_cache,
            value_cache,
        )


def flatten_dynamic_cache(past_key_values: DynamicCache) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    return tuple(past_key_values.key_cache), tuple(past_key_values.value_cache)


def inflate_dynamic_cache(
    key_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
    value_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> DynamicCache:
    if len(key_cache) != len(value_cache):
        raise ValueError(f"Mismatched cache lengths: {len(key_cache)} != {len(value_cache)}")

    cache = DynamicCache()
    cache.key_cache = list(key_cache)
    cache.value_cache = list(value_cache)
    cache._seen_tokens = 0 if not key_cache else int(key_cache[0].shape[-2])  # noqa: SLF001
    return cache


def unpack_packed_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    if key_cache.shape[0] != value_cache.shape[0]:
        raise ValueError(f"Mismatched packed cache layers: {key_cache.shape[0]} != {value_cache.shape[0]}")
    return tuple(torch.unbind(key_cache, dim=0)), tuple(torch.unbind(value_cache, dim=0))


def flatten_prefix_context(prefix_ctx: PrefixContext) -> FlatPrefixContext:
    if not isinstance(prefix_ctx.past_key_values, DynamicCache):
        raise TypeError(
            "Expected PrefixContext.past_key_values to be a transformers DynamicCache for export preparation."
        )

    key_cache, value_cache = flatten_dynamic_cache(prefix_ctx.past_key_values)
    return FlatPrefixContext(
        prefix_pad_masks=prefix_ctx.prefix_pad_masks,
        prefix_offsets=prefix_ctx.prefix_offsets,
        state=prefix_ctx.state,
        key_cache=key_cache,
        value_cache=value_cache,
    )


def inflate_prefix_context(flat_ctx: FlatPrefixContext) -> PrefixContext:
    return PrefixContext(
        past_key_values=inflate_dynamic_cache(flat_ctx.key_cache, flat_ctx.value_cache),
        prefix_pad_masks=flat_ctx.prefix_pad_masks,
        prefix_offsets=flat_ctx.prefix_offsets,
        prefix_len=flat_ctx.prefix_pad_masks.shape[1],
        state=flat_ctx.state,
    )


class SuffixStepCoreMLWrapper(nn.Module):
    """Expose suffix_step with a tensor-only signature suitable for tracing/export."""

    def __init__(self, model: PI0Pytorch, num_layers: int):
        super().__init__()
        self.model = model
        self.num_layers = num_layers

    def forward(
        self,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_offsets: torch.Tensor,
        state: torch.Tensor,
        *flat_past_key_values: torch.Tensor,
    ) -> torch.Tensor:
        if len(flat_past_key_values) != self.num_layers * 2:
            raise ValueError(
                f"Expected {self.num_layers * 2} flattened KV tensors, got {len(flat_past_key_values)}."
            )

        key_cache = flat_past_key_values[: self.num_layers]
        value_cache = flat_past_key_values[self.num_layers :]
        prefix_ctx = PrefixContext(
            past_key_values=inflate_dynamic_cache(key_cache, value_cache),
            prefix_pad_masks=prefix_pad_masks,
            prefix_offsets=prefix_offsets,
            prefix_len=prefix_pad_masks.shape[1],
            state=state,
        )
        return self.model.suffix_step(prefix_ctx, x_t, timestep)


class FrozenPrefixSuffixStepCoreMLWrapper(nn.Module):
    """Freeze prefix context as module buffers so the exported graph only takes x_t and timestep."""

    def __init__(self, model: PI0Pytorch, flat_ctx: FlatPrefixContext):
        super().__init__()
        self.model = model
        self.num_layers = flat_ctx.num_layers
        self.register_buffer("prefix_pad_masks", flat_ctx.prefix_pad_masks)
        self.register_buffer("prefix_offsets", flat_ctx.prefix_offsets)
        self.register_buffer("state", flat_ctx.state)
        for idx, tensor in enumerate(flat_ctx.key_cache):
            self.register_buffer(f"key_cache_{idx}", tensor)
        for idx, tensor in enumerate(flat_ctx.value_cache):
            self.register_buffer(f"value_cache_{idx}", tensor)

    def _flat_ctx(self) -> FlatPrefixContext:
        key_cache = tuple(getattr(self, f"key_cache_{idx}") for idx in range(self.num_layers))
        value_cache = tuple(getattr(self, f"value_cache_{idx}") for idx in range(self.num_layers))
        return FlatPrefixContext(
            prefix_pad_masks=self.prefix_pad_masks,
            prefix_offsets=self.prefix_offsets,
            state=self.state,
            key_cache=key_cache,
            value_cache=value_cache,
        )

    def forward(self, x_t: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        prefix_ctx = inflate_prefix_context(self._flat_ctx())
        return self.model.suffix_step(prefix_ctx, x_t, timestep)


class FrozenPrefixSuffixRolloutCoreMLWrapper(nn.Module):
    """Freeze prefix context and a fixed Euler schedule, export only the rollout input noise."""

    def __init__(self, model: PI0Pytorch, flat_ctx: FlatPrefixContext, num_steps: int):
        super().__init__()
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        self.model = model
        self.num_layers = flat_ctx.num_layers
        self.num_steps = num_steps
        self.register_buffer("prefix_pad_masks", flat_ctx.prefix_pad_masks)
        self.register_buffer("prefix_offsets", flat_ctx.prefix_offsets)
        self.register_buffer("state", flat_ctx.state)
        self.register_buffer("dt", torch.tensor(-1.0 / num_steps, dtype=torch.float32))
        self.register_buffer("schedule", torch.linspace(1.0, 1.0 - (num_steps - 1) / num_steps, steps=num_steps))
        for idx, tensor in enumerate(flat_ctx.key_cache):
            self.register_buffer(f"key_cache_{idx}", tensor)
        for idx, tensor in enumerate(flat_ctx.value_cache):
            self.register_buffer(f"value_cache_{idx}", tensor)

    def _flat_ctx(self) -> FlatPrefixContext:
        key_cache = tuple(getattr(self, f"key_cache_{idx}") for idx in range(self.num_layers))
        value_cache = tuple(getattr(self, f"value_cache_{idx}") for idx in range(self.num_layers))
        return FlatPrefixContext(
            prefix_pad_masks=self.prefix_pad_masks,
            prefix_offsets=self.prefix_offsets,
            state=self.state,
            key_cache=key_cache,
            value_cache=value_cache,
        )

    def forward(self, x_init: torch.Tensor) -> torch.Tensor:
        prefix_ctx = inflate_prefix_context(self._flat_ctx())
        x_t = x_init
        batch_size = x_init.shape[0]
        dt = self.dt.to(dtype=x_init.dtype, device=x_init.device)
        for time_value in self.schedule.to(device=x_init.device, dtype=torch.float32):
            v_t = self.model.suffix_step(prefix_ctx, x_t, time_value.expand(batch_size))
            x_t = x_t + dt * v_t
        return x_t


class DynamicPrefixSuffixRolloutCoreMLWrapper(nn.Module):
    """Export rollout with a tensor-only dynamic prefix interface."""

    def __init__(self, model: PI0Pytorch, num_layers: int, num_steps: int):
        super().__init__()
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        self.model = model
        self.num_layers = num_layers
        self.num_steps = num_steps
        self.register_buffer("dt", torch.tensor(-1.0 / num_steps, dtype=torch.float32))
        self.register_buffer("schedule", torch.linspace(1.0, 1.0 - (num_steps - 1) / num_steps, steps=num_steps))

    def forward(
        self,
        x_init: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_offsets: torch.Tensor,
        state: torch.Tensor,
        *flat_past_key_values: torch.Tensor,
    ) -> torch.Tensor:
        if len(flat_past_key_values) != self.num_layers * 2:
            raise ValueError(
                f"Expected {self.num_layers * 2} flattened KV tensors, got {len(flat_past_key_values)}."
            )

        key_cache = flat_past_key_values[: self.num_layers]
        value_cache = flat_past_key_values[self.num_layers :]
        prefix_ctx = PrefixContext(
            past_key_values=inflate_dynamic_cache(key_cache, value_cache),
            prefix_pad_masks=prefix_pad_masks,
            prefix_offsets=prefix_offsets,
            prefix_len=prefix_pad_masks.shape[1],
            state=state,
        )

        x_t = x_init
        batch_size = x_init.shape[0]
        dt = self.dt.to(dtype=x_init.dtype, device=x_init.device)
        for time_value in self.schedule.to(device=x_init.device, dtype=torch.float32):
            v_t = self.model.suffix_step(prefix_ctx, x_t, time_value.expand(batch_size))
            x_t = x_t + dt * v_t
        return x_t


class PackedPrefixSuffixRolloutCoreMLWrapper(nn.Module):
    """Export rollout with a tensor-only dynamic prefix interface using packed KV tensors."""

    def __init__(self, model: PI0Pytorch, num_layers: int, num_steps: int):
        super().__init__()
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        self.model = model
        self.num_layers = num_layers
        self.num_steps = num_steps
        self.register_buffer("dt", torch.tensor(-1.0 / num_steps, dtype=torch.float32))
        self.register_buffer("schedule", torch.linspace(1.0, 1.0 - (num_steps - 1) / num_steps, steps=num_steps))

    def forward(
        self,
        x_init: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_offsets: torch.Tensor,
        state: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        if key_cache.shape[0] != self.num_layers or value_cache.shape[0] != self.num_layers:
            raise ValueError(
                f"Expected packed KV tensors with first dimension {self.num_layers}, "
                f"got {key_cache.shape[0]} and {value_cache.shape[0]}."
            )

        unpacked_key_cache, unpacked_value_cache = unpack_packed_cache(key_cache, value_cache)
        prefix_ctx = PrefixContext(
            past_key_values=inflate_dynamic_cache(unpacked_key_cache, unpacked_value_cache),
            prefix_pad_masks=prefix_pad_masks,
            prefix_offsets=prefix_offsets,
            prefix_len=prefix_pad_masks.shape[1],
            state=state,
        )

        x_t = x_init
        batch_size = x_init.shape[0]
        dt = self.dt.to(dtype=x_init.dtype, device=x_init.device)
        for time_value in self.schedule.to(device=x_init.device, dtype=torch.float32):
            v_t = self.model.suffix_step(prefix_ctx, x_t, time_value.expand(batch_size))
            x_t = x_t + dt * v_t
        return x_t


class PackedPrefixSuffixRolloutConstAuxCoreMLWrapper(nn.Module):
    """Export rollout with packed KV inputs while freezing prefix mask/offset auxiliaries."""

    def __init__(self, model: PI0Pytorch, flat_ctx: FlatPrefixContext, num_steps: int):
        super().__init__()
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        self.model = model
        self.num_layers = flat_ctx.num_layers
        self.num_steps = num_steps
        self.register_buffer("prefix_pad_masks", flat_ctx.prefix_pad_masks)
        self.register_buffer("prefix_offsets", flat_ctx.prefix_offsets)
        self.register_buffer("dt", torch.tensor(-1.0 / num_steps, dtype=torch.float32))
        self.register_buffer("schedule", torch.linspace(1.0, 1.0 - (num_steps - 1) / num_steps, steps=num_steps))

    def forward(
        self,
        x_init: torch.Tensor,
        state: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        if key_cache.shape[0] != self.num_layers or value_cache.shape[0] != self.num_layers:
            raise ValueError(
                f"Expected packed KV tensors with first dimension {self.num_layers}, "
                f"got {key_cache.shape[0]} and {value_cache.shape[0]}."
            )

        unpacked_key_cache, unpacked_value_cache = unpack_packed_cache(key_cache, value_cache)
        prefix_ctx = PrefixContext(
            past_key_values=inflate_dynamic_cache(unpacked_key_cache, unpacked_value_cache),
            prefix_pad_masks=self.prefix_pad_masks,
            prefix_offsets=self.prefix_offsets,
            prefix_len=self.prefix_pad_masks.shape[1],
            state=state,
        )

        x_t = x_init
        batch_size = x_init.shape[0]
        dt = self.dt.to(dtype=x_init.dtype, device=x_init.device)
        for time_value in self.schedule.to(device=x_init.device, dtype=torch.float32):
            v_t = self.model.suffix_step(prefix_ctx, x_t, time_value.expand(batch_size))
            x_t = x_t + dt * v_t
        return x_t
