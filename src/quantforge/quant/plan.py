
"""Prepare reusable per-operator integer scale conversions."""

from __future__ import annotations

from dataclasses import dataclass

from ..graph.contracts import fail
from .model import IntModel, IntNode
from .numeric import AddRatio, Ratio, ScaleSpec, add_ratios_per_channel, scale_at


@dataclass(frozen=True, slots=True)
class Step:
    node: IntNode
    ratios: tuple[Ratio, ...] = ()
    add_ratio: AddRatio | None = None
    # One exact combined Add ratio per channel for per-channel-scale merges.
    add_ratios: tuple[AddRatio, ...] | None = None
    # One conversion ratio per output channel for elementwise ops whose
    # signal scale is an ordered per-channel vector.
    channel_ratios: tuple[Ratio, ...] | None = None
    # One ratio per flattened output position for concat when segments carry
    # per-channel scales (including an Add's explicit scale block).
    flat_ratios: tuple[Ratio, ...] | None = None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    model: IntModel
    steps: tuple[Step, ...]


def _elementwise_channel_ratios(source: ScaleSpec, target: ScaleSpec,
                               width: int) -> tuple[Ratio, ...]:
    return tuple(
        Ratio.between(scale_at(source, channel), scale_at(target, channel))
        for channel in range(width)
    )


def prepare(model: IntModel) -> ExecutionPlan:
    model.validate_layout()
    units = model.scales
    steps = []
    for node in model.nodes:
        target = units[node.name]
        sources = tuple(units[name] for name in node.inputs)
        if node.op == "dense":
            if node.dense is None:
                fail("missing", f"plan.{node.name}", "dense parameters")
            # Dense already has one weight scale per output channel; the
            # activation target scale may itself be a per-channel vector.
            ratios = tuple(Ratio.between(sources[0], scale_at(target, channel), scale)
                           for channel, scale in enumerate(node.dense.weight_scales))
            steps.append(Step(node, ratios))
        elif node.op == "add":
            block = node.add_scales
            if block is not None:
                # Explicit per-channel scale block on the merge node.
                add_ratios = add_ratios_per_channel(block.left, block.right, block.output)
                steps.append(Step(node, add_ratios=add_ratios))
            elif any(isinstance(spec, tuple) for spec in (*sources, target)):
                # Signal-level per-channel scales in model.scales.  Scalar
                # specs broadcast across channels.
                width = node.width
                left_scales = tuple(scale_at(sources[0], channel) for channel in range(width))
                right_scales = tuple(scale_at(sources[1], channel) for channel in range(width))
                output_scales = tuple(scale_at(target, channel) for channel in range(width))
                add_ratios = add_ratios_per_channel(left_scales, right_scales, output_scales)
                steps.append(Step(node, add_ratios=add_ratios))
            else:
                steps.append(Step(node, add_ratio=AddRatio.between(*sources, target)))
        elif node.op == "concat":
            # One ratio per input segment in the scalar case (legacy path).
            segment_specs = tuple(model.output_scale_spec(name) for name in node.inputs)
            if isinstance(target, tuple) or any(isinstance(spec, tuple) for spec in segment_specs):
                flat = []
                offset = 0
                for name, source_spec in zip(node.inputs, segment_specs, strict=True):
                    width = model.widths[name]
                    for channel in range(width):
                        flat.append(Ratio.between(scale_at(source_spec, channel),
                                                  scale_at(target, offset + channel)))
                    offset += width
                steps.append(Step(node, flat_ratios=tuple(flat)))
            else:
                steps.append(Step(node, tuple(Ratio.between(unit, target) for unit in sources)))
        else:
            source = sources[0]
            effective_source = model.output_scale_spec(node.inputs[0])
            if isinstance(effective_source, tuple) or isinstance(target, tuple):
                steps.append(Step(node, channel_ratios=_elementwise_channel_ratios(
                    effective_source, target, node.width)))
            else:
                steps.append(Step(node, (Ratio.between(source, target),)))
    return ExecutionPlan(model, tuple(steps))
