
"""The executable v1 integer graph, independent of the source weights."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import array, content_digest, digest_text, enum_text, fail
from ..graph.contracts import exact_keys, fields, identifier, integer, member, string, unique
from ..graph.model import MAX_SIGNALS, OPS, Port, validate_arity
from ..graph.tensor import IntVector, MAX_WEIGHT_ELEMENTS, width
from .numeric import BIAS_MAX, BIAS_MIN, QMAX, QMIN, ROUNDING, SCHEME, ScaleSpec
from .numeric import scale_value


def read_scale_spec(value: Any, location: str, expected_width: int | None = None,
                    *, side: str | None = None) -> ScaleSpec:
    """Parse a v1 activation scale: one positive float or an ordered vector.

    Vector entries are validated exactly like scalar scales and the vector
    length is checked against the signal width when known.  ``side`` labels
    which Add branch the scale belongs to in error messages.
    """
    label = f"{side} side" if side is not None else "signal"
    if isinstance(value, list):
        if expected_width is not None and len(value) != expected_width:
            fail("scale-count", location,
                 f"{label} declares {len(value)} scales but the vector width is "
                 f"{expected_width}; scale count must match channel count")
        return tuple(scale_value(entry, member(location, index))
                     for index, entry in enumerate(value))
    return scale_value(value, location)


# Wire keys accepted for the per-channel Add scale block.  The canonical
# writer emits ``add_scales`` with ``left``/``right``/``output`` arrays; the
# aliases keep hand-authored or forward-compatible packages readable.
ADD_SCALE_BLOCK_KEYS = ("add_scales", "add", "add_parameters", "add_channel_scales",
                        "channel_scales", "per_channel_scales", "scales")
_ADD_FIELD_ALIASES = {
    "left": ("left", "left_scales", "left_scale", "a", "lhs", "lhs_scales"),
    "right": ("right", "right_scales", "right_scale", "b", "rhs", "rhs_scales"),
    "output": ("output", "output_scales", "output_scale", "out", "out_scales",
               "target", "target_scales", "target_scale", "y"),
}
# Flat node-level scale arrays accepted as an alternative to the block.
ADD_FLAT_KEYS = ("left_scales", "right_scales", "output_scales")


@dataclass(frozen=True, slots=True)
class AddChannelScales:
    """Ordered per-channel scales of an Add merge.

    ``left[c]`` and ``right[c]`` are the physical-unit scales of the two
    integer branches at channel ``c``; ``output[c]`` is the scale of the
    Add result channel.  Tuple order is the channel order of the vectors.
    """

    left: tuple[float, ...]
    right: tuple[float, ...]
    output: tuple[float, ...]

    def __post_init__(self) -> None:
        for role, values in (("left", self.left), ("right", self.right), ("output", self.output)):
            if not isinstance(values, tuple) or not values:
                fail("type", f"add_scales.{role}", "expected a nonempty ordered scale tuple")
            canonical = tuple(scale_value(value, f"add_scales.{role}[{index}]")
                              for index, value in enumerate(values))
            object.__setattr__(self, role, canonical)

    @property
    def left_scales(self) -> tuple[float, ...]:
        return self.left

    @property
    def right_scales(self) -> tuple[float, ...]:
        return self.right

    @property
    def output_scales(self) -> tuple[float, ...]:
        return self.output

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": list(self.left),
            "right": list(self.right),
            "output": list(self.output),
        }

    @classmethod
    def from_dict(cls, value: Any, location: str, *,
                  left_width: int, right_width: int, output_width: int) -> "AddChannelScales":
        if not isinstance(value, dict):
            fail("type", location, "expected an object of per-channel add scales")
        all_aliases = {key for aliases in _ADD_FIELD_ALIASES.values() for key in aliases}
        obj = fields(value, location, set(), all_aliases)
        parsed = {}
        for role, aliases in _ADD_FIELD_ALIASES.items():
            present = [key for key in aliases if key in obj]
            if not present:
                fail("missing", location, f"expected one of {', '.join(aliases)} for the {role} scales")
            if len(present) > 1:
                fail("duplicate", location, f"conflicting {role} scale keys: {', '.join(present)}")
            parsed[role] = obj[present[0]]
        left = read_scale_spec(parsed["left"], member(location, "left"), left_width, side="left")
        right = read_scale_spec(parsed["right"], member(location, "right"), right_width, side="right")
        output = read_scale_spec(parsed["output"], member(location, "output"), output_width,
                                 side="output")
        if not all(isinstance(spec, tuple) for spec in (left, right, output)):
            fail("scale", location, "per-channel add scales must be arrays of one scale per channel")
        return cls(left, right, output)


def _read_add_scales(obj: dict[str, Any], location: str, *,
                     left_name: str, right_name: str,
                     left_width: int, right_width: int, output_width: int) -> AddChannelScales | None:
    block_key = next((key for key in ADD_SCALE_BLOCK_KEYS if key in obj), None)
    flat_present = [key for key in ADD_FLAT_KEYS if key in obj]
    if block_key is not None and flat_present:
        fail("unknown", location,
             f"add scale block {block_key!r} cannot be combined with flat keys {flat_present}")
    if block_key is not None and obj[block_key] is None:
        # An explicit null is the same as omitting the optional block.
        if flat_present:
            fail("unknown", location, "null add scale block cannot be combined with flat scales")
        return None
    if block_key is not None:
        return AddChannelScales.from_dict(
            obj[block_key], member(location, block_key),
            left_width=left_width, right_width=right_width, output_width=output_width)
    if flat_present:
        if len(flat_present) != 3:
            missing = sorted(set(ADD_FLAT_KEYS) - set(flat_present))
            fail("missing", location, f"flat per-channel add scales require {', '.join(missing)}")
        return AddChannelScales.from_dict(
            {"left": obj["left_scales"], "right": obj["right_scales"],
             "output": obj["output_scales"]},
            member(location, "add_scales"),
            left_width=left_width, right_width=right_width, output_width=output_width)
    return None


@dataclass(frozen=True, slots=True)
class DenseParameters:
    source_axis: int
    weight_scales: tuple[float, ...]
    weights: tuple[IntVector, ...]
    bias: IntVector

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_axis": self.source_axis,
            "weight_scales": list(self.weight_scales),
            "weights": [list(row) for row in self.weights],
            "bias": list(self.bias),
        }

    @classmethod
    def from_dict(cls, value: Any, location: str, input_width: int,
                  output_width: int) -> DenseParameters:
        obj = fields(value, location, {"source_axis", "weight_scales", "weights", "bias"})
        axis = integer(obj["source_axis"], member(location, "source_axis"), minimum=0, maximum=1)
        if input_width * output_width > MAX_WEIGHT_ELEMENTS:
            fail("capacity", location, "dense coefficient table exceeds limit")
        scale_path = member(location, "weight_scales")
        raw_scales = array(obj["weight_scales"], scale_path, length=output_width)
        scales = tuple(scale_value(entry, member(scale_path, idx))
                       for idx, entry in enumerate(raw_scales))
        weight_path = member(location, "weights")
        raw_weights = array(obj["weights"], weight_path, length=output_width)
        weights = tuple(
            read_codes(row, member(weight_path, idx), input_width, QMIN, QMAX)
            for idx, row in enumerate(raw_weights)
        )
        bias = read_codes(obj["bias"], member(location, "bias"), output_width, BIAS_MIN, BIAS_MAX)
        return cls(axis, scales, weights, bias)


def read_codes(value: Any, location: str, size: int, low: int, high: int) -> IntVector:
    raw = array(value, location, length=size)
    return tuple(integer(entry, member(location, index), minimum=low, maximum=high)
                 for index, entry in enumerate(raw))


@dataclass(frozen=True, slots=True)
class IntNode:
    name: str
    op: str
    inputs: tuple[str, ...]
    width: int
    dense: DenseParameters | None = None
    add_scales: AddChannelScales | None = None

    @property
    def add_parameters(self) -> AddChannelScales | None:
        """Alias for :attr:`add_scales` (the per-channel Add parameter block)."""
        return self.add_scales

    @property
    def channel_scales(self) -> AddChannelScales | None:
        """Alias for :attr:`add_scales`."""
        return self.add_scales

    @property
    def add_channel_scales(self) -> AddChannelScales | None:
        """Alias for :attr:`add_scales`."""
        return self.add_scales

    @property
    def left_scales(self) -> tuple[float, ...] | None:
        return None if self.add_scales is None else self.add_scales.left

    @property
    def right_scales(self) -> tuple[float, ...] | None:
        return None if self.add_scales is None else self.add_scales.right

    @property
    def output_scales(self) -> tuple[float, ...] | None:
        return None if self.add_scales is None else self.add_scales.output

    def to_dict(self) -> dict[str, Any]:
        result = {
            "id": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
            "width": self.width,
        }
        if self.dense is not None:
            result["dense"] = self.dense.to_dict()
        if self.add_scales is not None:
            result["add_scales"] = self.add_scales.to_dict()
        return result

    @classmethod
    def from_dict(cls, value: Any, location: str, inputs: dict[str, int]) -> IntNode:
        optional = {"dense", *ADD_SCALE_BLOCK_KEYS, *ADD_FLAT_KEYS}
        obj = fields(value, location, {"id", "op", "inputs", "width"}, optional)
        name = identifier(obj["id"], member(location, "id"))
        if name in inputs:
            fail("duplicate", location, name)
        op = enum_text(obj["op"], member(location, "op"), OPS)
        refs = array(obj["inputs"], member(location, "inputs"), minimum=1)
        sources = tuple(identifier(ref, member(member(location, "inputs"), index))
                        for index, ref in enumerate(refs))
        validate_arity(op, len(sources), member(location, "inputs"))
        for ref in sources:
            if ref not in inputs:
                fail("reference", location, f"{ref} must be defined earlier")
        size = width(obj["width"], member(location, "width"))
        in_widths = tuple(inputs[source] for source in sources)
        if op == "dense":
            if "dense" not in obj:
                fail("missing", location, "dense parameters")
            params = DenseParameters.from_dict(obj["dense"], member(location, "dense"),
                                               in_widths[0], size)
            if any(key in obj for key in ADD_SCALE_BLOCK_KEYS) or any(key in obj for key in ADD_FLAT_KEYS):
                fail("unknown", location, "dense does not accept add_scales")
            return cls(name, op, sources, size, params)
        if "dense" in obj:
            fail("unknown", location, f"{op} does not accept dense parameters")
        add_scales = None
        if op == "add":
            if in_widths[0] != in_widths[1]:
                fail("shape", location,
                     f"add input widths differ: left '{sources[0]}' has {in_widths[0]} "
                     f"channels, right '{sources[1]}' has {in_widths[1]} channels")
            if in_widths[0] != size:
                fail("shape", location,
                     f"add output width {size} does not match input widths "
                     f"(left {in_widths[0]}, right {in_widths[1]})")
            add_scales = _read_add_scales(
                obj, location, left_name=sources[0], right_name=sources[1],
                left_width=in_widths[0], right_width=in_widths[1], output_width=size)
        else:
            if any(key in obj for key in ADD_SCALE_BLOCK_KEYS) or any(key in obj for key in ADD_FLAT_KEYS):
                fail("unknown", location, f"{op} does not accept per-channel add scales")
        expected = sum(in_widths) if op == "concat" else in_widths[0]
        if expected != size:
            fail("shape", location, f"expected output width {expected}")
        return cls(name, op, sources, size, None, add_scales)


@dataclass(frozen=True, slots=True)
class IntModel:
    name: str
    graph_digest: str
    calibration_digest: str
    inputs: tuple[Port, ...]
    nodes: tuple[IntNode, ...]
    outputs: tuple[str, ...]
    scales: Mapping[str, ScaleSpec]
    widths: Mapping[str, int]
    digest: str

    @property
    def signal_names(self) -> tuple[str, ...]:
        return tuple(self.widths)

    def node(self, name: str) -> IntNode:
        for candidate in self.nodes:
            if candidate.name == name:
                return candidate
        fail("reference", "integer-graph", f"unknown node {name}")

    def producer_node(self, name: str) -> IntNode | None:
        """Return the node that produces ``name``, or ``None`` for an input port."""
        for candidate in self.nodes:
            if candidate.name == name:
                return candidate
        return None

    def output_scale_spec(self, name: str) -> ScaleSpec:
        """Effective output scale(s) of signal ``name``.

        An Add node carrying an explicit per-channel ``add_scales`` block
        declares its output scales there; otherwise the signal's entry in
        the model ``scales`` map applies (scalar or per-channel vector).
        """
        node = self.producer_node(name)
        if node is not None and node.add_scales is not None:
            return node.add_scales.output
        return self.scales[name]

    def dequantize(self, name: str, codes: IntVector) -> Vector:
        """Multiply integer codes by their channel's output scale."""
        spec = self.output_scale_spec(name)
        if isinstance(spec, tuple):
            if len(spec) != len(codes):
                fail("scale-count", f"scales.{name}",
                     f"signal {name} has {len(spec)} scales but {len(codes)} codes")
            return tuple(code * spec[channel] for channel, code in enumerate(codes))
        return tuple(code * spec for code in codes)

    def validate_layout(self) -> None:
        """Cross-check scale counts and widths before any execution.

        Every mismatch is rejected here (and again when a runner builds its
        plan) with the offending side named.  Loaded artifacts are checked
        during decoding; this also covers models assembled from dataclasses.
        """
        # Map each signal to the Add side it plays (for side-named errors).
        add_side: dict[str, tuple[str, str]] = {}
        for node in self.nodes:
            if node.op == "add" and len(node.inputs) == 2:
                add_side[node.inputs[0]] = ("left", node.name)
                add_side[node.inputs[1]] = ("right", node.name)
                add_side[node.name] = ("output", node.name)
        for name, width in self.widths.items():
            spec = self.scales.get(name)
            if spec is None:
                fail("missing", f"scales.{name}", "signal scale is required")
            if isinstance(spec, tuple) and len(spec) != width:
                if name in add_side:
                    side, node_name = add_side[name]
                    fail("scale-count", f"scales.{name}",
                         f"{side} side of add '{node_name}' signal '{name}' declares "
                         f"{len(spec)} scales but the input width is {width}; "
                         f"scale count must match channel count")
                fail("scale-count", f"scales.{name}",
                     f"signal '{name}' has {len(spec)} per-channel scales but width is {width}")
        for node in self.nodes:
            widths = []
            for ref in node.inputs:
                if ref not in self.widths:
                    fail("reference", f"nodes.{node.name}.inputs", f"{ref} is not a known signal")
                widths.append(self.widths[ref])
            if node.op == "add":
                if len(node.inputs) != 2:
                    fail("arity", f"nodes.{node.name}", "add requires exactly two inputs")
                left_name, right_name = node.inputs
                left_width, right_width = widths
                if left_width != right_width:
                    fail("shape", f"nodes.{node.name}",
                         f"add input widths differ: left '{left_name}' has {left_width}, "
                         f"right '{right_name}' has {right_width}")
                if node.width != left_width:
                    fail("shape", f"nodes.{node.name}",
                         f"add output width {node.width} disagrees with left '{left_name}' "
                         f"width {left_width}")
                block = node.add_scales
                if block is not None:
                    for side, scales, expected, side_name in (
                        ("left", block.left, left_width, left_name),
                        ("right", block.right, right_width, right_name),
                        ("output", block.output, node.width, node.name),
                    ):
                        if len(scales) != expected:
                            fail("scale-count", f"nodes.{node.name}.add_scales.{side}",
                                 f"{side} side of add '{node.name}' declares {len(scales)} "
                                 f"scales but {side_name} has width {expected}")
            if node.dense is not None:
                params = node.dense
                if len(params.weight_scales) != node.width:
                    fail("scale-count", f"nodes.{node.name}.dense.weight_scales",
                         f"expected {node.width} channel weight scales, got "
                         f"{len(params.weight_scales)}")
                if len(params.weights) != node.width:
                    fail("shape", f"nodes.{node.name}.dense.weights",
                         f"expected {node.width} weight rows, got {len(params.weights)}")
                input_spec = self.scales.get(node.inputs[0]) if node.inputs else None
                if isinstance(input_spec, tuple):
                    fail("scale", f"scales.{node.inputs[0]}",
                         f"dense '{node.name}' accumulates all input channels in one "
                         f"input-scale unit; its input scale must be scalar")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "graph_digest": self.graph_digest,
            "calibration_digest": self.calibration_digest,
            "scheme": SCHEME,
            "rounding": ROUNDING,
            "inputs": [port.to_dict() for port in self.inputs],
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": list(self.outputs),
            "scales": {name: (tuple(float(entry) for entry in spec) if isinstance(spec, tuple)
                              else float(spec))
                       for name, spec in self.scales.items()},
        }

    @classmethod
    def from_dict(cls, value: Any, location: str = "integer-graph") -> IntModel:
        obj = fields(value, location, {"name", "graph_digest", "calibration_digest", "scheme",
                                       "rounding", "inputs", "nodes", "outputs", "scales"})
        name = string(obj["name"], member(location, "name"))
        graph_digest = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        calibration_digest = digest_text(obj["calibration_digest"], member(location, "calibration_digest"))
        enum_text(obj["scheme"], member(location, "scheme"), (SCHEME,))
        enum_text(obj["rounding"], member(location, "rounding"), (ROUNDING,))
        ports_path = member(location, "inputs")
        nodes_path = member(location, "nodes")
        raw_inputs = array(obj["inputs"], ports_path, minimum=1)
        raw_nodes = array(obj["nodes"], nodes_path)
        if len(raw_inputs) + len(raw_nodes) > MAX_SIGNALS:
            fail("capacity", location, f"limit is {MAX_SIGNALS} signals")
        ports = tuple(Port.from_dict(item, member(ports_path, index))
                      for index, item in enumerate(raw_inputs))
        unique(tuple(port.name for port in ports), ports_path)
        widths = {port.name: port.width for port in ports}
        nodes = []
        for index, item in enumerate(raw_nodes):
            node = IntNode.from_dict(item, member(nodes_path, index), widths)
            widths[node.name] = node.width
            nodes.append(node)
        outputs_path = member(location, "outputs")
        raw_outputs = array(obj["outputs"], outputs_path, minimum=1)
        outputs = tuple(identifier(item, member(outputs_path, index))
                        for index, item in enumerate(raw_outputs))
        unique(outputs, outputs_path)
        for output in outputs:
            if output not in widths:
                fail("reference", outputs_path, output)
        scales_path = member(location, "scales")
        raw_scales = fields(obj["scales"], scales_path, set(widths))
        exact_keys(raw_scales, set(widths), scales_path)
        # Length/cross-layout checks run in validate_layout so Add-side
        # mismatches can name left/right/output consistently.
        scales = {
            item: read_scale_spec(raw_scales[item], member(scales_path, item))
            for item in widths
        }
        ordered_nodes = tuple(nodes)
        widths_view = MappingProxyType(widths)
        scales_view = MappingProxyType(scales)
        draft = cls(name, graph_digest, calibration_digest, ports, ordered_nodes, outputs,
                    scales_view, widths_view, "")
        draft.validate_layout()
        return cls(name, graph_digest, calibration_digest, ports, ordered_nodes, outputs,
                   scales_view, widths_view, content_digest(draft.to_dict()))
