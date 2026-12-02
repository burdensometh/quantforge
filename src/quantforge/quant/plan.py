
"""Prepare reusable per-operator integer scale conversions.

A Dense node streams its coefficient table in rectangular tiles.  The tile
is bounded by the caller's temporary workspace budget in bytes so that one
sample never materializes the whole product table at once.  Integer sums,
nearest-even requantization and saturation counters are unaffected by the
tiling because every accumulator is kept as an exact Python integer.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..graph.contracts import fail
from .model import IntModel, IntNode
from .numeric import AddRatio, Ratio

# Conservative per-cell cost of a live product: the int object, its slot in
# the product list, and the two input/coefficient slice references that
# produced it.
CELL_BYTES = 64
PACKET_OVERHEAD_BYTES = 256
DEFAULT_WORKSPACE_BYTES = 64 * 1024
MINIMUM_WORKSPACE_BYTES = PACKET_OVERHEAD_BYTES + CELL_BYTES


@dataclass(frozen=True, slots=True)
class DenseTile:
    rows: int
    columns: int
    workspace_bytes: int

    def to_dict(self) -> dict[str, int]:
        return {"rows": self.rows, "columns": self.columns,
                "workspace_bytes": self.workspace_bytes}


@dataclass(frozen=True, slots=True)
class Step:
    node: IntNode
    ratios: tuple[Ratio, ...] = ()
    add_ratio: AddRatio | None = None
    tile: DenseTile | None = None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    model: IntModel
    steps: tuple[Step, ...]

    @property
    def dense_workspace_bytes(self) -> int:
        return max((step.tile.workspace_bytes for step in self.steps
                    if step.tile is not None), default=0)


def _budget(workspace_bytes: int | None) -> int:
    if workspace_bytes is None:
        return DEFAULT_WORKSPACE_BYTES
    if type(workspace_bytes) is not int or workspace_bytes < 0:
        fail("workspace", "plan", "workspace_bytes must be a nonnegative integer")
    return workspace_bytes


def _require_budget(model: IntModel, workspace_bytes: int) -> None:
    short = [node.name for node in model.nodes
             if node.dense is not None and workspace_bytes < MINIMUM_WORKSPACE_BYTES]
    if short:
        fail("workspace", "plan",
             f"a {workspace_bytes}-byte workspace budget cannot execute Dense "
             f"layer(s) {', '.join(short)}; each needs at least "
             f"{MINIMUM_WORKSPACE_BYTES} bytes")


def choose_tile(name: str, input_width: int, output_width: int,
                workspace_bytes: int) -> DenseTile:
    """Pick the widest rectangular Dense tile that fits the byte budget.

    The tile never exceeds either matrix dimension, so odd input or output
    widths simply leave a ragged final tile.
    """
    available = workspace_bytes - PACKET_OVERHEAD_BYTES
    cells = available // CELL_BYTES
    if cells < 1:
        fail("workspace", f"plan.{name}",
             f"Dense layer {name} needs at least {MINIMUM_WORKSPACE_BYTES} "
             f"temporary workspace bytes, budget is {workspace_bytes}")
    columns = min(input_width, cells)
    rows = max(1, min(output_width, cells // columns))
    used = PACKET_OVERHEAD_BYTES + rows * columns * CELL_BYTES
    return DenseTile(rows, columns, used)


def prepare(model: IntModel, *, workspace_bytes: int | None = None) -> ExecutionPlan:
    budget = _budget(workspace_bytes)
    _require_budget(model, budget)
    units = model.scales
    steps = []
    for node in model.nodes:
        target = units[node.name]
        sources = tuple(units[name] for name in node.inputs)
        if node.op == "dense":
            if node.dense is None:
                fail("missing", f"plan.{node.name}", "dense parameters")
            ratios = tuple(Ratio.between(sources[0], target, scale)
                           for scale in node.dense.weight_scales)
            tile = choose_tile(node.name, len(node.dense.weights[0]), len(node.dense.weights),
                               budget)
            steps.append(Step(node, ratios, tile=tile))
        elif node.op == "add":
            steps.append(Step(node, add_ratio=AddRatio.between(*sources, target)))
        else:
            steps.append(Step(node, tuple(Ratio.between(unit, target) for unit in sources)))
    return ExecutionPlan(model, tuple(steps))
