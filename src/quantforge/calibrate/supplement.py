"""Start a frozen calibration supplement for selected outputs.

The supplement keeps the accepted prefix and every frozen range of the
base generation.  Only signals in the selection's exclusive scope may
accumulate new observations; everything else retains its original range
and sample count.  The base artifact is never modified, so the original
generation can still be inspected, compiled and replayed.
"""

from __future__ import annotations

from types import MappingProxyType

from ..graph.contracts import fail
from ..graph.model import Graph
from .scope import SupplementInfo, select_scope
from .state import Calibration


def build_supplement(graph: Graph, base: Calibration,
                     outputs: tuple[str, ...]) -> Calibration:
    """Return a collecting state that extends ``base`` for ``outputs``."""
    if base.supplement is not None:
        fail("lineage", "supplement", "supplement a frozen calibration, not another supplement")
    base.require_frozen(graph)
    scope = select_scope(graph, outputs)
    if not scope.extended:
        fail("selection", "supplement.outputs", "the selected outputs have no exclusive ancestors")
    info = SupplementInfo.for_graph(graph, base.digest, scope)
    rows = MappingProxyType({name: base.samples for name in graph.signal_names})
    return Calibration(base.graph_digest, "collecting", base.samples, base.prefix,
                       base.signals, base.weights, rows, info)
