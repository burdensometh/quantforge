"""Per-signal provenance identities for reusable calibration evidence.

A provenance digest identifies everything that determines the values a
signal can take during floating evaluation:

* for a graph input, the declared input identity (its port name and width);
* for a produced signal, the operator contract (op, arity, input order),
  the provenance of every input ancestor, and for Dense the canonical
  coefficients, bias and physical layout.

Two signals with equal provenance therefore have equivalent input
ancestors, weights, layout and operator contracts. A cached range may be
reused for a signal only when the calibration data identity matches as
well. Any change to a producer or one of its ancestors changes the
provenance of that signal and of every downstream consumer, which forces
re-observation of the affected subtree.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from .contracts import content_digest
from .model import Graph, Node


def _node_contract(node: Node, parent_provenance: Mapping[str, str]) -> dict[str, object]:
    contract: dict[str, object] = {
        "op": node.op,
        "inputs": [
            {"signal": name, "provenance": parent_provenance[name]}
            for name in node.inputs
        ],
    }
    if node.weights is not None:
        weights = node.weights
        contract["dense"] = {
            "layout": weights.layout,
            "rows": [list(row) for row in weights.rows],
            "bias": list(node.bias),
        }
    return contract


def provenance_map(graph: Graph) -> Mapping[str, str]:
    """Return the provenance digest of every signal in declaration order."""
    result: dict[str, str] = {}
    for port in graph.inputs:
        result[port.name] = content_digest({
            "kind": "input",
            "port": port.to_dict(),
        })
    for node in graph.nodes:
        result[node.name] = content_digest({
            "kind": "node",
            "contract": _node_contract(node, MappingProxyType(result)),
        })
    return MappingProxyType(result)


def weight_provenance(node: Node, parent_provenance: Mapping[str, str]) -> str:
    """Provenance identity for the Dense weight ranges attached to a node."""
    return content_digest({
        "kind": "dense-weights",
        "node": node.name,
        "contract": _node_contract(node, parent_provenance),
    })
