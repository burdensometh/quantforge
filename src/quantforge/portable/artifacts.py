
"""Product entry points for persisting graphs, calibration and models."""

from __future__ import annotations

from pathlib import Path

from ..calibrate import Calibration, CalibrationSession
from ..calibrate.scope import topology_digest, weights_digest
from ..calibrate.supplement import build_supplement
from ..graph.contracts import fail
from ..graph.model import Graph
from ..quant import IntModel
from .io import WriteHook, read_document, read_envelope, write_document, write_envelope
from .lock import locked_target

MODEL = "quantforge.int8-model"
CALIBRATION = "quantforge.calibration"


def load_graph(path: str | Path) -> Graph:
    return Graph.from_dict(read_document(path))


def save_graph(path: str | Path, graph: Graph, *, hook: WriteHook | None = None) -> str:
    write_document(path, graph.to_dict(), hook=hook)
    return graph.digest


def save_model(path: str | Path, model: IntModel, *, hook: WriteHook | None = None) -> str:
    return write_envelope(path, MODEL, model.to_dict(), hook=hook)


def load_model(path: str | Path) -> IntModel:
    wire = read_envelope(path, MODEL)
    model = IntModel.from_dict(wire.payload)
    if wire.digest != model.digest:
        fail("canonical-form", str(path), "integer graph requires canonical values")
    return model


def save_calibration(path: str | Path, state: Calibration, *,
                     hook: WriteHook | None = None) -> str:
    return write_envelope(path, CALIBRATION, state.to_dict(), hook=hook)


def load_calibration(path: str | Path, graph: Graph | None = None) -> Calibration:
    wire = read_envelope(path, CALIBRATION)
    state = Calibration.from_dict(wire.payload)
    if wire.digest != state.digest:
        fail("canonical-form", str(path), "calibration requires canonical values")
    if graph is not None:
        state.check_graph(graph)
    return state


def _check_supplement_source(graph: Graph, state: Calibration) -> None:
    info = state.supplement
    assert info is not None
    if topology_digest(graph) != info.topology:
        fail("topology-mismatch", "supplement", "the graph wiring differs from the frozen base")
    if weights_digest(graph) != info.weights:
        fail("weight-mismatch", "supplement", "Dense coefficients differ from the frozen base")


def open_checkpoint(path: str | Path, graph: Graph, *,
                    resume: bool = False, hook: WriteHook | None = None,
                    base: str | Path | None = None,
                    outputs: tuple[str, ...] | None = None,
                    generation: str | None = None) -> CalibrationSession:
    target = Path(path).resolve()
    if resume:
        if base is not None or outputs is not None:
            fail("argument", "checkpoint", "resume and supplement are exclusive")
        with locked_target(target):
            if not target.exists():
                fail("checkpoint", str(target), "no existing checkpoint")
            state = load_calibration(target)
            if state.frozen:
                fail("frozen", str(target), "cannot resume a frozen checkpoint")
            if state.supplement is not None:
                _check_supplement_source(graph, state)
                if generation is not None and generation != state.supplement.base:
                    fail("lineage", str(target), "resume requested a different base generation")
            state.check_graph(graph)
    elif base is not None or outputs is not None:
        if base is None or outputs is None:
            fail("argument", "checkpoint", "a supplement needs a frozen base and selected outputs")
        if target.exists():
            fail("checkpoint", str(target), "use a new file for a supplement")
        source = load_calibration(base, graph)
        with locked_target(target):
            state = build_supplement(graph, source, outputs)
            save_calibration(target, state, hook=hook)
    else:
        with locked_target(target):
            if target.exists():
                fail("checkpoint", str(target), "use a new file or explicitly resume")
            state = Calibration.new(graph)
            save_calibration(target, state, hook=hook)
    generation = state.digest

    def commit(next_state: Calibration) -> None:
        nonlocal generation
        with locked_target(target):
            latest = load_calibration(target)
            if latest.digest != generation:
                fail("checkpoint-changed", str(target), "reopen before writing more samples")
            generation = save_calibration(target, next_state, hook=hook)

    return CalibrationSession(graph, state, commit=commit)
