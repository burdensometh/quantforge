
"""Product entry points for persisting graphs, calibration and models."""

from __future__ import annotations

from pathlib import Path

from ..calibrate import Calibration, CalibrationSession
from ..graph.contracts import fail
from ..graph.execute import DENSE_V1, check_dense_rounding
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


def open_checkpoint(path: str | Path, graph: Graph, *,
                    resume: bool = False, hook: WriteHook | None = None,
                    dense_rounding: str | None = None) -> CalibrationSession:
    target = Path(path).resolve()
    with locked_target(target):
        if resume:
            if not target.exists():
                fail("checkpoint", str(target), "no existing checkpoint")
            state = load_calibration(target, graph)
            if state.frozen:
                fail("frozen", str(target), "cannot resume a frozen checkpoint")
            if dense_rounding is not None:
                dense_rounding = check_dense_rounding(dense_rounding)
                if dense_rounding != state.dense_rounding:
                    fail("dense-rounding", str(target),
                         f"requested {dense_rounding!r} but the checkpoint uses "
                         f"{state.dense_rounding!r}")
        else:
            if target.exists():
                fail("checkpoint", str(target), "use a new file or explicitly resume")
            regime = DENSE_V1 if dense_rounding is None else check_dense_rounding(dense_rounding)
            state = Calibration.new(graph, regime)
            save_calibration(target, state, hook=hook)
    generation = state.digest

    def commit(next_state: Calibration) -> None:
        nonlocal generation
        with locked_target(target):
            latest = load_calibration(target)
            if latest.digest != generation:
                fail("checkpoint-changed", str(target), "reopen before writing more samples")
            generation = save_calibration(target, next_state, hook=hook)

    return CalibrationSession(graph, state, commit=commit,
                              dense_rounding=state.dense_rounding)
