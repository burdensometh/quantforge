
"""Product entry points for persisting graphs, calibration and models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..calibrate import Calibration, CalibrationSession
from ..calibrate.reuse import ReusePlan, build_reused_state, feed_identity_file, plan_reuse
from ..calibrate.reuse import retained_from_state
from ..graph.contracts import content_digest, fail
from ..graph.model import Graph
from ..quant import IntModel
from .io import WriteHook, read_document, read_envelope, write_document, write_envelope
from .lock import locked_target

MODEL = "quantforge.int8-model"
CALIBRATION = "quantforge.calibration"
CALIBRATION_VERSION = 2


def load_graph(path: str | Path) -> Graph:
    return Graph.from_dict(read_document(path))


def save_graph(path: str | Path, graph: Graph, *, hook: WriteHook | None = None) -> str:
    write_document(path, graph.to_dict(), hook=hook)
    return graph.digest


def save_model(path: str | Path, model: IntModel, *, hook: WriteHook | None = None) -> str:
    return write_envelope(path, MODEL, model.to_dict(), hook=hook)


def load_model(path: str | Path) -> IntModel:
    wire = read_envelope(path, MODEL, versions=(1,))
    model = IntModel.from_dict(wire.payload)
    if wire.digest != model.digest:
        fail("canonical-form", str(path), "integer graph requires canonical values")
    return model


def save_calibration(path: str | Path, state: Calibration, *,
                     hook: WriteHook | None = None) -> str:
    return write_envelope(path, CALIBRATION, state.to_dict(), hook=hook,
                          version=CALIBRATION_VERSION)


def _calibration_from_envelope(wire, path: str | Path,
                               graph: Graph | None) -> Calibration:
    if wire.version == 1:
        if graph is None:
            fail("graph-identity", str(path),
                 "a version 1 calibration needs its source graph to verify identity")
        state = Calibration.from_v1_dict(wire.payload, graph, "calibration")
        # The v1 envelope authenticates the original whole-graph payload;
        # the upgraded state carries additional provenance identities.
        if content_digest(wire.payload) != wire.digest:
            fail("canonical-form", str(path), "calibration requires canonical values")
    else:
        state = Calibration.from_dict(wire.payload)
        if graph is not None and state.graph_digest != graph.digest:
            fail("graph-identity", "calibration", "statistics belong to a different graph")
        if wire.digest != state.digest:
            fail("canonical-form", str(path), "calibration requires canonical values")
    return state


def load_calibration(path: str | Path, graph: Graph | None = None) -> Calibration:
    wire = read_envelope(path, CALIBRATION, versions=(1, 2))
    return _calibration_from_envelope(wire, path, graph)


def load_calibration_cache(path: str | Path, graph: Graph) -> Calibration:
    """Load a cache for cross-graph reuse planning.

    Whole-graph v1 caches are verified against the target graph and can
    only back same-graph reuse. Per-signal v2 caches load without an
    identity check because the reuse planner matches every entry by its
    recorded provenance.
    """
    wire = read_envelope(path, CALIBRATION, versions=(1, 2))
    return _calibration_from_envelope(wire, path, graph if wire.version == 1 else None)


@dataclass(frozen=True, slots=True)
class MigrationResult:
    source: str
    destination: str
    source_version: int
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "destination": self.destination,
            "source_version": self.source_version,
            "digest": self.digest,
        }


def migrate_calibration(source: str | Path, destination: str | Path, graph: Graph,
                        *, hook: WriteHook | None = None) -> MigrationResult:
    """Upgrade a v1 calibration cache to the per-signal v2 format.

    The source file is never modified: the v2 document is fully staged and
    published with an atomic replacement, so an interruption leaves the
    readable v1 cache in place. Retrying from the same v1 source rebuilds
    the identical v2 payload and digest.
    """
    source_target = Path(source).resolve()
    destination_target = Path(destination).resolve()
    if source_target == destination_target:
        fail("path-conflict", str(destination), "migration needs a separate destination")
    if destination_target.exists() and source_target.exists() \
            and destination_target.samefile(source_target):
        fail("path-conflict", str(destination), "destination aliases the v1 source")
    wire = read_envelope(source_target, CALIBRATION, versions=(1, 2))
    if wire.version == CALIBRATION_VERSION:
        state = Calibration.from_dict(wire.payload)
        if state.graph_digest != graph.digest:
            fail("graph-identity", "calibration", "statistics belong to a different graph")
    else:
        state = Calibration.from_v1_dict(wire.payload, graph, "calibration")
    digest = save_calibration(destination_target, state, hook=hook)
    return MigrationResult(str(source_target), str(destination_target), wire.version, digest)


def open_checkpoint(path: str | Path, graph: Graph, *,
                    resume: bool = False, hook: WriteHook | None = None,
                    reuse_path: str | Path | None = None,
                    samples_path: str | Path | None = None) -> CalibrationSession:
    target = Path(path).resolve()
    partial_resume = False
    with locked_target(target):
        if reuse_path is not None:
            if resume:
                fail("argument", "calibrate", "reuse starts a fresh checkpoint, not a resume")
            if target.exists():
                fail("checkpoint", str(target), "use a new file or explicitly resume")
            # A v1 cache only carries whole-graph identity, so verifying it
            # requires the target graph. A v2 cache binds entries to
            # per-signal provenance and is intentionally readable across
            # graphs; the reuse planner decides which entries still match.
            cache = load_calibration_cache(reuse_path, graph)
            if samples_path is None:
                fail("argument", "calibrate", "reuse requires the calibration sample feed")
            prefix, count = feed_identity_file(graph, samples_path)
            plan = plan_reuse(graph, cache, prefix=prefix, samples=count)
            state = build_reused_state(graph, cache, plan)
            save_calibration(target, state, hook=hook)
        elif resume:
            if not target.exists():
                fail("checkpoint", str(target), "no existing checkpoint")
            state = load_calibration(target)
            if state.frozen:
                fail("frozen", str(target), "cannot resume a frozen checkpoint")
            retained = retained_from_state(graph, state)
            if retained:
                # Reconstruct the reuse plan from the persisted partial
                # state so retained evidence keeps being preserved.
                partial_resume = True
                stale = tuple(name for name in graph.signal_names if name not in set(retained))
                plan = ReusePlan(state.version, state.graph_digest == graph.digest, False,
                                 retained, stale, (), tuple(
                                     node.name for node in graph.nodes if node.weights is not None))
            else:
                state.check_graph(graph)
                plan = None
        else:
            if target.exists():
                fail("checkpoint", str(target), "use a new file or explicitly resume")
            state = Calibration.new(graph)
            save_calibration(target, state, hook=hook)
            plan = None
    generation = state.digest

    def commit(next_state: Calibration) -> None:
        nonlocal generation
        with locked_target(target):
            latest = load_calibration(target)
            if latest.digest != generation:
                fail("checkpoint-changed", str(target), "reopen before writing more samples")
            generation = save_calibration(target, next_state, hook=hook)

    if plan is None:
        return CalibrationSession(graph, state, commit=commit)
    # The initial reuse checkpoint starts from an unvalidated collecting
    # seed; a resumed checkpoint already contains partially re-observed
    # rows and is validated as a partial state.
    return CalibrationSession(graph, state, commit=commit, plan=plan, partial=partial_resume)
