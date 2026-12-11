"""Correlating a feature store against a pass's hypotheses into per-pixel maps.

For each block of pixel features in a
:class:`~panther_em.search.featurization.store.FeatureStore`, a correlation is one
contraction (CGEMM) of the features with the prepared weights of a batch of
hypotheses (``(plane, template)`` pairs), giving an angular-frequency spectrum,
followed by one reduction: the inverse real FFT over the in-plane angle ``psi`` and
the running maximum, its hypothesis and the moments, accumulated into
:class:`~panther_em.search.correlation.maps.StageMaps`. The full correlogram is never
stored.

:class:`Correlator` is created once per
:class:`~panther_em.search.searcher.Searcher` and reused across passes, stages and
micrographs, so everything that is costly to build lives on it:

* the prepared weights (:meth:`Correlator.prepared`): each engine's B operand of a
  ``(k, m)`` run and hypothesis batch. They do not depend on the image, so they are
  shared by every plane, stage and micrograph, under a byte-budgeted LRU cache;
* the hypothesis loops (:meth:`Correlator.loop_for`): built once per
  :class:`~panther_em.search.correlation.loop.LoopPlan` signature and, on CUDA,
  captured as graphs in a shared pool;
* the closed-form moment forms used by local passes, and the compute stream.

There are two entry points:

* :meth:`Correlator.run` correlates every pixel column of the store against all of
  the pass's hypotheses (dense stages);
* :meth:`Correlator.run_local` correlates each column only against the
  orientations in its own neighborhood (:mod:`.local`), with mean and variance
  over the full hypothesis set from the closed-form moments.
"""

from __future__ import annotations

import contextlib
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import torch

from panther_em.search.correlation.local import correlate_local
from panther_em.search.correlation.loop import HypLoop
from panther_em.search.correlation.maps import StageMaps
from panther_em.search.correlation.moments import MomentForms
from panther_em.search.correlation.reduction import make_block_stats

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterator, Mapping

    from panther_em.search.correlation.contraction import ContractionEngine
    from panther_em.search.correlation.layout import FeatureLayout, KRun
    from panther_em.search.correlation.local import LocalWork
    from panther_em.search.correlation.loop import LoopPlan, Prepared
    from panther_em.search.featurization.store import FeatureStore
    from panther_em.search.hypotheses import HypBatch
    from panther_em.search.weights import WeightSource


class _ByteLRU:
    """Insertion-ordered tensor cache with a byte budget (``None`` = unbounded)."""

    def __init__(self, budget: int | None) -> None:
        self.budget = budget
        self._items: OrderedDict[Hashable, torch.Tensor] = OrderedDict()
        self.nbytes = 0

    def get(self, key: Hashable) -> torch.Tensor | None:
        t = self._items.get(key)
        if t is not None:
            self._items.move_to_end(key)
        return t

    def put(self, key: Hashable, value: torch.Tensor) -> None:
        """Insert ``value``, evicting the least recently used entries over budget."""
        old = self._items.pop(key, None)
        if old is not None:
            self.nbytes -= old.numel() * old.element_size()
        self._items[key] = value
        self.nbytes += value.numel() * value.element_size()
        if self.budget is None:
            return
        while self.nbytes > self.budget and len(self._items) > 1:
            _, evicted = self._items.popitem(last=False)  # never the newest entry
            self.nbytes -= evicted.numel() * evicted.element_size()

    def clear(self) -> None:
        self._items.clear()
        self.nbytes = 0


class Correlator:
    """Long-lived correlation resources shared by every pass and image set.

    Parameters
    ----------
    device : torch.device or str
        The compute device.
    weights : WeightSource
        Backs the prepared-weight cache.
    prepared_budget : int, optional
        Byte budget of the prepared-weight cache (``None`` = unbounded).

    Attributes
    ----------
    compute : torch.cuda.Stream or None
        The stream the block loop runs on (CUDA only).
    loops : dict
        Captured or eager hypothesis loops keyed by ``LoopPlan.signature``.
    forms : dict
        Closed-form moment forms keyed by layout, engine, template set and ``n_psi``.
    """

    def __init__(
        self,
        device: torch.device | str,
        weights: WeightSource,
        *,
        prepared_budget: int | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.weights = weights
        self._prepared = _ByteLRU(prepared_budget)
        # the last scaled moment forms: (key, the scale tensor they were built for)
        self._scaled_forms: tuple[tuple, torch.Tensor, MomentForms] | None = None
        self.loops: dict[tuple, HypLoop] = {}
        self.forms: dict[tuple, MomentForms] = {}
        is_cuda = self.device.type == "cuda"
        self.graph_pool: Any = torch.cuda.graph_pool_handle() if is_cuda else None
        self.compute: torch.cuda.Stream | None = None
        if is_cuda:
            self.compute = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]

    # -- prepared weights --------------------------------------------------------

    @staticmethod
    def prepared_key(
        layout: FeatureLayout,
        run: KRun,
        batch: HypBatch,
        engine: ContractionEngine,
        rows_key: Hashable,
    ) -> tuple:
        """Cache key of one prepared B operand."""
        parts = tuple(
            (layout.rectangles[p.rect], p.m_start, p.m_stop) for p in run.parts
        )
        return (
            parts,
            run.k_start,
            run.k_stop,
            engine.precision,
            rows_key,
            batch.j0,
            batch.j1,
        )

    def prepared(
        self,
        layout: FeatureLayout,
        run: KRun,
        batch: HypBatch,
        engine: ContractionEngine,
        template_rows: torch.Tensor | None = None,
        rows_key: Hashable = None,
    ) -> torch.Tensor:
        """The engine's B operand of ``run`` for hypotheses ``batch.j0:batch.j1``.

        Entries are shared across defocus planes (weights do not depend on the
        image), across stages that reuse a run, and across image sets.
        """
        key = self.prepared_key(layout, run, batch, engine, rows_key)
        cached = self._prepared.get(key)
        if cached is not None:
            return cached
        source = self.weights
        rows = (
            torch.arange(batch.j0, batch.j1, device=source.device)
            if template_rows is None
            else template_rows.to(source.device)[batch.j0 : batch.j1]
        )
        parts = []
        for part in run.parts:
            sub = (
                run.k_start,
                part.m_start,
                run.k_stop - run.k_start,
                part.m_stop - part.m_start,
            )
            parts.append(engine.prepare_weights(source.block(sub, rows)))
        operand = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        self._prepared.put(key, operand)
        return operand

    @property
    def prepared_bytes(self) -> int:
        """Bytes held by the prepared-weight cache."""
        return self._prepared.nbytes

    # -- loops and execution -----------------------------------------------------

    def loop_for(
        self,
        plan: LoopPlan,
        prepared: Prepared,
        example: Mapping[int, torch.Tensor],
        *,
        modulated: bool = False,
    ) -> HypLoop:
        """The hypothesis loop for ``plan``, built (captured) once per signature.

        ``modulated`` loops reduce under a psi modulation (a separate loop: a captured
        graph bakes in which reduction runs).
        """
        key = (plan.signature, bool(modulated))
        loop = self.loops.get(key)
        if loop is None:
            stats = make_block_stats(
                plan.spectrum, fused=plan.fused, modulated=modulated
            )
            loop = HypLoop.build(plan, prepared, stats, example, pool=self.graph_pool)
            self.loops[key] = loop
        return loop

    @torch.no_grad()
    def run(
        self,
        store: FeatureStore,
        plan: LoopPlan,
        *,
        progress: Callable[[int], None] | None = None,
        scale: torch.Tensor | None = None,
        modulation: torch.Tensor | None = None,
    ) -> StageMaps:
        """Reduce every block of ``store`` for ``plan``; ``progress(n_pixels_done)``.

        ``scale (D, N)`` multiplies every hypothesis's correlogram; ``modulation (D, N,
        9)`` (:func:`panther_em.search.normalization.psi_modulation`) further each of
        its psi samples before the maximum.
        """
        hyps = plan.hyps
        hyp_scale = (
            None
            if scale is None
            else hyps.select(scale).reshape(-1).to(self.device, torch.float32)
        )
        psi_mod = (
            None
            if modulation is None
            else hyps.select(modulation)
            .reshape(-1, int(modulation.shape[-1]))
            .T.contiguous()
            .to(self.device, torch.float32)
        )
        rows = hyps.template_rows(self.device) if not hyps.is_contiguous else None
        rows_key = hyps.template_signature if rows is not None else None
        prepared = {
            (run_index, batch_index): self.prepared(
                plan.layout, run, batch, plan.engine, rows, rows_key
            )
            for run_index, run in enumerate(plan.layout.k_runs)
            for batch_index, batch in enumerate(hyps.batches)
        }
        maps = StageMaps.empty(store.n_pixels, self.device, hyps.n_evaluated)
        targets = maps.as_targets()
        loop = None
        with self._on_compute():
            for block in store.blocks(plan.groups):
                if loop is None:
                    loop = self.loop_for(
                        plan, prepared, block.operands, modulated=psi_mod is not None
                    )
                    loop.stats.set_scale(hyp_scale, psi_mod)
                loop.run(block.operands, block.n_valid)
                start, n_valid = block.col_range[0], block.n_valid
                loop.stats.finalize_into(targets, start, n_valid)
                if progress is not None:
                    progress(block.n_valid)
        return maps

    @contextlib.contextmanager
    def _on_compute(self) -> Iterator[None]:
        """Run the body on the compute stream, between the caller's work around it."""
        if self.compute is None:
            yield
            return
        caller = torch.cuda.current_stream(self.device)
        self.compute.wait_stream(caller)
        with torch.cuda.stream(self.compute):
            yield
        caller.wait_stream(self.compute)

    # -- local passes ------------------------------------------------------------

    def moment_forms(
        self, plan: LoopPlan, scale: torch.Tensor | None = None
    ) -> MomentForms:
        """The closed-form moments of ``plan``'s template set (built once, cached)."""
        hyps = plan.hyps
        key: tuple = (
            plan.layout.rectangles,
            plan.engine.precision,
            hyps.template_signature,
            plan.stage.n_psi,
        )
        if scale is not None:
            key = (*key, hyps.defocus_planes())
            last = self._scaled_forms
            if last is not None and last[0] == key and last[1] is scale:
                return last[2]
            forms = MomentForms.build(
                self.weights,
                plan.layout,
                plan.engine,
                plan.stage.n_psi,
                template_rows=None if hyps.is_contiguous else hyps.template_rows(),
                plane_scale=hyps.select(scale),
            )
            self._scaled_forms = (key, scale, forms)
            return forms
        cached = self.forms.get(key)
        if cached is None:
            cached = MomentForms.build(
                self.weights,
                plan.layout,
                plan.engine,
                plan.stage.n_psi,
                template_rows=None if hyps.is_contiguous else hyps.template_rows(),
            )
            self.forms[key] = cached
        return cached

    @torch.no_grad()
    def run_local(
        self,
        store: FeatureStore,
        plan: LoopPlan,
        work: LocalWork,
        *,
        chunk_bytes: int,
        progress: Callable[[int], None] | None = None,
        scale: torch.Tensor | None = None,
        modulation: torch.Tensor | None = None,
    ) -> StageMaps:
        """Score every column of ``store`` over its group's hypotheses only.

        ``scale`` and ``modulation`` as in :meth:`run` (the moment forms take
        ``scale`` alone).
        """
        forms = self.moment_forms(plan, scale)
        maps = StageMaps.empty(store.n_pixels, self.device, plan.hyps.n_evaluated)
        with self._on_compute():
            correlate_local(
                store,
                plan,
                work,
                self.weights,
                forms,
                chunk_bytes=chunk_bytes,
                progress=progress,
                out=maps,
                scale=None if scale is None else plan.hyps.select(scale),
                modulation=None if modulation is None else plan.hyps.select(modulation),
            )
        return maps

    def release(self) -> None:
        """Drop cached loops, prepared weights and moment forms."""
        self.loops.clear()
        self._prepared.clear()
        self.forms.clear()
        self._scaled_forms = None
