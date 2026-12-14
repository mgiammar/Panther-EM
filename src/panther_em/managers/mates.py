"""Program ``mates``: keep each peak's best refined symmetry mate.

A point-group search scores only the asymmetric unit, as if every symmetry mate
``g R`` of a pose projected identically. A template that is only nearly symmetric
(non-crystallographic axes of an atomic model, a domain placed differently in each
copy) scores the mates differently, and refinement's local window around one mate
cannot reach the others. So ``export`` with ``mates`` sets up every mate's
refinement (:data:`~panther_em.symmetry.MATE_MODES`): ``pose`` writes every particle
once per mate at ``g R`` (:func:`~.leopard.with_mates`), refined once (one CSV);
``template`` writes each particle once and the turned templates, and the stack is
refined once per template (one CSV per mate, in mate order; refined pose ``R*`` with
mate ``j``'s template is ``g_j R*`` for the template itself, and its rows are
reported so). This program reduces the refinements to one row per particle:

1. per ``panther_peak_id``, the mate with the highest refined score;
2. non-maximum suppression at ``peak_radius`` over the refined positions of each
   micrograph, highest score first: refined positions of neighbouring peaks can
   converge, and a lower peak within ``peak_radius`` of a higher one is dropped.

Its threshold comes from the null's ``refine: {mates: true}``, which models the same
maximum over the mates' windows. A stack exported without mates (one mate per peak)
goes through step 2 alone.

Outputs: ``output`` (CSV), the best mate's row of Leopard-EM's refinement for each kept
peak (poses for the original template), plus the stack's ``panther_*`` columns
(Leopard-EM does not keep them), ``panther_n_mates`` and
``panther_mate_<j>_<score>``, every mate's refined score; and ``<output stem>.json``,
the config and the counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import roma
import torch
from leopard_em.pydantic_models.data_structures.particle_stack import (
    ParticleStackHDF5,
)
from pydantic import Field, field_validator

from panther_em.managers._common import ProgramConfig, read_attr
from panther_em.symmetry import PointGroup

PEAK = "panther_peak_id"
MATE = "panther_mate"
POSES = (("phi", "theta", "psi"), ("refined_phi", "refined_theta", "refined_psi"))


class MatesConfig(ProgramConfig):
    """Configuration of :func:`run`.

    Parameters
    ----------
    stack : Path
        The particle stack ``export`` wrote (``mates: true`` for every mate).
    refined : list of Path
        Leopard-EM refine_template's output CSV of that stack: one (``mates: pose``
        or none), or one per mate in mate order, each refined with that mate's
        template (``mates: template``; the stack records the mode and templates).
    output : Path
        The reduced table (CSV); a JSON report goes next to it.
    peak_radius : float
        Minimum distance between two kept peaks on one micrograph, pixels (the
        export's). Default 10.
    score : str
        The refined score compared. Default ``"refined_scaled_mip"``.
    positions : tuple of str
        The refined centre columns, ``(y, x)``. Default Leopard-EM's refined centres.
    """

    program: ClassVar[str] = "mates"

    stack: Path
    refined: list[Path] = Field(min_length=1)
    output: Path
    peak_radius: float = Field(default=10.0, gt=0)
    score: str = "refined_scaled_mip"
    positions: tuple[str, str] = ("refined_pos_y_img", "refined_pos_x_img")

    @field_validator("refined", mode="before")
    @classmethod
    def _one_or_more(cls, value: object) -> object:
        return [value] if isinstance(value, str | Path) else value


def turned_refinements(
    refinements: list[pd.DataFrame], symmetry: str | PointGroup
) -> pd.DataFrame:
    """One table of a stack's refinements with each mate's turned template.

    Refinement ``j`` used mate ``j``'s template ``V_g(y) = V(g y)``, so its poses ``R``
    (the exported and the refined) are ``g R`` for the template itself; they are
    reported so, and each row gets its ``panther_mate``.
    """
    group = PointGroup.parse(symmetry)
    if len(refinements) != group.order:
        raise ValueError(
            f"{group.name} has {group.order} mates; got {len(refinements)} refinements"
        )
    out = []
    for j, (table, g) in enumerate(zip(refinements, group.matrices(), strict=True)):
        table = table.copy()
        table[MATE] = j
        if j:
            for columns in POSES:
                if not set(columns) <= set(table.columns):
                    continue
                angles = torch.tensor(table[list(columns)].to_numpy(np.float64))
                rot = roma.euler_to_rotmat("ZYZ", angles, degrees=True)
                turned = roma.rotmat_to_euler("ZYZ", g @ rot, degrees=True).numpy()
                for i, name in enumerate(columns):
                    table[name] = turned[:, i]
        out.append(table)
    return pd.concat(out, ignore_index=True)


def suppress(positions: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept by non-maximum suppression, in decreasing score.

    Highest score first, a point is kept unless it lies within ``radius`` (``<=``)
    of a point already kept.
    """
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    kept: list[int] = []
    for i in order:
        if not kept or np.min(np.hypot(*(pos[kept] - pos[i]).T)) > radius:
            kept.append(int(i))
    return np.asarray(kept, dtype=np.int64)


def reduce_mates(
    stack: pd.DataFrame,
    refined: pd.DataFrame,
    peak_radius: float,
    *,
    score: str = "refined_scaled_mip",
    positions: tuple[str, str] = ("refined_pos_y_img", "refined_pos_x_img"),
    group: str = "micrograph_path",
) -> pd.DataFrame:
    """One row per peak: its best refined mate, after non-maximum suppression.

    Parameters
    ----------
    stack : pandas.DataFrame
        The exported particle stack's table (``particle_index``, ``panther_peak_id``,
        ``panther_mate`` and the other ``panther_*`` columns).
    refined : pandas.DataFrame
        Leopard-EM's refinement of it (``particle_index`` and ``score``); with a
        ``panther_mate`` column, the refinements of one stack with each mate's
        template (:func:`turned_refinements`).
    peak_radius : float
        Suppression radius, pixels, per ``group`` (the micrograph).
    score, positions : str
        The refined score and centre columns.
    group : str
        The column naming each row's micrograph.

    Returns
    -------
    pandas.DataFrame
        The kept peaks in decreasing score: the best mate's refined row, the
        stack's ``panther_*`` columns, ``panther_n_mates`` and every mate's score
        (``panther_mate_<j>_<score>``; NaN for a mate that was not refined).
    """
    extra = [c for c in stack.columns if c.startswith("panther_")]
    if PEAK not in extra or MATE not in extra:
        raise ValueError(
            "the stack has no panther_peak_id / panther_mate (export it with this "
            "Panther-EM)"
        )
    turned = MATE in refined.columns  # one stack, refined with each mate's template
    key = ["particle_index", MATE] if turned else ["particle_index"]
    if refined[key].duplicated().any():
        raise ValueError(f"the refinement repeats a {' / '.join(key)}")
    from_stack = [c for c in extra if not (turned and c == MATE)]
    keep = [c for c in refined.columns if c not in from_stack]
    rows = refined[keep].merge(
        stack[["particle_index", *from_stack]],
        on="particle_index",
        how="left",
        validate="many_to_one" if turned else "one_to_one",
    )
    if rows[PEAK].isna().any():
        raise ValueError("refined particles missing from the stack")
    rows[PEAK] = rows[PEAK].astype(np.int64)
    rows[MATE] = rows[MATE].astype(np.int64)
    rows = rows.sort_values([PEAK, score], ascending=[True, False], kind="stable")
    per_mate = rows.pivot_table(index=PEAK, columns=MATE, values=score, aggfunc="max")
    best = rows.drop_duplicates(PEAK, keep="first").set_index(PEAK)
    best["panther_n_mates"] = rows.groupby(PEAK)[MATE].nunique()
    for mate in per_mate.columns:
        best[f"panther_mate_{int(mate)}_{score}"] = per_mate[mate]
    best = best.reset_index()
    out = []
    for _, sub in best.groupby(group, sort=False):
        kept = suppress(
            sub[list(positions)].to_numpy(), sub[score].to_numpy(), peak_radius
        )
        out.append(sub.iloc[kept])
    if not out:
        return best.iloc[:0]
    reduced = pd.concat(out).sort_values(score, ascending=False, kind="stable")
    return reduced.reset_index(drop=True)


def run(config: MatesConfig) -> pd.DataFrame:
    """Write the reduced table and its report; returns the table."""
    stack = ParticleStackHDF5(hdf5_path=str(config.stack)).get_dataframe_copy()
    raw = read_attr(config.stack, "mates")
    record = json.loads(raw) if raw else {"mode": "pose"}
    tables = [pd.read_csv(p) for p in config.refined]
    if record["mode"] == "template" and record.get("templates"):
        refined = turned_refinements(tables, record["symmetry"])
    elif len(tables) != 1:
        raise ValueError(
            f"a stack exported with mates: {record['mode']} has one refinement; got "
            f"{len(tables)}"
        )
    else:
        refined = tables[0]
    reduced = reduce_mates(
        stack,
        refined,
        config.peak_radius,
        score=config.score,
        positions=config.positions,
    )
    output = Path(config.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.stem}.partial{output.suffix}")
    reduced.to_csv(partial, index=False)
    partial.replace(output)
    wins = reduced[MATE].value_counts().sort_index()
    report = {
        "program": config.program,
        "config": json.loads(config.model_dump_json()),
        "mode": record["mode"],
        "refined_rows": len(refined),
        "peaks": int(stack[PEAK].nunique()),
        "kept": len(reduced),
        "best_mate_counts": {str(int(k)): int(v) for k, v in wins.items()},
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=1))
    return reduced
