from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd

from src.analytics import compute_global_kpis, compute_ifo
from src.config import AppSettings
from src.ingestion import (
    ValidationReport,
    load_assets,
    load_tickets,
    validate_assets,
    validate_tickets,
)
from src.optimizer import (
    SimulationResult,
    build_options,
    compute_roi,
    solve_mckp,
)


@dataclass
class PipelineResult:
    assets: pd.DataFrame
    tickets: pd.DataFrame
    ifo_df: pd.DataFrame
    global_kpis: dict[str, Any]
    asset_validation: ValidationReport
    ticket_validation: ValidationReport
    reference_date: date | datetime | pd.Timestamp


@dataclass
class SimulationExecution:
    status: Literal[
        "success",
        "no_candidates",
        "insufficient_budget",
        "no_interventions_selected",
    ]
    message: str
    simulation: SimulationResult
    min_cost_usd: int
    budget_requested_usd: int


def run_analysis(
    settings: AppSettings,
    reference_date: date | datetime | pd.Timestamp | None = None,
) -> PipelineResult:
    effective_reference_date = (
        date.today() if reference_date is None else reference_date
    )

    raw_assets = load_assets(settings)
    assets, asset_validation = validate_assets(raw_assets)
    valid_asset_ids = set(assets["asset_id"])

    raw_tickets = load_tickets(settings)
    tickets, ticket_validation = validate_tickets(raw_tickets, valid_asset_ids)

    ifo_df = compute_ifo(assets, tickets, settings, effective_reference_date)
    global_kpis = compute_global_kpis(ifo_df)

    return PipelineResult(
        assets=assets,
        tickets=tickets,
        ifo_df=ifo_df,
        global_kpis=global_kpis,
        asset_validation=asset_validation,
        ticket_validation=ticket_validation,
        reference_date=effective_reference_date,
    )


def _simulation_assumptions(
    settings: AppSettings,
    budget_usd: int,
) -> dict[str, Any]:
    return {
        "observation_days": settings.observation_days,
        "recurrence_window_days": settings.recurrence_window_days,
        "min_sample_tickets": settings.min_sample_tickets,
        "ifo_weight_f": settings.ifo_weight_f,
        "ifo_weight_h": settings.ifo_weight_h,
        "ifo_weight_r": settings.ifo_weight_r,
        "ifo_critical_threshold": settings.ifo_critical_threshold,
        "effectiveness_maintenance": settings.effectiveness_maintenance,
        "effectiveness_reimage": settings.effectiveness_reimage,
        "effectiveness_replace": settings.effectiveness_replace,
        "support_hourly_cost_usd": settings.support_hourly_cost_usd,
        "budget_requested_usd": budget_usd,
        "objective": "maximizar horas de soporte recuperadas",
        "roi_is_objective": False,
    }


def _empty_simulation(
    budget_usd: int,
    assumptions: dict[str, Any],
) -> SimulationResult:
    return SimulationResult(
        selected=[],
        total_cost_usd=0,
        total_hours_recovered=0.0,
        budget_used_usd=0,
        budget_remaining_usd=budget_usd,
        roi_per_item=[],
        assumptions=assumptions,
    )


def _reference_cutoff(reference_date: date | datetime | pd.Timestamp) -> pd.Timestamp:
    cutoff = pd.Timestamp(reference_date)
    if cutoff.tz is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    return cutoff


def run_simulation(
    analysis: PipelineResult,
    settings: AppSettings,
    budget_usd: int,
    reference_date: date | datetime | pd.Timestamp | None = None,
) -> SimulationExecution:
    if isinstance(budget_usd, bool) or not isinstance(budget_usd, int):
        raise ValueError("budget_usd must be an integer")  # noqa: TRY004
    if budget_usd < 0:
        raise ValueError("budget_usd must not be negative")
    if budget_usd > settings.optimizer_max_budget_usd:
        raise ValueError(
            "budget_usd must not exceed "
            f"settings.optimizer_max_budget_usd "
            f"({settings.optimizer_max_budget_usd})"
        )

    effective_reference_date = (
        analysis.reference_date if reference_date is None else reference_date
    )
    if _reference_cutoff(effective_reference_date) != _reference_cutoff(
        analysis.reference_date
    ):
        raise ValueError(
            "reference_date differs from analysis.reference_date; "
            "run run_analysis() again to analyze a different period"
        )

    groups, min_cost_usd = build_options(
        analysis.assets,
        analysis.tickets,
        analysis.ifo_df,
        settings,
        effective_reference_date,
    )
    assumptions = _simulation_assumptions(settings, budget_usd)

    if not groups:
        simulation = _empty_simulation(budget_usd, assumptions)
        return SimulationExecution(
            status="no_candidates",
            message="No hay candidatos elegibles para intervenir.",
            simulation=simulation,
            min_cost_usd=0,
            budget_requested_usd=budget_usd,
        )

    if budget_usd < min_cost_usd:
        simulation = _empty_simulation(budget_usd, assumptions)
        return SimulationExecution(
            status="insufficient_budget",
            message=(
                f"Presupuesto solicitado: USD {budget_usd}; "
                f"costo mínimo requerido: USD {min_cost_usd}."
            ),
            simulation=simulation,
            min_cost_usd=min_cost_usd,
            budget_requested_usd=budget_usd,
        )

    simulation = solve_mckp(groups, budget_usd)
    simulation.roi_per_item = [
        compute_roi(option, settings.support_hourly_cost_usd)
        for option in simulation.selected
    ]
    simulation.assumptions = assumptions

    if simulation.selected:
        status: Literal["success", "no_interventions_selected"] = "success"
        message = (
            f"Simulación completada: {len(simulation.selected)} "
            "intervención(es) seleccionada(s)."
        )
    else:
        status = "no_interventions_selected"
        message = "La optimización no seleccionó intervenciones."

    return SimulationExecution(
        status=status,
        message=message,
        simulation=simulation,
        min_cost_usd=min_cost_usd,
        budget_requested_usd=budget_usd,
    )
