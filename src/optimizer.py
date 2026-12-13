from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.analytics import GROUP_COLUMNS
from src.config import AppSettings

logger = logging.getLogger(__name__)

InterventionType = Literal["MAINTENANCE", "REIMAGE", "REPLACE"]
MAX_BUDGET_USD = 10_000
INTERVENTION_ORDER: dict[str, int] = {
    "MAINTENANCE": 0,
    "REIMAGE": 1,
    "REPLACE": 2,
}
INTERVENTION_SPECS: tuple[tuple[InterventionType, str, str], ...] = (
    ("MAINTENANCE", "maintenance_cost_usd", "effectiveness_maintenance"),
    ("REIMAGE", "reimage_cost_usd", "effectiveness_reimage"),
    ("REPLACE", "replacement_cost_usd", "effectiveness_replace"),
)


class OptimizerError(ValueError):
    """Raised when optimizer inputs do not satisfy the MCKP contract."""


@dataclass(frozen=True)
class InterventionOption:
    asset_id: str
    intervention: InterventionType
    cost_usd: int
    hours_recovered: float


@dataclass
class SimulationResult:
    selected: list[InterventionOption]
    total_cost_usd: int
    total_hours_recovered: float
    budget_used_usd: int
    budget_remaining_usd: int
    roi_per_item: list[float] = field(default_factory=list)
    assumptions: dict[str, Any] = field(default_factory=dict)


def _require_columns(
    dataframe: pd.DataFrame,
    required: set[str],
    dataset_name: str,
) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise OptimizerError(f"{dataset_name} must be a pandas DataFrame")
    missing = sorted(required - set(dataframe.columns))
    duplicate_columns = dataframe.columns[dataframe.columns.duplicated()].tolist()
    if missing or duplicate_columns:
        raise OptimizerError(
            f"Invalid {dataset_name} schema: missing={missing}, "
            f"duplicate={duplicate_columns}"
        )


def _normalize_text_column(dataframe: pd.DataFrame, column: str) -> None:
    valid = dataframe[column].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )
    if not valid.all():
        raise OptimizerError(f"{column} must contain non-empty text values")
    dataframe[column] = dataframe[column].str.strip()


def _parse_timestamps(series: pd.Series, column: str) -> pd.Series:
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise OptimizerError(f"{column} must contain valid timestamps") from error
    if parsed.isna().any():
        raise OptimizerError(f"{column} must contain valid timestamps")
    return parsed.dt.tz_localize(None)


def _parse_reference_date(
    reference_date: date | datetime | pd.Timestamp,
) -> pd.Timestamp:
    try:
        cutoff = pd.Timestamp(reference_date)
    except (TypeError, ValueError, OverflowError) as error:
        raise OptimizerError(
            "reference_date must be a valid date or timestamp"
        ) from error
    if pd.isna(cutoff):
        raise OptimizerError("reference_date must be a valid date or timestamp")
    if cutoff.tz is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    return cutoff


def _positive_integer(value: Any, column: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise OptimizerError(f"{column} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise OptimizerError(f"{column} must be a positive integer") from error
    if not math.isfinite(number) or number <= 0 or not number.is_integer():
        raise OptimizerError(f"{column} must be a positive integer")
    return int(number)


def build_options(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    ifo_df: pd.DataFrame,
    settings: AppSettings,
    reference_date: date | datetime | pd.Timestamp,
) -> tuple[list[list[InterventionOption]], int]:
    """Build per-asset MCKP groups over the same exclusive window as compute_ifo."""
    required_asset_columns = {
        "asset_id",
        *GROUP_COLUMNS,
        "maintenance_cost_usd",
        "reimage_cost_usd",
        "replacement_cost_usd",
    }
    _require_columns(assets, required_asset_columns, "assets")
    _require_columns(tickets, {"asset_id", "open_date", "resolution_hours"}, "tickets")
    _require_columns(
        ifo_df,
        {*GROUP_COLUMNS, "is_critical", "insufficient_sample"},
        "ifo_df",
    )

    assets_work = assets.copy()
    ifo_work = ifo_df.loc[
        :, [*GROUP_COLUMNS, "is_critical", "insufficient_sample"]
    ].copy()
    tickets_work = tickets.loc[:, ["asset_id", "open_date", "resolution_hours"]].copy()

    for column in ["asset_id", *GROUP_COLUMNS]:
        _normalize_text_column(assets_work, column)
    for column in GROUP_COLUMNS:
        _normalize_text_column(ifo_work, column)
    _normalize_text_column(tickets_work, "asset_id")

    if assets_work["asset_id"].duplicated().any():
        raise OptimizerError("assets.asset_id values must be unique")
    if ifo_work.duplicated(subset=GROUP_COLUMNS).any():
        raise OptimizerError("ifo_df must contain one row per group")
    for flag in ("is_critical", "insufficient_sample"):
        if (
            not ifo_work[flag]
            .map(lambda value: isinstance(value, (bool, np.bool_)))
            .all()
        ):
            raise OptimizerError(f"ifo_df.{flag} must contain boolean values")

    asset_ids = set(assets_work["asset_id"])
    unknown_asset_ids = sorted(set(tickets_work["asset_id"]) - asset_ids)
    if unknown_asset_ids:
        raise OptimizerError(
            f"tickets reference unknown asset_id values: {unknown_asset_ids[:10]}"
        )

    try:
        hours = pd.to_numeric(tickets_work["resolution_hours"], errors="coerce")
    except (TypeError, ValueError, OverflowError) as error:
        raise OptimizerError(
            "resolution_hours must be finite positive numbers"
        ) from error
    if (
        hours.isna().any()
        or not np.isfinite(hours.to_numpy(dtype=float)).all()
        or (hours <= 0).any()
    ):
        raise OptimizerError("resolution_hours must be finite positive numbers")
    tickets_work["resolution_hours"] = hours.astype("float64")
    tickets_work["open_date"] = _parse_timestamps(
        tickets_work["open_date"], "open_date"
    )

    cutoff = _parse_reference_date(reference_date)
    observation_start = cutoff - pd.Timedelta(days=settings.observation_days)
    observed_mask = (tickets_work["open_date"] >= observation_start) & (
        tickets_work["open_date"] < cutoff
    )
    hours_by_asset = (
        tickets_work.loc[observed_mask]
        .groupby("asset_id", sort=False)["resolution_hours"]
        .sum()
        .rename("hours_asset_90d")
    )
    if not np.isfinite(hours_by_asset.to_numpy(dtype=float)).all():
        raise OptimizerError("Aggregated resolution_hours must be finite")

    try:
        assets_with_flags = assets_work.merge(
            ifo_work,
            on=GROUP_COLUMNS,
            how="left",
            validate="many_to_one",
            indicator=True,
        )
    except pd.errors.MergeError as error:
        raise OptimizerError("assets-to-ifo join is not many-to-one") from error
    unmatched = assets_with_flags["_merge"] != "both"
    if unmatched.any():
        missing_groups = (
            assets_with_flags.loc[unmatched, GROUP_COLUMNS]
            .drop_duplicates()
            .to_dict("records")
        )
        raise OptimizerError(
            f"assets have no matching IFO group: {missing_groups[:10]}"
        )
    assets_with_flags = assets_with_flags.drop(columns="_merge")
    assets_with_hours = assets_with_flags.merge(
        hours_by_asset,
        how="left",
        left_on="asset_id",
        right_index=True,
        validate="one_to_one",
    )
    assets_with_hours["hours_asset_90d"] = (
        assets_with_hours["hours_asset_90d"].fillna(0.0).astype("float64")
    )
    eligible = assets_with_hours.loc[
        assets_with_hours["is_critical"]
        & ~assets_with_hours["insufficient_sample"]
        & (assets_with_hours["hours_asset_90d"] > 0)
    ]
    candidates = (
        eligible.sort_values(
            ["hours_asset_90d", "asset_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        .head(settings.optimizer_max_candidates)
        .sort_values("asset_id", kind="mergesort")
    )

    groups: list[list[InterventionOption]] = []
    for _, asset in candidates.iterrows():
        options: list[InterventionOption] = []
        asset_hours = float(asset["hours_asset_90d"])
        for intervention, cost_column, effectiveness_field in INTERVENTION_SPECS:
            cost = _positive_integer(asset[cost_column], cost_column)
            effectiveness = float(getattr(settings, effectiveness_field))
            recovered = asset_hours * effectiveness
            if not math.isfinite(recovered) or recovered < 0:
                raise OptimizerError("hours_recovered must be finite and non-negative")
            options.append(
                InterventionOption(
                    asset_id=asset["asset_id"],
                    intervention=intervention,
                    cost_usd=cost,
                    hours_recovered=recovered,
                )
            )
        groups.append(options)

    if not groups:
        return [], 0
    minimum_cost = min(option.cost_usd for group in groups for option in group)
    return groups, minimum_cost


def _validate_budget(budget_usd: int) -> int:
    if (
        isinstance(budget_usd, (bool, np.bool_))
        or not isinstance(budget_usd, Integral)
        or budget_usd < 0
        or budget_usd > MAX_BUDGET_USD
    ):
        raise OptimizerError(
            f"budget_usd must be an integer between 0 and {MAX_BUDGET_USD}"
        )
    return int(budget_usd)


def _normalize_option_groups(
    groups: list[list[InterventionOption]],
) -> list[list[InterventionOption]]:
    normalized: list[list[InterventionOption]] = []
    seen_asset_ids: set[str] = set()
    for group in groups:
        if not group:
            raise OptimizerError("each candidate group must contain options")
        if not all(isinstance(option, InterventionOption) for option in group):
            raise OptimizerError("candidate groups must contain InterventionOption")
        if any(
            not isinstance(option.asset_id, str) or not option.asset_id.strip()
            for option in group
        ):
            raise OptimizerError("option asset_id must be non-empty text")

        asset_ids = {option.asset_id for option in group}
        if len(asset_ids) != 1:
            raise OptimizerError("all options in a group must have the same asset_id")
        asset_id = next(iter(asset_ids))
        if asset_id in seen_asset_ids:
            raise OptimizerError(f"duplicate candidate asset_id: {asset_id}")
        seen_asset_ids.add(asset_id)

        seen_interventions: set[str] = set()
        clean_group: list[InterventionOption] = []
        for option in group:
            if option.intervention not in INTERVENTION_ORDER:
                raise OptimizerError(
                    f"unsupported intervention type: {option.intervention}"
                )
            if option.intervention in seen_interventions:
                raise OptimizerError(
                    f"duplicate intervention for asset_id {asset_id}: "
                    f"{option.intervention}"
                )
            seen_interventions.add(option.intervention)
            if isinstance(option.cost_usd, (bool, np.bool_)) or not isinstance(
                option.cost_usd, Integral
            ):
                raise OptimizerError("cost_usd must be a positive integer")
            _positive_integer(option.cost_usd, "cost_usd")
            _finite_nonnegative_hours(option.hours_recovered)
            clean_group.append(option)
        clean_group.sort(key=lambda option: INTERVENTION_ORDER[option.intervention])
        normalized.append(clean_group)

    normalized.sort(key=lambda group: group[0].asset_id)
    return normalized


def _finite_nonnegative_hours(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise OptimizerError("hours_recovered must be a finite non-negative number")
    hours = float(value)
    if not math.isfinite(hours) or hours < 0:
        raise OptimizerError("hours_recovered must be a finite non-negative number")
    return hours


def solve_mckp(
    groups: list[list[InterventionOption]],
    budget_usd: int,
) -> SimulationResult:
    """Solve the MCKP with suffix DP and forward lexicographic reconstruction.

    ROI and display assumptions are deliberately left to the caller, which has
    the configured support-hourly rate; ``compute_roi`` is applied post-selection.
    """
    started_at = time.perf_counter()
    budget = _validate_budget(budget_usd)
    ordered_groups = _normalize_option_groups(groups)
    n = len(ordered_groups)

    milli_h_map: dict[InterventionOption, int] = {}
    max_milli_hours = np.iinfo(np.int64).max
    for group in ordered_groups:
        for option in group:
            scaled_hours = option.hours_recovered * 1000.0
            if not math.isfinite(scaled_hours):
                raise OptimizerError("hours_recovered is too large to scale")
            milli_hours = round(scaled_hours)
            if milli_hours > max_milli_hours // max(n, 1):
                raise OptimizerError("total recovered hours exceed int64 capacity")
            milli_h_map[option] = milli_hours

    dp_suf = np.zeros((n + 1, budget + 1), dtype=np.int64)
    for index in range(n - 1, -1, -1):
        next_row = dp_suf[index + 1]
        current_row = dp_suf[index]
        current_row[:] = next_row
        for option in ordered_groups[index]:
            cost = option.cost_usd
            if cost > budget:
                continue
            milli_hours = milli_h_map[option]
            candidate = next_row[: budget + 1 - cost] + milli_hours
            target = current_row[cost:]
            improvement = candidate > target
            target[improvement] = candidate[improvement]

    best_budget = int(np.argmax(dp_suf[0]))
    remaining_budget = best_budget
    selected: list[InterventionOption] = []
    for index, group in enumerate(ordered_groups):
        objective = int(dp_suf[index, remaining_budget])
        for option in group:
            cost = option.cost_usd
            if cost > remaining_budget:
                continue
            if (
                int(dp_suf[index + 1, remaining_budget - cost]) + milli_h_map[option]
                == objective
            ):
                selected.append(option)
                remaining_budget -= cost
                break

    total_cost = sum(option.cost_usd for option in selected)
    total_milli_hours = sum(milli_h_map[option] for option in selected)
    total_hours = total_milli_hours / 1000.0
    elapsed_seconds = time.perf_counter() - started_at
    logger.info(
        "MCKP solved: candidates=%d budget_usd=%d used_usd=%d "
        "total_milli_hours=%d elapsed_seconds=%.6f",
        n,
        budget,
        total_cost,
        total_milli_hours,
        elapsed_seconds,
    )
    return SimulationResult(
        selected=selected,
        total_cost_usd=total_cost,
        total_hours_recovered=total_hours,
        budget_used_usd=total_cost,
        budget_remaining_usd=budget - total_cost,
    )


def compute_roi(
    option: InterventionOption,
    support_hourly_cost_usd: float,
) -> float:
    """Compute projected ROI after selection; ROI is not part of the objective."""
    cost = _positive_integer(option.cost_usd, "cost_usd")
    hours = _finite_nonnegative_hours(option.hours_recovered)
    if isinstance(support_hourly_cost_usd, (bool, np.bool_)) or not isinstance(
        support_hourly_cost_usd, Real
    ):
        raise OptimizerError("support_hourly_cost_usd must be finite and positive")
    hourly_cost = float(support_hourly_cost_usd)
    if not math.isfinite(hourly_cost) or hourly_cost <= 0:
        raise OptimizerError("support_hourly_cost_usd must be finite and positive")
    roi = (hours * hourly_cost - cost) / cost
    if not math.isfinite(roi):
        raise OptimizerError("ROI calculation produced a non-finite result")
    return roi
