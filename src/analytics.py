from __future__ import annotations

import hashlib
import json
from bisect import bisect_right, insort
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.config import AppSettings

GROUP_COLUMNS = ["site", "manufacturer", "model", "os_name", "os_version"]
ASSET_COLUMNS = ["asset_id", *GROUP_COLUMNS]
TICKET_COLUMNS = [
    "ticket_id",
    "asset_id",
    "category",
    "open_date",
    "close_date",
    "resolution_hours",
]
RESULT_COLUMNS = [
    "group_key",
    *GROUP_COLUMNS,
    "ticket_count",
    "asset_count",
    "resolution_hours_total",
    "F_raw",
    "F_norm",
    "H_raw",
    "H_norm",
    "R",
    "ifo_score",
    "is_critical",
    "insufficient_sample",
    "rank",
    "is_top_5",
]


class AnalyticsError(ValueError):
    """Base exception for invalid analytical inputs."""


class AnalyticsSchemaError(AnalyticsError):
    """Raised when an input DataFrame lacks the columns needed for analysis."""


class AnalyticsDataError(AnalyticsError):
    """Raised when input rows violate analytical data invariants."""


def _require_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str,
) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise AnalyticsSchemaError(f"{dataset_name} must be a pandas DataFrame")
    duplicated_columns = dataframe.columns[dataframe.columns.duplicated()].tolist()
    missing_columns = sorted(set(required_columns) - set(dataframe.columns))
    if duplicated_columns or missing_columns:
        details = []
        if missing_columns:
            details.append(f"missing columns: {missing_columns}")
        if duplicated_columns:
            details.append(f"duplicate columns: {duplicated_columns}")
        raise AnalyticsSchemaError(
            f"Invalid {dataset_name} schema ({'; '.join(details)})"
        )


def _is_nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _normalize_text_column(
    dataframe: pd.DataFrame,
    column: str,
    dataset_name: str,
) -> None:
    if not dataframe[column].map(_is_nonempty_text).all():
        raise AnalyticsDataError(
            f"{dataset_name}.{column} must contain non-empty text values"
        )
    dataframe[column] = dataframe[column].str.strip()


def _parse_datetime_column(
    dataframe: pd.DataFrame,
    column: str,
    dataset_name: str,
) -> None:
    try:
        parsed = pd.to_datetime(
            dataframe[column],
            errors="coerce",
            format="mixed",
            utc=True,
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise AnalyticsDataError(
            f"{dataset_name}.{column} contains invalid timestamps"
        ) from error
    if parsed.isna().any():
        raise AnalyticsDataError(
            f"{dataset_name}.{column} contains invalid or missing timestamps"
        )
    dataframe[column] = parsed.dt.tz_localize(None)


def _prepare_assets(assets: pd.DataFrame) -> pd.DataFrame:
    _require_columns(assets, ASSET_COLUMNS, "assets")
    prepared = assets.copy()
    for column in ASSET_COLUMNS:
        _normalize_text_column(prepared, column, "assets")
    if prepared["asset_id"].duplicated().any():
        raise AnalyticsDataError("assets.asset_id values must be unique")
    return prepared


def _prepare_tickets(tickets: pd.DataFrame) -> pd.DataFrame:
    _require_columns(tickets, TICKET_COLUMNS, "tickets")
    prepared = tickets.copy()
    for column in ("ticket_id", "asset_id", "category"):
        _normalize_text_column(prepared, column, "tickets")
    if prepared["ticket_id"].duplicated().any():
        raise AnalyticsDataError("tickets.ticket_id values must be unique")
    _parse_datetime_column(prepared, "open_date", "tickets")
    _parse_datetime_column(prepared, "close_date", "tickets")
    if (prepared["close_date"] < prepared["open_date"]).any():
        raise AnalyticsDataError("tickets.close_date cannot precede open_date")
    try:
        resolution_hours = pd.to_numeric(
            prepared["resolution_hours"], errors="coerce"
        ).astype("float64")
    except (TypeError, ValueError, OverflowError) as error:
        raise AnalyticsDataError(
            "tickets.resolution_hours must be finite positive numbers"
        ) from error
    if (
        resolution_hours.isna().any()
        or not np.isfinite(resolution_hours.to_numpy()).all()
        or (resolution_hours <= 0).any()
    ):
        raise AnalyticsDataError(
            "tickets.resolution_hours must be finite positive numbers"
        )
    prepared["resolution_hours"] = resolution_hours
    return prepared


def _empty_result() -> pd.DataFrame:
    column_types = {
        "group_key": "object",
        **dict.fromkeys(GROUP_COLUMNS, "object"),
        "ticket_count": "int64",
        "asset_count": "int64",
        "resolution_hours_total": "float64",
        "F_raw": "float64",
        "F_norm": "float64",
        "H_raw": "float64",
        "H_norm": "float64",
        "R": "float64",
        "ifo_score": "float64",
        "is_critical": "bool",
        "insufficient_sample": "bool",
        "rank": "int64",
        "is_top_5": "bool",
    }
    return pd.DataFrame(
        {column: pd.Series(dtype=dtype) for column, dtype in column_types.items()}
    )[RESULT_COLUMNS]


def _group_key(values: tuple[str, ...]) -> str:
    serialized = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _percentile_rank(values: pd.Series) -> pd.Series:
    normalized = pd.Series(0.0, index=values.index, dtype="float64")
    if values.nunique(dropna=True) > 1:
        normalized.loc[values.index] = values.rank(pct=True, method="average")
    return normalized


def mark_recurrent_tickets(
    tickets: pd.DataFrame,
    recurrence_window_days: int,
) -> pd.DataFrame:
    required_columns = ["asset_id", "category", "open_date", "close_date"]
    _require_columns(tickets, required_columns, "tickets")
    if recurrence_window_days <= 0:
        raise AnalyticsDataError("recurrence_window_days must be greater than zero")

    working = tickets.copy()
    for column in ("asset_id", "category"):
        _normalize_text_column(working, column, "tickets")
    _parse_datetime_column(working, "open_date", "tickets")
    _parse_datetime_column(working, "close_date", "tickets")
    if (working["close_date"] < working["open_date"]).any():
        raise AnalyticsDataError("tickets.close_date cannot precede open_date")
    if working.empty:
        result = tickets.copy()
        result["is_recurrent"] = pd.Series(dtype="bool")
        return result

    source_position = "__analytics_source_position"
    while source_position in working.columns:
        source_position = f"_{source_position}"
    working[source_position] = np.arange(len(working))
    sort_columns = ["asset_id", "category", "open_date"]
    if "ticket_id" in working.columns:
        sort_columns.append("ticket_id")
    sort_columns.append(source_position)
    ordered = working.sort_values(sort_columns, kind="mergesort")

    recurrence_window = pd.Timedelta(days=recurrence_window_days)
    previous_closes: dict[tuple[str, str], list[pd.Timestamp]] = {}
    recurrence_flags = np.zeros(len(working), dtype=bool)
    for _, ticket in ordered.iterrows():
        asset_id = ticket["asset_id"]
        category = ticket["category"]
        open_date = ticket["open_date"]
        close_date = ticket["close_date"]
        position = ticket[source_position]
        key = (asset_id, category)
        closes = previous_closes.setdefault(key, [])
        close_position = bisect_right(closes, open_date)
        if (
            close_position
            and open_date - closes[close_position - 1] < recurrence_window
        ):
            recurrence_flags[position] = True
        insort(closes, close_date)

    result = tickets.copy()
    result["is_recurrent"] = recurrence_flags
    return result


def compute_ifo(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
    reference_date: date | datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Compute group metrics up to an exclusive cutoff.

    A ``date`` uses midnight at its start as the cutoff. A ``datetime`` or
    ``Timestamp`` preserves its exact instant as the cutoff.
    """
    prepared_assets = _prepare_assets(assets)
    prepared_tickets = _prepare_tickets(tickets)

    asset_ids = set(prepared_assets["asset_id"])
    orphan_ids = sorted(set(prepared_tickets["asset_id"]) - asset_ids)
    if orphan_ids:
        raise AnalyticsDataError(
            f"tickets reference asset_id values absent from assets: {orphan_ids[:10]}"
        )
    if prepared_assets.empty:
        return _empty_result()

    try:
        observation_end_exclusive = pd.Timestamp(reference_date)
    except (TypeError, ValueError, OverflowError) as error:
        raise AnalyticsDataError(
            "reference_date must be a valid date or timestamp"
        ) from error
    if pd.isna(observation_end_exclusive):
        raise AnalyticsDataError("reference_date must be a valid date or timestamp")
    if observation_end_exclusive.tz is not None:
        observation_end_exclusive = observation_end_exclusive.tz_convert(
            "UTC"
        ).tz_localize(None)

    observation_start = observation_end_exclusive - pd.Timedelta(
        days=settings.observation_days
    )
    history_start = observation_start - pd.Timedelta(
        days=settings.recurrence_window_days
    )

    observation_mask = (prepared_tickets["open_date"] >= observation_start) & (
        prepared_tickets["open_date"] < observation_end_exclusive
    )
    history_mask = (
        (prepared_tickets["open_date"] < observation_start)
        & (prepared_tickets["close_date"] >= history_start)
        & (prepared_tickets["close_date"] < observation_end_exclusive)
    )
    window_tickets = prepared_tickets.loc[history_mask | observation_mask].copy()
    marked_tickets = mark_recurrent_tickets(
        window_tickets,
        recurrence_window_days=settings.recurrence_window_days,
    )
    observation_mask = (marked_tickets["open_date"] >= observation_start) & (
        marked_tickets["open_date"] < observation_end_exclusive
    )
    observation_tickets = marked_tickets.loc[observation_mask].copy()

    asset_groups = (
        prepared_assets.groupby(GROUP_COLUMNS, as_index=False, sort=False)
        .agg(asset_count=("asset_id", "nunique"))
        .loc[:, [*GROUP_COLUMNS, "asset_count"]]
    )
    if observation_tickets.empty:
        group_metrics = pd.DataFrame(
            columns=[
                *GROUP_COLUMNS,
                "ticket_count",
                "resolution_hours_total",
                "recurrent_ticket_count",
            ]
        )
    else:
        ticket_groups = observation_tickets.merge(
            prepared_assets[["asset_id", *GROUP_COLUMNS]],
            on="asset_id",
            how="left",
            validate="many_to_one",
        )
        group_metrics = ticket_groups.groupby(
            GROUP_COLUMNS, as_index=False, sort=False
        ).agg(
            ticket_count=("ticket_id", "size"),
            resolution_hours_total=("resolution_hours", "sum"),
            recurrent_ticket_count=("is_recurrent", "sum"),
        )

    results = asset_groups.merge(
        group_metrics,
        on=GROUP_COLUMNS,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    results["ticket_count"] = results["ticket_count"].fillna(0).astype("int64")
    results["recurrent_ticket_count"] = (
        results["recurrent_ticket_count"].fillna(0).astype("int64")
    )
    results["resolution_hours_total"] = (
        results["resolution_hours_total"].fillna(0.0).astype("float64")
    )
    results["asset_count"] = results["asset_count"].astype("int64")

    asset_months = results["asset_count"] * (settings.observation_days / 30.0)
    results["F_raw"] = np.where(
        results["ticket_count"] > 0,
        results["ticket_count"] / asset_months * 100.0,
        0.0,
    )
    results["H_raw"] = np.where(
        results["ticket_count"] > 0,
        results["resolution_hours_total"] / results["asset_count"],
        0.0,
    )
    results["R"] = np.where(
        results["ticket_count"] > 0,
        results["recurrent_ticket_count"] / results["ticket_count"],
        0.0,
    )

    active_groups = results["ticket_count"] > 0
    results["F_norm"] = 0.0
    results["H_norm"] = 0.0
    results.loc[active_groups, "F_norm"] = _percentile_rank(
        results.loc[active_groups, "F_raw"]
    )
    results.loc[active_groups, "H_norm"] = _percentile_rank(
        results.loc[active_groups, "H_raw"]
    )
    results["ifo_score"] = 100.0 * (
        settings.ifo_weight_f * results["F_norm"]
        + settings.ifo_weight_h * results["H_norm"]
        + settings.ifo_weight_r * results["R"]
    )
    results.loc[~active_groups, ["F_raw", "F_norm", "H_raw", "H_norm", "R"]] = 0.0
    results.loc[~active_groups, "ifo_score"] = 0.0
    results["is_critical"] = results["ifo_score"] > settings.ifo_critical_threshold
    results["insufficient_sample"] = (
        results["ticket_count"] < settings.min_sample_tickets
    )
    results["group_key"] = [
        _group_key(tuple(str(row[column]) for column in GROUP_COLUMNS))
        for _, row in results.iterrows()
    ]

    results = results.sort_values(
        ["ifo_score", *GROUP_COLUMNS],
        ascending=[False, True, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    results["rank"] = np.arange(1, len(results) + 1, dtype="int64")
    results["is_top_5"] = results["rank"] <= 5
    return results[RESULT_COLUMNS]


def compute_global_kpis(ifo_df: pd.DataFrame) -> dict[str, int | float | str]:
    required_columns = [
        "ticket_count",
        "resolution_hours_total",
        "ifo_score",
        "is_critical",
    ]
    _require_columns(ifo_df, required_columns, "ifo_df")
    ticket_counts = pd.to_numeric(ifo_df["ticket_count"], errors="coerce")
    hours = pd.to_numeric(ifo_df["resolution_hours_total"], errors="coerce")
    scores = pd.to_numeric(ifo_df["ifo_score"], errors="coerce")
    if (
        ticket_counts.isna().any()
        or hours.isna().any()
        or scores.isna().any()
        or not np.isfinite(hours.to_numpy(dtype=float)).all()
        or not np.isfinite(scores.to_numpy(dtype=float)).all()
    ):
        raise AnalyticsDataError("KPI inputs must contain finite numeric values")

    active_groups = ticket_counts > 0
    average_ifo: float | str
    if active_groups.any():
        average_ifo = float(scores.loc[active_groups].mean())
    else:
        average_ifo = "Sin datos"
    return {
        "total_tickets": int(ticket_counts.sum()),
        "total_support_hours": float(hours.sum()),
        "ifo_average": average_ifo,
        "critical_groups": int(ifo_df["is_critical"].astype(bool).sum()),
    }
