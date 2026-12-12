from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AppSettings

SEED = 20261212
REFERENCE_DATE = date(2026, 12, 12)

_DEFAULT_SETTINGS = AppSettings()
DEFAULT_OUTPUT_DIR = Path(_DEFAULT_SETTINGS.local_data_dir)
OBS_END = REFERENCE_DATE
OBS_START = OBS_END - timedelta(days=_DEFAULT_SETTINGS.observation_days)
HISTORY_START = OBS_START - timedelta(days=_DEFAULT_SETTINGS.recurrence_window_days)
RECURRENCE_WINDOW = timedelta(days=_DEFAULT_SETTINGS.recurrence_window_days)

ASSET_COLUMNS = [
    "asset_id",
    "site",
    "manufacturer",
    "model",
    "os_name",
    "os_version",
    "purchase_date",
    "maintenance_cost_usd",
    "reimage_cost_usd",
    "replacement_cost_usd",
]
TICKET_COLUMNS = [
    "ticket_id",
    "asset_id",
    "category",
    "open_date",
    "close_date",
    "resolution_hours",
]
GROUP_COLUMNS = ["site", "manufacturer", "model", "os_name", "os_version"]
COST_COLUMNS = [
    "maintenance_cost_usd",
    "reimage_cost_usd",
    "replacement_cost_usd",
]
TARGET_GROUP = (
    "Sede Norte",
    "Dell",
    "Latitude 5420",
    "Windows 11",
    "23H2",
)
OTHER_CONFIGS = [
    ("Sede Sur", "Dell", "Latitude 5430", "Windows 11", "23H2"),
    ("Sede Centro", "Lenovo", "ThinkPad T14", "Windows 11", "23H2"),
    ("Sede Este", "HP", "EliteBook 840", "Windows 10", "22H2"),
    ("Sede Oeste", "Apple", "MacBook Pro 14", "macOS", "14.4"),
    ("Sede Norte", "Lenovo", "ThinkPad T14", "Windows 11", "23H2"),
    ("Sede Sur", "HP", "ProDesk 400", "Windows 10", "22H2"),
    ("Sede Centro", "Dell", "OptiPlex 7090", "Windows 11", "23H2"),
    ("Sede Este", "Lenovo", "ThinkCentre M70", "Windows 11", "23H2"),
    ("Sede Oeste", "Dell", "Precision 3560", "Ubuntu", "22.04"),
    ("Sede Norte", "HP", "EliteBook 840", "Windows 11", "23H2"),
]
CATEGORIES = [
    "Hardware",
    "Operating System",
    "Network",
    "Security",
    "Application",
    "Peripheral",
    "Identity",
    "Storage",
]


@dataclass(frozen=True)
class GenerationSummary:
    assets_without_tickets: int
    historical_tickets: int
    observation_tickets: int
    recurrent_observation_tickets: int
    group_metrics: pd.DataFrame


def generate_assets(seed: int = SEED) -> pd.DataFrame:
    random.seed(seed)
    rng = np.random.default_rng(seed)
    first_purchase_date = date(2017, 1, 1)
    purchase_date_count = (HISTORY_START - first_purchase_date).days
    rows = []

    for asset_number in range(1, 201):
        config = TARGET_GROUP if asset_number <= 20 else random.choice(OTHER_CONFIGS)
        purchase_date = first_purchase_date + timedelta(
            days=int(rng.integers(0, purchase_date_count))
        )
        reimage_cost = int(rng.integers(600, 1201))
        rows.append(
            {
                "asset_id": f"AST-{asset_number:04d}",
                "site": config[0],
                "manufacturer": config[1],
                "model": config[2],
                "os_name": config[3],
                "os_version": config[4],
                "purchase_date": purchase_date,
                "maintenance_cost_usd": int(rng.integers(75, 351)),
                "reimage_cost_usd": reimage_cost,
                "replacement_cost_usd": int(rng.integers(reimage_cost + 1, 4001)),
            }
        )

    assets = pd.DataFrame(rows, columns=ASSET_COLUMNS)
    assets["purchase_date"] = pd.to_datetime(assets["purchase_date"])
    return assets


def _spread_observation_dates(ticket_count: int) -> list[datetime]:
    start = datetime.combine(OBS_START, time(8)) + timedelta(hours=1)
    end = datetime.combine(OBS_END, time.min) - timedelta(hours=1)
    if ticket_count == 1:
        return [start]

    span_seconds = (end - start).total_seconds()
    return [
        start + timedelta(seconds=round(span_seconds * index / (ticket_count - 1)))
        for index in range(ticket_count)
    ]


def generate_tickets(assets: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    random.seed(seed)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for asset in assets.itertuples(index=False):
        asset_number = int(asset.asset_id.removeprefix("AST-"))
        if asset_number > 170:
            continue

        if tuple(getattr(asset, name) for name in GROUP_COLUMNS) == TARGET_GROUP:
            historical_open = datetime.combine(
                HISTORY_START + timedelta(days=1), time(9)
            )
            historical_hours = int(rng.choice([18, 24, 30, 36]))
            rows.append(
                _ticket_row(
                    asset.asset_id,
                    "Hardware",
                    historical_open,
                    historical_hours,
                )
            )

            for open_date in _spread_observation_dates(20):
                resolution_hours = int(rng.choice([18, 24, 30, 36]))
                rows.append(
                    _ticket_row(
                        asset.asset_id,
                        "Hardware",
                        open_date,
                        resolution_hours,
                    )
                )
            continue

        categories = random.sample(CATEGORIES, k=8)
        for category, open_date in zip(
            categories, _spread_observation_dates(len(categories)), strict=True
        ):
            resolution_hours = int(rng.choice([1, 2, 3, 4, 6, 8]))
            rows.append(
                _ticket_row(
                    asset.asset_id,
                    category,
                    open_date,
                    resolution_hours,
                )
            )

    tickets = pd.DataFrame(rows)
    tickets = tickets.sort_values(
        ["open_date", "asset_id", "category"], kind="mergesort"
    ).reset_index(drop=True)
    tickets.insert(
        0,
        "ticket_id",
        [f"TCK-{ticket_number:04d}" for ticket_number in range(1, len(tickets) + 1)],
    )
    tickets = tickets[TICKET_COLUMNS]
    tickets["open_date"] = pd.to_datetime(tickets["open_date"])
    tickets["close_date"] = pd.to_datetime(tickets["close_date"])
    tickets["resolution_hours"] = tickets["resolution_hours"].astype("float64")
    return tickets


def _ticket_row(
    asset_id: str,
    category: str,
    open_date: datetime,
    resolution_hours: int,
) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "category": category,
        "open_date": open_date,
        "close_date": open_date + timedelta(hours=resolution_hours),
        "resolution_hours": float(resolution_hours),
    }


def mark_recurrent_tickets(
    tickets: pd.DataFrame,
    recurrence_window: timedelta = RECURRENCE_WINDOW,
) -> pd.Series:
    ordered = tickets.sort_values(
        ["asset_id", "category", "open_date", "ticket_id"], kind="mergesort"
    )
    previous_closes: defaultdict[tuple[str, str], list[pd.Timestamp]] = defaultdict(
        list
    )
    recurrent_by_index: dict[int, bool] = {}

    for index, ticket in ordered.iterrows():
        key = (ticket["asset_id"], ticket["category"])
        open_date = pd.Timestamp(ticket["open_date"])
        close_date = pd.Timestamp(ticket["close_date"])
        recurrent_by_index[index] = any(
            pd.Timedelta(0) <= open_date - previous_close < recurrence_window
            for previous_close in previous_closes[key]
        )
        previous_closes[key].append(close_date)

    return pd.Series(recurrent_by_index, dtype="bool").reindex(tickets.index)


def _raise_validation_errors(errors: list[str]) -> None:
    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise ValueError(f"Synthetic data validation failed:\n{details}")


def validate_generated_data(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
) -> GenerationSummary:
    errors: list[str] = []
    if list(assets.columns) != ASSET_COLUMNS:
        errors.append(f"assets.csv columns must be exactly {ASSET_COLUMNS}")
    if list(tickets.columns) != TICKET_COLUMNS:
        errors.append(f"tickets.csv columns must be exactly {TICKET_COLUMNS}")
    _raise_validation_errors(errors)

    if assets["asset_id"].duplicated().any():
        duplicates = assets.loc[assets["asset_id"].duplicated(), "asset_id"].tolist()
        errors.append(f"assets.csv has duplicate asset_id values: {duplicates[:10]}")
    if tickets["ticket_id"].duplicated().any():
        duplicates = tickets.loc[
            tickets["ticket_id"].duplicated(), "ticket_id"
        ].tolist()
        errors.append(f"tickets.csv has duplicate ticket_id values: {duplicates[:10]}")
    expected_asset_ids = [f"AST-{number:04d}" for number in range(1, 201)]
    if assets["asset_id"].tolist() != expected_asset_ids:
        errors.append("asset_id values must run sequentially from AST-0001 to AST-0200")
    expected_ticket_ids = [f"TCK-{number:04d}" for number in range(1, len(tickets) + 1)]
    if tickets["ticket_id"].tolist() != expected_ticket_ids:
        errors.append("ticket_id values must be sequential starting at TCK-0001")

    cost_values: dict[str, pd.Series] = {}
    for column in COST_COLUMNS:
        values = pd.to_numeric(assets[column], errors="coerce")
        cost_values[column] = values
        if values.isna().any() or (values <= 0).any() or (values % 1 != 0).any():
            errors.append(f"{column} must contain positive integer USD values")
    if all(not values.isna().any() for values in cost_values.values()) and not (
        (cost_values[COST_COLUMNS[0]] < cost_values[COST_COLUMNS[1]]).all()
        and (cost_values[COST_COLUMNS[1]] < cost_values[COST_COLUMNS[2]]).all()
    ):
        errors.append("asset costs must satisfy maintenance < reimage < replacement")

    purchase_dates = pd.to_datetime(assets["purchase_date"], errors="coerce")
    open_dates = pd.to_datetime(tickets["open_date"], errors="coerce")
    close_dates = pd.to_datetime(tickets["close_date"], errors="coerce")
    if purchase_dates.isna().any():
        errors.append("purchase_date contains invalid or missing dates")
    if open_dates.isna().any():
        errors.append("open_date contains invalid or missing dates")
    if close_dates.isna().any():
        errors.append("close_date contains invalid or missing dates")

    resolution_hours = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    if (
        resolution_hours.isna().any()
        or not np.isfinite(resolution_hours.to_numpy(dtype=float)).all()
        or (resolution_hours <= 0).any()
    ):
        errors.append("resolution_hours must contain finite values greater than zero")
    _raise_validation_errors(errors)

    if not (purchase_dates < pd.Timestamp(HISTORY_START)).all():
        errors.append(f"every purchase_date must be earlier than {HISTORY_START}")
    if not (close_dates > open_dates).all():
        errors.append("every close_date must be strictly later than open_date")
    duration_hours = (close_dates - open_dates).dt.total_seconds() / 3600
    if not np.allclose(
        resolution_hours.to_numpy(dtype=float),
        duration_hours.to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-9,
    ):
        errors.append(
            "resolution_hours must equal the open_date-to-close_date duration"
        )
    valid_open_dates = (open_dates >= pd.Timestamp(HISTORY_START)) & (
        open_dates < pd.Timestamp(OBS_END)
    )
    if not valid_open_dates.all():
        errors.append(f"open_date must fall within [{HISTORY_START}, {OBS_END})")
    asset_ids = set(assets["asset_id"])
    orphan_ids = sorted(set(tickets["asset_id"]) - asset_ids)
    if orphan_ids:
        errors.append(
            f"tickets.csv contains unknown asset_id values: {orphan_ids[:10]}"
        )
    if not 1500 <= len(tickets) <= 2500:
        errors.append("tickets.csv must contain between 1,500 and 2,500 rows")

    assets_with_tickets = set(tickets["asset_id"])
    assets_without_tickets = int((~assets["asset_id"].isin(assets_with_tickets)).sum())
    if not assets.empty and assets_without_tickets / len(assets) < 0.15:
        errors.append("at least 15% of assets must have no associated tickets")
    _raise_validation_errors(errors)

    recurrence_flags = mark_recurrent_tickets(tickets)
    observation_mask = (open_dates >= pd.Timestamp(OBS_START)) & (
        open_dates < pd.Timestamp(OBS_END)
    )
    history_mask = (open_dates >= pd.Timestamp(HISTORY_START)) & (
        open_dates < pd.Timestamp(OBS_START)
    )
    observation_tickets = tickets.loc[observation_mask].copy()
    recurrent_observation_tickets = int(
        recurrence_flags.loc[observation_tickets.index].sum()
    )
    if observation_tickets.empty:
        errors.append("the observation period must contain tickets")
    elif recurrent_observation_tickets / len(observation_tickets) < 0.20:
        errors.append("at least 20% of observation-period tickets must be recurrent")

    observation_tickets["is_recurrent"] = recurrence_flags.loc[
        observation_tickets.index
    ].to_numpy()
    group_metrics = (
        observation_tickets.merge(
            assets[["asset_id", *GROUP_COLUMNS]],
            on="asset_id",
            how="left",
            validate="many_to_one",
        )
        .groupby(GROUP_COLUMNS, as_index=False, sort=False)
        .agg(
            ticket_count=("ticket_id", "size"),
            resolution_hours_total=("resolution_hours", "sum"),
            recurrent_count=("is_recurrent", "sum"),
        )
    )
    group_metrics["recurrence_rate"] = (
        group_metrics["recurrent_count"] / group_metrics["ticket_count"]
    )
    target_mask = pd.Series(True, index=group_metrics.index)
    for column, value in zip(GROUP_COLUMNS, TARGET_GROUP, strict=True):
        target_mask &= group_metrics[column].eq(value)
    target_groups = group_metrics.loc[target_mask]
    other_groups = group_metrics.loc[~target_mask]
    if len(target_groups) != 1:
        errors.append("the required problem group has no observation tickets")
    elif other_groups.empty:
        errors.append("other groups are required to compare concentration")
    else:
        target = target_groups.iloc[0]
        if target["ticket_count"] < 10:
            errors.append("the problem group must have at least 10 observation tickets")
        if target["ticket_count"] <= other_groups["ticket_count"].max():
            errors.append(
                "the problem group must lead all other groups by ticket count"
            )
        if (
            target["resolution_hours_total"]
            <= other_groups["resolution_hours_total"].max()
        ):
            errors.append(
                "the problem group must lead all other groups by support hours"
            )
        if target["recurrent_count"] <= other_groups["recurrent_count"].max():
            errors.append("the problem group must lead all other groups by recurrences")
        if target["recurrence_rate"] <= other_groups["recurrence_rate"].max():
            errors.append("the problem group must have the highest recurrence rate")
        if target["ticket_count"] / len(observation_tickets) < 0.20:
            errors.append(
                "the problem group must contain at least 20% of observation tickets"
            )
    _raise_validation_errors(errors)

    group_metrics = group_metrics.sort_values(
        ["ticket_count", "resolution_hours_total"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    return GenerationSummary(
        assets_without_tickets=assets_without_tickets,
        historical_tickets=int(history_mask.sum()),
        observation_tickets=len(observation_tickets),
        recurrent_observation_tickets=recurrent_observation_tickets,
        group_metrics=group_metrics,
    )


def save_data(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    assets.to_csv(
        destination / "assets.csv",
        index=False,
        date_format="%Y-%m-%d",
        lineterminator="\n",
    )
    tickets.to_csv(
        destination / "tickets.csv",
        index=False,
        date_format="%Y-%m-%dT%H:%M:%S",
        lineterminator="\n",
    )


def print_summary(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    summary: GenerationSummary,
) -> None:
    asset_count = len(assets)
    observation_rate = (
        summary.recurrent_observation_tickets / summary.observation_tickets * 100
    )
    no_ticket_rate = summary.assets_without_tickets / asset_count * 100
    print("Synthetic data generation summary")
    print(f"Assets: {asset_count}")
    print(
        f"Assets without tickets: {summary.assets_without_tickets} "
        f"({no_ticket_rate:.1f}%)"
    )
    print(
        f"Tickets: {len(tickets)} total "
        f"({summary.historical_tickets} historical, "
        f"{summary.observation_tickets} observation)"
    )
    print(
        f"Recurrent observation tickets: "
        f"{summary.recurrent_observation_tickets}/{summary.observation_tickets} "
        f"({observation_rate:.1f}%)"
    )

    for title, sort_column in (
        ("Top 3 groups by ticket volume", "ticket_count"),
        ("Top 3 groups by support hours", "resolution_hours_total"),
    ):
        print(title)
        top_groups = summary.group_metrics.nlargest(3, sort_column)
        for group in top_groups.itertuples(index=False):
            group_name = " | ".join(str(getattr(group, col)) for col in GROUP_COLUMNS)
            print(
                f"  {group_name}: {group.ticket_count} tickets, "
                f"{group.resolution_hours_total:.1f} hours, "
                f"{group.recurrent_count} recurrent"
            )


def generate_data(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assets = generate_assets(seed=seed)
    tickets = generate_tickets(assets, seed=seed)
    summary = validate_generated_data(assets, tickets)
    save_data(assets, tickets, output_dir=output_dir)
    print_summary(assets, tickets, summary)
    return assets, tickets


if __name__ == "__main__":
    generate_data()
