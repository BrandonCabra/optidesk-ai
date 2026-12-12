from datetime import datetime, timedelta

import pandas as pd
import pytest

from scripts.generate_data import (
    ASSET_COLUMNS,
    GROUP_COLUMNS,
    HISTORY_START,
    OBS_END,
    SEED,
    TARGET_GROUP,
    TICKET_COLUMNS,
    generate_data,
    mark_recurrent_tickets,
    validate_generated_data,
)


@pytest.fixture(scope="module")
def generated_data(tmp_path_factory: pytest.TempPathFactory):
    output_dir = tmp_path_factory.mktemp("synthetic-data")
    assets, tickets = generate_data(output_dir=output_dir, seed=SEED)
    return assets, tickets, output_dir


def test_generation_is_reproducible(tmp_path) -> None:
    assets_first, tickets_first = generate_data(
        output_dir=tmp_path / "first", seed=SEED
    )
    assets_second, tickets_second = generate_data(
        output_dir=tmp_path / "second", seed=SEED
    )

    pd.testing.assert_frame_equal(assets_first, assets_second)
    pd.testing.assert_frame_equal(tickets_first, tickets_second)


def test_csv_schema_types_and_serialization(generated_data) -> None:
    assets, tickets, output_dir = generated_data
    saved_assets = pd.read_csv(output_dir / "assets.csv")
    saved_tickets = pd.read_csv(output_dir / "tickets.csv")

    assert list(assets.columns) == ASSET_COLUMNS
    assert list(tickets.columns) == TICKET_COLUMNS
    assert list(saved_assets.columns) == ASSET_COLUMNS
    assert list(saved_tickets.columns) == TICKET_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(assets["purchase_date"])
    assert all(
        pd.api.types.is_integer_dtype(assets[column])
        for column in (
            "maintenance_cost_usd",
            "reimage_cost_usd",
            "replacement_cost_usd",
        )
    )
    assert pd.api.types.is_datetime64_any_dtype(tickets["open_date"])
    assert pd.api.types.is_datetime64_any_dtype(tickets["close_date"])
    assert pd.api.types.is_float_dtype(tickets["resolution_hours"])
    assert all(saved_assets["purchase_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}"))
    assert all(
        saved_tickets[column]
        .str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
        .all()
        for column in ("open_date", "close_date")
    )
    assert pd.api.types.is_integer_dtype(saved_assets["maintenance_cost_usd"])
    assert pd.api.types.is_float_dtype(saved_tickets["resolution_hours"])


def test_integrity_dates_and_costs(generated_data) -> None:
    assets, tickets, _ = generated_data
    summary = validate_generated_data(assets, tickets)

    assert assets["asset_id"].is_unique
    assert tickets["ticket_id"].is_unique
    assert set(tickets["asset_id"]).issubset(set(assets["asset_id"]))
    assert (assets["purchase_date"] < pd.Timestamp(HISTORY_START)).all()
    assert (tickets["open_date"] >= pd.Timestamp(HISTORY_START)).all()
    assert (tickets["open_date"] < pd.Timestamp(OBS_END)).all()
    assert (tickets["close_date"] > tickets["open_date"]).all()
    assert (
        (tickets["close_date"] - tickets["open_date"]).dt.total_seconds() / 3600
        == tickets["resolution_hours"]
    ).all()
    assert (assets["maintenance_cost_usd"] > 0).all()
    assert (assets["maintenance_cost_usd"] < assets["reimage_cost_usd"]).all()
    assert (assets["reimage_cost_usd"] < assets["replacement_cost_usd"]).all()
    assert 1500 <= len(tickets) <= 2500
    assert summary.historical_tickets > 0
    assert summary.observation_tickets > 0


def test_minimum_no_ticket_and_recurrence_rates(generated_data) -> None:
    assets, tickets, _ = generated_data
    summary = validate_generated_data(assets, tickets)

    assert summary.assets_without_tickets / len(assets) >= 0.15
    assert summary.recurrent_observation_tickets / summary.observation_tickets >= 0.20


def test_problem_group_dominates_incidents_hours_and_recurrences(
    generated_data,
) -> None:
    assets, tickets, _ = generated_data
    summary = validate_generated_data(assets, tickets)
    target_mask = pd.Series(True, index=summary.group_metrics.index)
    for column, value in zip(GROUP_COLUMNS, TARGET_GROUP, strict=True):
        target_mask &= summary.group_metrics[column].eq(value)

    target = summary.group_metrics.loc[target_mask].iloc[0]

    assert target["ticket_count"] >= 10
    assert target["ticket_count"] == summary.group_metrics["ticket_count"].max()
    assert (
        target["resolution_hours_total"]
        == summary.group_metrics["resolution_hours_total"].max()
    )
    assert target["recurrent_count"] == summary.group_metrics["recurrent_count"].max()
    assert tickets["ticket_id"].is_unique
    assert len(assets) == 200


@pytest.mark.parametrize(
    ("gap", "expected_recurrent"),
    [
        (timedelta(0), True),
        (timedelta(days=29, hours=23), True),
        (timedelta(days=30), False),
    ],
)
def test_recurrence_window_uses_inclusive_zero_and_exclusive_30_day_boundary(
    gap: timedelta,
    expected_recurrent: bool,
) -> None:
    previous_open = datetime(2026, 7, 1, 9)
    previous_close = previous_open + timedelta(hours=1)
    current_open = previous_close + gap
    tickets = pd.DataFrame(
        [
            {
                "ticket_id": "TCK-0001",
                "asset_id": "AST-0001",
                "category": "Hardware",
                "open_date": previous_open,
                "close_date": previous_close,
                "resolution_hours": 1.0,
            },
            {
                "ticket_id": "TCK-0002",
                "asset_id": "AST-0001",
                "category": "Hardware",
                "open_date": current_open,
                "close_date": current_open + timedelta(hours=1),
                "resolution_hours": 1.0,
            },
        ]
    )

    recurrent = mark_recurrent_tickets(tickets)

    assert recurrent.tolist() == [False, expected_recurrent]
