from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from scripts.generate_data import REFERENCE_DATE
from src.analytics import (
    GROUP_COLUMNS,
    AnalyticsDataError,
    AnalyticsSchemaError,
    compute_global_kpis,
    compute_ifo,
    mark_recurrent_tickets,
)
from src.config import AppSettings

OBSERVATION_END = pd.Timestamp(REFERENCE_DATE)
OBSERVATION_START = OBSERVATION_END - pd.Timedelta(days=90)


def make_settings(**overrides: object) -> AppSettings:
    return AppSettings(_env_file=None, **overrides)


def make_asset(
    asset_id: str,
    *,
    site: str = "Sede Norte",
    manufacturer: str = "Dell",
    model: str = "Latitude 5420",
    os_name: str = "Windows 11",
    os_version: str = "23H2",
) -> dict[str, str]:
    return {
        "asset_id": asset_id,
        "site": site,
        "manufacturer": manufacturer,
        "model": model,
        "os_name": os_name,
        "os_version": os_version,
    }


def make_ticket(
    ticket_id: str,
    asset_id: str,
    *,
    category: str = "Hardware",
    opened: pd.Timestamp | datetime | None = None,
    closed: pd.Timestamp | datetime | None = None,
    hours: float = 2.0,
) -> dict[str, object]:
    open_date = (
        opened if opened is not None else OBSERVATION_START + pd.Timedelta(days=1)
    )
    close_date = closed if closed is not None else open_date + pd.Timedelta(hours=hours)
    return {
        "ticket_id": ticket_id,
        "asset_id": asset_id,
        "category": category,
        "open_date": open_date,
        "close_date": close_date,
        "resolution_hours": hours,
    }


def run_analysis(
    assets: list[dict[str, str]],
    tickets: list[dict[str, object]],
    *,
    settings: AppSettings | None = None,
    reference_date: date | datetime | pd.Timestamp = REFERENCE_DATE,
) -> pd.DataFrame:
    ticket_columns = [
        "ticket_id",
        "asset_id",
        "category",
        "open_date",
        "close_date",
        "resolution_hours",
    ]
    return compute_ifo(
        pd.DataFrame(assets),
        pd.DataFrame(tickets, columns=ticket_columns),
        settings or make_settings(),
        reference_date=reference_date,
    )


def result_for_site(results: pd.DataFrame, site: str) -> pd.Series:
    return results.loc[results["site"] == site].iloc[0]


def test_groups_assets_by_all_five_dimensions() -> None:
    assets = [
        make_asset("AST-1"),
        make_asset("AST-2"),
        make_asset("AST-3", os_version="24H2"),
    ]

    results = run_analysis(assets, [])

    assert len(results) == 2
    counts = results.set_index("os_version")["asset_count"].to_dict()
    assert counts == {"23H2": 2, "24H2": 1}
    assert list(results.columns) == [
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


def test_preserves_groups_without_tickets_with_zero_ifo() -> None:
    assets = [make_asset("AST-1"), make_asset("AST-2", site="Sede Sur")]
    tickets = [make_ticket("TCK-1", "AST-1")]

    results = run_analysis(assets, tickets)
    no_ticket_group = result_for_site(results, "Sede Sur")

    assert no_ticket_group["ticket_count"] == 0
    assert (
        no_ticket_group[["F_raw", "F_norm", "H_raw", "H_norm", "R", "ifo_score"]]
        .eq(0.0)
        .all()
    )


def test_calculates_frequency_per_100_asset_months_exactly() -> None:
    assets = [make_asset("AST-1"), make_asset("AST-2")]
    tickets = [
        make_ticket(
            f"TCK-{index}", "AST-1", opened=OBSERVATION_START + pd.Timedelta(days=index)
        )
        for index in range(1, 4)
    ]

    result = run_analysis(assets, tickets).iloc[0]

    assert result["ticket_count"] == 3
    assert result["asset_count"] == 2
    assert result["F_raw"] == pytest.approx((3 / (2 * (90 / 30))) * 100)


def test_calculates_support_hours_per_asset_exactly() -> None:
    assets = [make_asset("AST-1"), make_asset("AST-2")]
    tickets = [
        make_ticket("TCK-1", "AST-1", hours=4),
        make_ticket("TCK-2", "AST-2", hours=8),
    ]

    result = run_analysis(assets, tickets).iloc[0]

    assert result["H_raw"] == 6.0


def test_recurrence_requires_same_asset_and_category() -> None:
    opened = OBSERVATION_START + pd.Timedelta(days=1)
    tickets = pd.DataFrame(
        [
            make_ticket("TCK-1", "AST-1", opened=opened),
            make_ticket("TCK-2", "AST-1", opened=opened + pd.Timedelta(days=2)),
            make_ticket(
                "TCK-3",
                "AST-1",
                category="Network",
                opened=opened + pd.Timedelta(days=3),
            ),
            make_ticket(
                "TCK-4",
                "AST-2",
                opened=opened + pd.Timedelta(days=3),
            ),
        ]
    )

    marked = mark_recurrent_tickets(tickets, recurrence_window_days=30)

    assert marked["is_recurrent"].tolist() == [False, True, False, False]


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        (timedelta(0), True),
        (timedelta(days=29, hours=23), True),
        (timedelta(days=30), False),
    ],
)
def test_recurrence_uses_zero_inclusive_and_30_day_exclusive_boundary(
    gap: timedelta,
    expected: bool,
) -> None:
    previous_close = datetime(2026, 6, 1, 9)
    tickets = pd.DataFrame(
        [
            make_ticket(
                "TCK-1",
                "AST-1",
                opened=previous_close - timedelta(hours=1),
                closed=previous_close,
            ),
            make_ticket(
                "TCK-2",
                "AST-1",
                opened=previous_close + gap,
            ),
        ]
    )

    marked = mark_recurrent_tickets(tickets, recurrence_window_days=30)

    assert marked["is_recurrent"].tolist() == [False, expected]


def test_overlapping_previous_ticket_is_not_a_recurrence() -> None:
    previous_open = datetime(2026, 6, 1, 9)
    tickets = pd.DataFrame(
        [
            make_ticket(
                "TCK-1",
                "AST-1",
                opened=previous_open,
                closed=previous_open + timedelta(days=4),
            ),
            make_ticket(
                "TCK-2",
                "AST-1",
                opened=previous_open + timedelta(days=2),
            ),
        ]
    )

    marked = mark_recurrent_tickets(tickets, recurrence_window_days=30)

    assert marked["is_recurrent"].tolist() == [False, False]


def test_historical_ticket_is_only_used_as_recurrence_reference() -> None:
    assets = [make_asset("AST-1")]
    tickets = [
        make_ticket(
            "TCK-H",
            "AST-1",
            opened=OBSERVATION_START - pd.Timedelta(days=3),
            closed=OBSERVATION_START - pd.Timedelta(days=2),
            hours=5,
        ),
        make_ticket(
            "TCK-O",
            "AST-1",
            opened=OBSERVATION_START + pd.Timedelta(days=1),
            hours=7,
        ),
    ]

    result = run_analysis(assets, tickets).iloc[0]

    assert result["ticket_count"] == 1
    assert result["resolution_hours_total"] == 7.0
    assert result["H_raw"] == 7.0
    assert result["R"] == 1.0


def test_history_selection_uses_close_date_not_historical_open_date() -> None:
    assets = [make_asset("AST-1")]
    history_start = OBSERVATION_START - pd.Timedelta(days=30)
    previous_close = OBSERVATION_START - pd.Timedelta(days=2)
    tickets = [
        make_ticket(
            "TCK-OLD",
            "AST-1",
            opened=history_start - pd.Timedelta(days=10),
            closed=previous_close,
            hours=5,
        ),
        make_ticket(
            "TCK-OBS",
            "AST-1",
            opened=OBSERVATION_START + pd.Timedelta(days=1),
            hours=7,
        ),
    ]

    result = run_analysis(assets, tickets).iloc[0]

    assert result["ticket_count"] == 1
    assert result["resolution_hours_total"] == 7.0
    assert result["R"] == 1.0


def test_normalized_values_are_percentile_ranks_in_zero_to_one_scale() -> None:
    assets = [
        make_asset("AST-A", site="Site A"),
        make_asset("AST-B", site="Site B"),
        make_asset("AST-C", site="Site C"),
    ]
    tickets = [
        make_ticket("TCK-A", "AST-A", hours=1),
        make_ticket("TCK-B1", "AST-B", hours=2),
        make_ticket(
            "TCK-B2",
            "AST-B",
            opened=OBSERVATION_START + pd.Timedelta(days=2),
            hours=2,
        ),
        *[
            make_ticket(
                f"TCK-C{index}",
                "AST-C",
                opened=OBSERVATION_START + pd.Timedelta(days=index),
                hours=3,
            )
            for index in range(1, 4)
        ],
    ]

    results = (
        run_analysis(assets, tickets)
        .set_index("site")
        .loc[["Site A", "Site B", "Site C"]]
    )

    assert results["F_norm"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert results["H_norm"].between(0.0, 1.0).all()


def test_constant_indicator_normalizes_to_zero() -> None:
    assets = [make_asset("AST-A", site="Site A"), make_asset("AST-B", site="Site B")]
    tickets = [
        make_ticket("TCK-A", "AST-A", hours=1),
        make_ticket("TCK-B", "AST-B", hours=10),
    ]

    results = run_analysis(assets, tickets)

    assert results["F_raw"].nunique() == 1
    assert results["F_norm"].eq(0.0).all()


def test_ifo_uses_configured_weights_and_design_scale() -> None:
    assets = [make_asset("AST-A", site="Site A"), make_asset("AST-B", site="Site B")]
    tickets = [
        make_ticket("TCK-A1", "AST-A", hours=2),
        make_ticket(
            "TCK-A2",
            "AST-A",
            opened=OBSERVATION_START + pd.Timedelta(days=2),
            hours=4,
        ),
        make_ticket("TCK-B1", "AST-B", hours=1),
    ]
    configured = make_settings(
        ifo_weight_f=0.2,
        ifo_weight_h=0.3,
        ifo_weight_r=0.5,
    )

    result = result_for_site(
        run_analysis(assets, tickets, settings=configured), "Site A"
    )
    expected = 100.0 * (
        0.2 * result["F_norm"] + 0.3 * result["H_norm"] + 0.5 * result["R"]
    )

    assert result["R"] == 0.5
    assert result["ifo_score"] == pytest.approx(expected)


def test_critical_classification_uses_strictly_greater_than_threshold() -> None:
    assets = [make_asset("AST-A", site="Site A"), make_asset("AST-B", site="Site B")]
    tickets = [
        make_ticket("TCK-A", "AST-A", hours=1),
        make_ticket("TCK-B", "AST-B", hours=10),
    ]
    baseline = run_analysis(assets, tickets)
    threshold = float(baseline["ifo_score"].max())
    equal_threshold_results = run_analysis(
        assets,
        tickets,
        settings=make_settings(ifo_critical_threshold=threshold),
    )
    lower_threshold_results = run_analysis(
        assets,
        tickets,
        settings=make_settings(ifo_critical_threshold=threshold - 0.01),
    )

    assert not equal_threshold_results["is_critical"].any()
    assert lower_threshold_results["is_critical"].any()


def test_insufficient_sample_does_not_remove_groups() -> None:
    assets = [
        make_asset("AST-0", site="No tickets"),
        make_asset("AST-1", site="One ticket"),
        make_asset("AST-2", site="Two tickets"),
    ]
    tickets = [
        make_ticket("TCK-1", "AST-1"),
        make_ticket("TCK-2", "AST-2"),
        make_ticket("TCK-3", "AST-2", opened=OBSERVATION_START + pd.Timedelta(days=2)),
    ]

    results = run_analysis(
        assets,
        tickets,
        settings=make_settings(min_sample_tickets=2),
    ).set_index("site")

    assert len(results) == 3
    assert results.loc["No tickets", "insufficient_sample"]
    assert results.loc["One ticket", "insufficient_sample"]
    assert not results.loc["Two tickets", "insufficient_sample"]


def test_top_five_contains_exactly_five_groups_when_available() -> None:
    assets = [make_asset(f"AST-{index}", site=f"Site {index}") for index in range(7)]
    tickets = [
        make_ticket(
            f"TCK-{index}",
            f"AST-{index}",
            hours=index + 1,
        )
        for index in range(7)
    ]

    results = run_analysis(assets, tickets)

    assert results["is_top_5"].sum() == 5
    assert results.loc[results["is_top_5"], "rank"].tolist() == [1, 2, 3, 4, 5]


def test_tied_ranks_are_ordered_lexicographically_independent_of_input_order() -> None:
    assets = [make_asset(f"AST-{letter}", site=f"Site {letter}") for letter in "ABCDEF"]
    tickets = [
        make_ticket(f"TCK-{letter}", f"AST-{letter}", hours=1) for letter in "ABCDEF"
    ]
    first = run_analysis(assets, tickets)
    shuffled = run_analysis(list(reversed(assets)), list(reversed(tickets)))

    assert first["ifo_score"].nunique() == 1
    assert first["site"].tolist() == [f"Site {letter}" for letter in "ABCDEF"]
    assert first["rank"].tolist() == [1, 2, 3, 4, 5, 6]
    assert first["is_top_5"].sum() == 5
    pdt.assert_frame_equal(
        first[["group_key", "rank", "is_top_5"]],
        shuffled[["group_key", "rank", "is_top_5"]],
    )


def test_no_ticket_groups_avoid_division_by_zero() -> None:
    assets = [make_asset("AST-1"), make_asset("AST-2", site="Site B")]

    results = run_analysis(assets, [])

    numeric = results.select_dtypes(include="number")
    assert numeric.notna().all().all()
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()
    assert results["ifo_score"].eq(0.0).all()


def test_empty_dataframes_with_valid_schemas_are_handled_explicitly() -> None:
    empty_tickets = pd.DataFrame(
        columns=[
            "ticket_id",
            "asset_id",
            "category",
            "open_date",
            "close_date",
            "resolution_hours",
        ]
    )
    assets = [make_asset("AST-1")]
    results = compute_ifo(
        pd.DataFrame(assets),
        empty_tickets,
        make_settings(),
        reference_date=REFERENCE_DATE,
    )
    empty_assets = pd.DataFrame(columns=["asset_id", *GROUP_COLUMNS])
    no_assets_result = compute_ifo(
        empty_assets,
        empty_tickets,
        make_settings(),
        reference_date=REFERENCE_DATE,
    )

    assert len(results) == 1
    assert results.iloc[0]["ifo_score"] == 0.0
    assert no_assets_result.empty
    assert list(no_assets_result.columns) == list(results.columns)


def test_missing_required_columns_raise_specific_schema_error() -> None:
    with pytest.raises(AnalyticsSchemaError, match="assets"):
        compute_ifo(
            pd.DataFrame(columns=["asset_id"]),
            pd.DataFrame(
                columns=[
                    "ticket_id",
                    "asset_id",
                    "category",
                    "open_date",
                    "close_date",
                    "resolution_hours",
                ]
            ),
            make_settings(),
            reference_date=REFERENCE_DATE,
        )


def test_date_reference_is_midnight_exclusive_observation_cutoff() -> None:
    assets = [make_asset("AST-1")]
    tickets = [
        make_ticket(
            "TCK-IN",
            "AST-1",
            opened=OBSERVATION_START,
        ),
        make_ticket(
            "TCK-LAST-INSTANT",
            "AST-1",
            opened=OBSERVATION_END - pd.Timedelta(nanoseconds=1),
        ),
        make_ticket(
            "TCK-AT-CUTOFF",
            "AST-1",
            opened=OBSERVATION_END,
        ),
    ]

    result = run_analysis(assets, tickets).iloc[0]

    assert result["ticket_count"] == 2


def test_datetime_reference_is_an_exact_exclusive_instant() -> None:
    assets = [make_asset("AST-1")]
    cutoff = OBSERVATION_END + pd.Timedelta(hours=12)
    tickets = [
        make_ticket(
            "TCK-BEFORE-CUTOFF",
            "AST-1",
            opened=cutoff - pd.Timedelta(nanoseconds=1),
        ),
        make_ticket(
            "TCK-AT-CUTOFF",
            "AST-1",
            opened=cutoff,
        ),
    ]

    result = run_analysis(assets, tickets, reference_date=cutoff).iloc[0]

    assert result["ticket_count"] == 1


def test_no_numeric_nan_or_infinity_with_mixed_ticket_counts() -> None:
    assets = [make_asset("AST-1"), make_asset("AST-2", site="Site B")]
    tickets = [make_ticket("TCK-1", "AST-1")]

    results = run_analysis(assets, tickets)
    numeric = results.select_dtypes(include="number")

    assert numeric.notna().all().all()
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()


def test_analysis_does_not_mutate_input_dataframes() -> None:
    assets = pd.DataFrame([make_asset("AST-1")])
    tickets = pd.DataFrame([make_ticket("TCK-1", "AST-1")])
    assets_before = assets.copy(deep=True)
    tickets_before = tickets.copy(deep=True)

    compute_ifo(assets, tickets, make_settings(), reference_date=REFERENCE_DATE)
    mark_recurrent_tickets(tickets, recurrence_window_days=30)

    pdt.assert_frame_equal(assets, assets_before)
    pdt.assert_frame_equal(tickets, tickets_before)


def test_global_kpis_return_sin_datos_when_no_group_has_tickets() -> None:
    results = run_analysis([make_asset("AST-1")], [])

    kpis = compute_global_kpis(results)

    assert kpis == {
        "total_tickets": 0,
        "total_support_hours": 0.0,
        "ifo_average": "Sin datos",
        "critical_groups": 0,
    }


def test_global_kpis_aggregate_observation_values() -> None:
    assets = [make_asset("AST-1", site="Site A"), make_asset("AST-2", site="Site B")]
    tickets = [
        make_ticket("TCK-1", "AST-1", hours=2),
        make_ticket("TCK-2", "AST-2", hours=4),
    ]
    results = run_analysis(assets, tickets)

    kpis = compute_global_kpis(results)

    assert kpis["total_tickets"] == 2
    assert kpis["total_support_hours"] == 6.0
    assert isinstance(kpis["ifo_average"], float)


def test_tickets_referencing_unknown_assets_are_rejected() -> None:
    with pytest.raises(AnalyticsDataError, match="absent from assets"):
        run_analysis([make_asset("AST-1")], [make_ticket("TCK-1", "AST-UNKNOWN")])
