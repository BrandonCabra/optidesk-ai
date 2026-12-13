from __future__ import annotations

import itertools
import random
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from scripts.generate_data import OBS_END, OBS_START, REFERENCE_DATE
from src.analytics import GROUP_COLUMNS
from src.config import AppSettings
from src.optimizer import (
    INTERVENTION_ORDER,
    InterventionOption,
    OptimizerError,
    SimulationResult,
    build_options,
    compute_roi,
    solve_mckp,
)


def make_settings(**overrides: object) -> AppSettings:
    return AppSettings(_env_file=None, **overrides)


def make_asset(
    asset_id: str,
    *,
    site: str = "Sede Norte",
    maintenance_cost_usd: int = 100,
    reimage_cost_usd: int = 200,
    replacement_cost_usd: int = 300,
) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "site": site,
        "manufacturer": "Dell",
        "model": "Latitude 5420",
        "os_name": "Windows 11",
        "os_version": "23H2",
        "maintenance_cost_usd": maintenance_cost_usd,
        "reimage_cost_usd": reimage_cost_usd,
        "replacement_cost_usd": replacement_cost_usd,
    }


def make_ticket(
    asset_id: str,
    opened: pd.Timestamp,
    *,
    hours: float = 4.0,
    closed: pd.Timestamp | None = None,
) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "open_date": opened,
        "close_date": closed or opened + pd.Timedelta(hours=hours),
        "resolution_hours": hours,
    }


def make_ifo_rows(
    assets: list[dict[str, object]],
    *,
    critical_sites: set[str] | None = None,
    insufficient_sites: set[str] | None = None,
) -> pd.DataFrame:
    critical_sites = critical_sites if critical_sites is not None else {"Sede Norte"}
    insufficient_sites = insufficient_sites if insufficient_sites is not None else set()
    groups = {
        tuple(asset[column] for column in GROUP_COLUMNS): asset for asset in assets
    }
    return pd.DataFrame(
        [
            {
                **dict(zip(GROUP_COLUMNS, key, strict=True)),
                "is_critical": key[0] in critical_sites,
                "insufficient_sample": key[0] in insufficient_sites,
            }
            for key in groups
        ]
    )


def make_option(
    asset_id: str,
    intervention: str,
    cost: int,
    hours: float,
) -> InterventionOption:
    return InterventionOption(
        asset_id=asset_id,
        intervention=intervention,  # type: ignore[arg-type]
        cost_usd=cost,
        hours_recovered=hours,
    )


def brute_force(
    groups: list[list[InterventionOption]],
    budget_usd: int,
) -> tuple[list[InterventionOption], int, int]:
    ordered_groups = sorted(groups, key=lambda group: group[0].asset_id)
    best_plan: list[InterventionOption] = []
    best_milli_hours = 0
    best_cost = 0
    best_tie_key = tuple(3 for _ in ordered_groups)

    choices = [[None, *group] for group in ordered_groups]
    for combination in itertools.product(*choices):
        plan = [option for option in combination if option is not None]
        cost = sum(option.cost_usd for option in plan)
        if cost > budget_usd:
            continue
        milli_hours = sum(round(option.hours_recovered * 1000) for option in plan)
        selected_by_asset = {
            option.asset_id: INTERVENTION_ORDER[option.intervention] for option in plan
        }
        tie_key = tuple(
            selected_by_asset.get(group[0].asset_id, 3) for group in ordered_groups
        )
        is_better = milli_hours > best_milli_hours or (
            milli_hours == best_milli_hours
            and (cost < best_cost or (cost == best_cost and tie_key < best_tie_key))
        )
        if is_better:
            best_plan = plan
            best_milli_hours = milli_hours
            best_cost = cost
            best_tie_key = tie_key
    return best_plan, best_milli_hours, best_cost


def selected_signature(result: SimulationResult) -> list[tuple[str, str]]:
    return [(option.asset_id, option.intervention) for option in result.selected]


def test_build_options_joins_group_flags_and_constructs_three_options() -> None:
    assets = [make_asset("AST-1")]
    tickets = pd.DataFrame(
        [make_ticket("AST-1", pd.Timestamp(OBS_START) + pd.Timedelta(days=1), hours=10)]
    )

    groups, minimum_cost = build_options(
        pd.DataFrame(assets),
        tickets,
        make_ifo_rows(assets),
        make_settings(),
        REFERENCE_DATE,
    )

    assert len(groups) == 1
    assert [option.intervention for option in groups[0]] == [
        "MAINTENANCE",
        "REIMAGE",
        "REPLACE",
    ]
    assert [option.cost_usd for option in groups[0]] == [100, 200, 300]
    assert [option.hours_recovered for option in groups[0]] == pytest.approx(
        [2.5, 5.5, 8.5]
    )
    assert minimum_cost == 100


def test_build_options_filters_group_eligibility_and_assets_without_hours() -> None:
    assets = [
        make_asset("AST-CRITICAL"),
        make_asset("AST-NONCRITICAL", site="Sede Sur"),
        make_asset("AST-INSUFFICIENT", site="Sede Este"),
        make_asset("AST-NO-TICKET", site="Sede Oeste"),
    ]
    tickets = pd.DataFrame(
        [
            make_ticket("AST-CRITICAL", pd.Timestamp(OBS_START) + pd.Timedelta(days=1)),
            make_ticket(
                "AST-NONCRITICAL", pd.Timestamp(OBS_START) + pd.Timedelta(days=1)
            ),
            make_ticket(
                "AST-INSUFFICIENT", pd.Timestamp(OBS_START) + pd.Timedelta(days=1)
            ),
        ]
    )
    ifo_df = make_ifo_rows(
        assets,
        critical_sites={"Sede Norte", "Sede Este"},
        insufficient_sites={"Sede Este"},
    )

    groups, minimum_cost = build_options(
        pd.DataFrame(assets), tickets, ifo_df, make_settings(), REFERENCE_DATE
    )

    assert [[option.asset_id for option in group] for group in groups] == [
        ["AST-CRITICAL"] * 3
    ]
    assert minimum_cost == 100


def test_build_options_uses_exact_shared_observation_window() -> None:
    assets = [make_asset("AST-1")]
    tickets = pd.DataFrame(
        [
            make_ticket(
                "AST-1",
                pd.Timestamp(OBS_START),
                hours=2,
                closed=pd.Timestamp(OBS_END) + pd.Timedelta(days=1),
            ),
            make_ticket(
                "AST-1",
                pd.Timestamp(OBS_END) - pd.Timedelta(nanoseconds=1),
                hours=3,
            ),
            make_ticket("AST-1", pd.Timestamp(OBS_END), hours=5),
            make_ticket(
                "AST-1",
                pd.Timestamp(OBS_START) - pd.Timedelta(days=1),
                hours=7,
            ),
        ]
    )

    groups, _ = build_options(
        pd.DataFrame(assets),
        tickets,
        make_ifo_rows(assets),
        make_settings(),
        REFERENCE_DATE,
    )

    assert groups[0][0].hours_recovered == pytest.approx(1.25)
    assert groups[0][1].hours_recovered == pytest.approx(2.75)
    assert groups[0][2].hours_recovered == pytest.approx(4.25)


def test_build_options_accepts_an_exact_datetime_cutoff() -> None:
    assets = [make_asset("AST-1")]
    cutoff = pd.Timestamp(REFERENCE_DATE) + pd.Timedelta(hours=12)
    tickets = pd.DataFrame(
        [
            make_ticket("AST-1", cutoff - pd.Timedelta(nanoseconds=1), hours=4),
            make_ticket("AST-1", cutoff, hours=9),
        ]
    )

    groups, _ = build_options(
        pd.DataFrame(assets),
        tickets,
        make_ifo_rows(assets),
        make_settings(),
        cutoff,
    )

    assert groups[0][0].hours_recovered == pytest.approx(1.0)


def test_build_options_rejects_duplicate_ifo_groups() -> None:
    assets = [make_asset("AST-1")]
    ifo_df = pd.concat([make_ifo_rows(assets), make_ifo_rows(assets)])

    with pytest.raises(OptimizerError, match="one row per group"):
        build_options(
            pd.DataFrame(assets),
            pd.DataFrame(columns=["asset_id", "open_date", "resolution_hours"]),
            ifo_df,
            make_settings(),
            REFERENCE_DATE,
        )


def test_build_options_returns_empty_groups_and_zero_minimum_without_candidates() -> (
    None
):
    assets = [make_asset("AST-1", site="Sede Sur")]

    groups, minimum_cost = build_options(
        pd.DataFrame(assets),
        pd.DataFrame(columns=["asset_id", "open_date", "resolution_hours"]),
        make_ifo_rows(assets, critical_sites=set()),
        make_settings(),
        REFERENCE_DATE,
    )

    assert groups == []
    assert minimum_cost == 0


def test_minimum_available_budget_boundary() -> None:
    assets = [make_asset("AST-1")]
    groups, minimum_cost = build_options(
        pd.DataFrame(assets),
        pd.DataFrame(
            [make_ticket("AST-1", pd.Timestamp(OBS_START) + pd.Timedelta(days=1))]
        ),
        make_ifo_rows(assets),
        make_settings(),
        REFERENCE_DATE,
    )

    below_minimum = solve_mckp(groups, minimum_cost - 1)
    at_minimum = solve_mckp(groups, minimum_cost)

    assert minimum_cost == 100
    assert below_minimum.selected == []
    assert at_minimum.selected == [groups[0][0]]


def test_candidate_limit_and_minimum_cost_apply_after_top_300_selection() -> None:
    assets = [
        make_asset(
            f"AST-{index:04d}",
            maintenance_cost_usd=index + 1,
            reimage_cost_usd=index + 1001,
            replacement_cost_usd=index + 2001,
        )
        for index in range(301)
    ]
    tickets = pd.DataFrame(
        [
            make_ticket(
                asset["asset_id"],
                pd.Timestamp(OBS_START) + pd.Timedelta(days=1),
                hours=index + 1,
            )
            for index, asset in enumerate(assets)
        ]
    )

    groups, minimum_cost = build_options(
        pd.DataFrame(assets),
        tickets,
        make_ifo_rows(assets),
        make_settings(optimizer_max_candidates=300),
        REFERENCE_DATE,
    )

    assert len(groups) == 300
    assert groups[0][0].asset_id == "AST-0001"
    assert groups[-1][0].asset_id == "AST-0300"
    assert minimum_cost == 2
    assert all(len(group) == 3 for group in groups)


def test_intervention_option_is_frozen() -> None:
    option = make_option("AST-1", "MAINTENANCE", 100, 2.5)

    with pytest.raises(FrozenInstanceError):
        option.cost_usd = 200  # type: ignore[misc]


def test_suffix_dp_matches_brute_force_for_small_instances() -> None:
    rng = random.Random(20261212)
    hour_values = [0.0, 0.0004, 1.0, 1.2345, 2.0, 3.0]
    for case in range(16):
        asset_count = 1 + case % 5
        groups = []
        for asset_index in range(asset_count):
            asset_id = f"AST-{asset_index:02d}"
            options = [
                make_option(
                    asset_id,
                    intervention,
                    rng.randint(1, 15),
                    rng.choice(hour_values),
                )
                for intervention in ("MAINTENANCE", "REIMAGE", "REPLACE")
            ]
            groups.append(options)
        rng.shuffle(groups)
        budget = rng.randint(0, 35)
        expected_plan, expected_mh, expected_cost = brute_force(groups, budget)

        result = solve_mckp(groups, budget)

        assert selected_signature(result) == [
            (option.asset_id, option.intervention) for option in expected_plan
        ]
        assert round(result.total_hours_recovered * 1000) == expected_mh
        assert result.total_cost_usd == expected_cost
        assert result.total_cost_usd <= budget
        assert len({option.asset_id for option in result.selected}) == len(
            result.selected
        )


def test_solver_prefers_more_hours_then_lower_cost() -> None:
    groups = [
        [make_option("A", "MAINTENANCE", 50, 5.0)],
        [make_option("B", "MAINTENANCE", 80, 5.0)],
        [make_option("C", "MAINTENANCE", 70, 4.0)],
    ]

    result = solve_mckp(groups, 80)

    assert selected_signature(result) == [("A", "MAINTENANCE")]
    assert result.total_hours_recovered == 5.0
    assert result.total_cost_usd == 50


def test_solver_prefers_earlier_asset_when_hours_and_cost_tie() -> None:
    groups = [
        [make_option(asset_id, "MAINTENANCE", 60, 4.0)] for asset_id in ("C", "A", "B")
    ]

    result = solve_mckp(groups, 120)

    assert selected_signature(result) == [
        ("A", "MAINTENANCE"),
        ("B", "MAINTENANCE"),
    ]


def test_solver_prefers_intervention_type_in_specified_order() -> None:
    groups = [
        [
            make_option("X", "REPLACE", 60, 3.0),
            make_option("X", "REIMAGE", 60, 3.0),
            make_option("X", "MAINTENANCE", 60, 3.0),
        ]
    ]

    result = solve_mckp(groups, 60)

    assert selected_signature(result) == [("X", "MAINTENANCE")]


def test_solver_uses_higher_recovery_option_for_same_asset() -> None:
    groups = [
        [
            make_option("X", "MAINTENANCE", 50, 1.0),
            make_option("X", "REIMAGE", 70, 2.0),
            make_option("X", "REPLACE", 90, 4.0),
        ]
    ]

    result = solve_mckp(groups, 90)

    assert selected_signature(result) == [("X", "REPLACE")]
    assert result.total_cost_usd == 90


def test_solver_skips_options_more_expensive_than_budget() -> None:
    groups = [[make_option("X", "REPLACE", 101, 10.0)]]

    result = solve_mckp(groups, 100)

    assert result.selected == []
    assert result.budget_remaining_usd == 100


def test_solver_empty_groups_and_zero_budget_are_no_intervention() -> None:
    empty_result = solve_mckp([], 50)
    zero_budget_result = solve_mckp([[make_option("X", "MAINTENANCE", 50, 10.0)]], 0)

    assert empty_result == SimulationResult([], 0, 0.0, 0, 50)
    assert zero_budget_result.selected == []
    assert zero_budget_result.total_cost_usd == 0


@pytest.mark.parametrize("budget", [-1, 10_001, 1.5, True])
def test_solver_rejects_invalid_budget(budget: object) -> None:
    with pytest.raises(OptimizerError, match="budget_usd"):
        solve_mckp([], budget)  # type: ignore[arg-type]


def test_solver_rejects_duplicate_candidate_ids_and_invalid_options() -> None:
    with pytest.raises(OptimizerError, match="duplicate candidate"):
        solve_mckp(
            [
                [make_option("X", "MAINTENANCE", 10, 1.0)],
                [make_option("X", "REIMAGE", 20, 2.0)],
            ],
            100,
        )
    with pytest.raises(OptimizerError, match="finite non-negative"):
        solve_mckp([[make_option("Y", "MAINTENANCE", 10, float("nan"))]], 100)
    with pytest.raises(OptimizerError, match="positive integer"):
        solve_mckp([[make_option("Z", "MAINTENANCE", 0, 1.0)]], 100)


def test_solver_rejects_non_option_group_members() -> None:
    with pytest.raises(OptimizerError, match="InterventionOption"):
        solve_mckp([[object()]], 100)  # type: ignore[list-item]


def test_solver_rejects_empty_option_asset_id() -> None:
    with pytest.raises(OptimizerError, match="asset_id must be non-empty text"):
        solve_mckp([[make_option("", "MAINTENANCE", 10, 1.0)]], 100)


def test_solver_rejects_unhashable_option_asset_id() -> None:
    option = InterventionOption(
        asset_id=["AST-1"],  # type: ignore[arg-type]
        intervention="MAINTENANCE",
        cost_usd=10,
        hours_recovered=1.0,
    )

    with pytest.raises(OptimizerError, match="asset_id must be non-empty text"):
        solve_mckp([[option]], 100)


def test_result_is_deterministic_and_roi_is_left_for_caller() -> None:
    groups = [
        [make_option("B", "MAINTENANCE", 10, 2.0)],
        [make_option("A", "MAINTENANCE", 10, 2.0)],
    ]

    first = solve_mckp(groups, 10)
    second = solve_mckp(groups, 10)

    assert selected_signature(first) == selected_signature(second)
    assert first.roi_per_item == []
    assert len(first.selected) == 1
    assert compute_roi(first.selected[0], 50.0) == pytest.approx(9.0)
    assert compute_roi(first.selected[0], 5.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("hours", "hourly_cost", "expected_roi"),
    [
        (4.0, 50.0, 1.0),
        (1.0, 50.0, -0.5),
        (0.0, 50.0, -1.0),
    ],
)
def test_compute_roi_known_values(
    hours: float,
    hourly_cost: float,
    expected_roi: float,
) -> None:
    option = make_option("A", "MAINTENANCE", 100, hours)

    assert compute_roi(option, hourly_cost) == pytest.approx(expected_roi)


@pytest.mark.parametrize(
    ("cost", "hourly_cost"),
    [(0, 50.0), (-1, 50.0), (100, 0.0), (100, float("inf"))],
)
def test_compute_roi_rejects_invalid_denominator_or_rate(
    cost: int,
    hourly_cost: float,
) -> None:
    option = make_option("A", "MAINTENANCE", cost, 2.0)

    with pytest.raises(OptimizerError):
        compute_roi(option, hourly_cost)
