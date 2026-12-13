from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pandas.testing as pdt
import pytest

from scripts.generate_data import REFERENCE_DATE
from src import pipeline as pipeline_module
from src.analytics import compute_global_kpis
from src.config import AppSettings
from src.ingestion import (
    ASSETS_COLUMNS,
    TICKETS_COLUMNS,
    SchemaValidationError,
    ValidationReport,
    load_assets,
    load_tickets,
    validate_assets,
    validate_tickets,
)
from src.optimizer import (
    InterventionOption,
    OptimizerError,
    compute_roi,
)
from src.pipeline import (
    PipelineResult,
    SimulationExecution,
    run_analysis,
    run_simulation,
)


def make_settings(
    data_dir: Path,
    **overrides: object,
) -> AppSettings:
    return AppSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        data_source="local",
        local_data_dir=data_dir,
        **overrides,
    )


def make_asset(
    asset_id: str,
    *,
    site: str,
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
        "purchase_date": "2026-01-15",
        "maintenance_cost_usd": maintenance_cost_usd,
        "reimage_cost_usd": reimage_cost_usd,
        "replacement_cost_usd": replacement_cost_usd,
    }


def make_ticket(
    ticket_id: str,
    asset_id: str,
    opened: pd.Timestamp,
    *,
    hours: float,
    category: str = "Hardware",
) -> dict[str, object]:
    return {
        "ticket_id": ticket_id,
        "asset_id": asset_id,
        "category": category,
        "open_date": opened,
        "close_date": opened + pd.Timedelta(hours=hours),
        "resolution_hours": hours,
    }


def controlled_frames(
    reference_date: date = REFERENCE_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    observation_start = pd.Timestamp(reference_date) - pd.Timedelta(days=90)
    assets = pd.DataFrame(
        [
            make_asset("AST-A", site="Sede Norte"),
            make_asset("AST-B", site="Sede Sur"),
            make_asset(
                "AST-BAD",
                site="Sede Oeste",
                maintenance_cost_usd=300,
                reimage_cost_usd=200,
                replacement_cost_usd=400,
            ),
        ],
        columns=ASSETS_COLUMNS,
    )
    tickets = pd.DataFrame(
        [
            make_ticket(
                "TCK-A1",
                "AST-A",
                observation_start + pd.Timedelta(days=1),
                hours=1.0,
            ),
            make_ticket(
                "TCK-A2",
                "AST-A",
                observation_start + pd.Timedelta(days=10),
                hours=2.0,
            ),
            make_ticket(
                "TCK-B1",
                "AST-B",
                observation_start + pd.Timedelta(days=20),
                hours=1.0,
                category="Network",
            ),
            make_ticket(
                "TCK-ORPHAN",
                "AST-BAD",
                observation_start + pd.Timedelta(days=30),
                hours=1.0,
            ),
        ],
        columns=TICKETS_COLUMNS,
    )
    return assets, tickets


def write_controlled_csvs(
    directory: Path,
    reference_date: date = REFERENCE_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assets, tickets = controlled_frames(reference_date)
    assets.to_csv(directory / "assets.csv", index=False)
    tickets.to_csv(directory / "tickets.csv", index=False)
    return assets, tickets


def make_validation_report(dataset_name: str) -> ValidationReport:
    return ValidationReport(
        dataset_name=dataset_name,
        total_rows=0,
        valid_rows=0,
        discarded_rows=0,
        errors_by_category={},
        discard_reasons=[],
    )


def make_analysis(
    reference_date: date | pd.Timestamp = REFERENCE_DATE,
) -> PipelineResult:
    return PipelineResult(
        assets=pd.DataFrame(columns=ASSETS_COLUMNS),
        tickets=pd.DataFrame(columns=TICKETS_COLUMNS),
        ifo_df=pd.DataFrame(),
        global_kpis={},
        asset_validation=make_validation_report("assets.csv"),
        ticket_validation=make_validation_report("tickets.csv"),
        reference_date=reference_date,
    )


def make_option_group(hours: float = 2.0) -> list[InterventionOption]:
    return [
        InterventionOption("AST-SIM", "MAINTENANCE", 100, hours),
        InterventionOption("AST-SIM", "REIMAGE", 200, hours + 3.0),
        InterventionOption("AST-SIM", "REPLACE", 300, hours + 6.0),
    ]


def assert_empty_simulation(
    execution: SimulationExecution,
    budget_usd: int,
) -> None:
    simulation = execution.simulation
    assert simulation.selected == []
    assert simulation.total_cost_usd == 0
    assert simulation.total_hours_recovered == 0.0
    assert simulation.budget_used_usd == 0
    assert simulation.budget_remaining_usd == budget_usd
    assert simulation.roi_per_item == []
    assert simulation.assumptions


def test_run_analysis_loads_validates_and_computes_from_local_csvs(
    tmp_path: Path,
) -> None:
    write_controlled_csvs(tmp_path)
    settings = make_settings(tmp_path, min_sample_tickets=1)
    captured_reports: dict[str, ValidationReport] = {}

    def assets_validator_spy(
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, ValidationReport]:
        validated, report = validate_assets(dataframe)
        captured_reports["assets"] = report
        return validated, report

    def tickets_validator_spy(
        dataframe: pd.DataFrame,
        valid_asset_ids: set[str],
    ) -> tuple[pd.DataFrame, ValidationReport]:
        assert valid_asset_ids == {"AST-A", "AST-B"}
        validated, report = validate_tickets(dataframe, valid_asset_ids)
        captured_reports["tickets"] = report
        return validated, report

    with (
        patch.object(
            pipeline_module, "load_assets", wraps=load_assets
        ) as assets_loader,
        patch.object(
            pipeline_module, "load_tickets", wraps=load_tickets
        ) as tickets_loader,
        patch.object(
            pipeline_module, "validate_assets", side_effect=assets_validator_spy
        ) as assets_validator,
        patch.object(
            pipeline_module, "validate_tickets", side_effect=tickets_validator_spy
        ) as tickets_validator,
        patch.object(
            pipeline_module,
            "compute_ifo",
            wraps=pipeline_module.compute_ifo,
        ) as ifo_calculator,
    ):
        analysis = run_analysis(settings, REFERENCE_DATE)

    assets_loader.assert_called_once_with(settings)
    tickets_loader.assert_called_once_with(settings)
    assets_validator.assert_called_once()
    tickets_validator.assert_called_once()
    assert ifo_calculator.call_count == 1
    assert ifo_calculator.call_args.args[3] == REFERENCE_DATE
    assert analysis.reference_date == REFERENCE_DATE
    assert analysis.asset_validation is captured_reports["assets"]
    assert analysis.ticket_validation is captured_reports["tickets"]

    assert analysis.asset_validation.total_rows == 3
    assert analysis.asset_validation.valid_rows == 2
    assert analysis.asset_validation.discarded_rows == 1
    assert analysis.ticket_validation.total_rows == 4
    assert analysis.ticket_validation.valid_rows == 3
    assert analysis.ticket_validation.discarded_rows == 1
    assert analysis.ticket_validation.errors_by_category == {"orphan_asset_id": 1}
    assert set(analysis.assets["asset_id"]) == {"AST-A", "AST-B"}
    assert set(analysis.ifo_df["site"]) == {"Sede Norte", "Sede Sur"}
    assert int(analysis.ifo_df["asset_count"].sum()) == 2
    assert analysis.ifo_df.loc[
        analysis.ifo_df["site"] == "Sede Norte", "is_critical"
    ].item()
    assert analysis.global_kpis == compute_global_kpis(analysis.ifo_df)


def test_run_analysis_does_not_mutate_loader_data() -> None:
    raw_assets, raw_tickets = controlled_frames()
    assets_before = raw_assets.copy(deep=True)
    tickets_before = raw_tickets.copy(deep=True)
    settings = make_settings(Path("unused"), min_sample_tickets=1)

    with (
        patch.object(pipeline_module, "load_assets", return_value=raw_assets),
        patch.object(pipeline_module, "load_tickets", return_value=raw_tickets),
    ):
        run_analysis(settings, REFERENCE_DATE)

    pdt.assert_frame_equal(raw_assets, assets_before)
    pdt.assert_frame_equal(raw_tickets, tickets_before)


def test_run_analysis_uses_one_default_date_for_analysis_and_result(
    tmp_path: Path,
) -> None:
    write_controlled_csvs(tmp_path)
    settings = make_settings(tmp_path, min_sample_tickets=1)

    with (
        patch("src.pipeline.date") as date_type,
        patch.object(
            pipeline_module,
            "compute_ifo",
            wraps=pipeline_module.compute_ifo,
        ) as ifo_calculator,
    ):
        date_type.today.return_value = REFERENCE_DATE
        analysis = run_analysis(settings)

    date_type.today.assert_called_once_with()
    assert analysis.reference_date == REFERENCE_DATE
    assert ifo_calculator.call_args.args[3] == REFERENCE_DATE


def test_run_analysis_propagates_fatal_schema_errors(tmp_path: Path) -> None:
    assets, tickets = controlled_frames()
    assets.drop(columns=["site"]).to_csv(tmp_path / "assets.csv", index=False)
    tickets.to_csv(tmp_path / "tickets.csv", index=False)

    with pytest.raises(SchemaValidationError, match="missing columns"):
        run_analysis(make_settings(tmp_path), REFERENCE_DATE)


def test_run_simulation_success_populates_roi_and_assumptions() -> None:
    analysis = make_analysis()
    settings = make_settings(
        Path("unused"),
        support_hourly_cost_usd=50.0,
        optimizer_max_budget_usd=500,
    )
    groups = [make_option_group()]

    with patch.object(
        pipeline_module, "build_options", return_value=(groups, 100)
    ) as options_builder:
        execution = run_simulation(analysis, settings, 250)

    options_builder.assert_called_once_with(
        analysis.assets,
        analysis.tickets,
        analysis.ifo_df,
        settings,
        analysis.reference_date,
    )
    assert execution.status == "success"
    assert execution.min_cost_usd == 100
    assert execution.budget_requested_usd == 250
    assert len(execution.simulation.selected) == 1
    selected = execution.simulation.selected[0]
    assert selected.intervention == "REIMAGE"
    assert execution.simulation.total_cost_usd == 200
    assert execution.simulation.budget_used_usd == 200
    assert execution.simulation.budget_remaining_usd == 50
    assert execution.simulation.total_hours_recovered == 5.0
    assert execution.simulation.roi_per_item == [
        compute_roi(selected, settings.support_hourly_cost_usd)
    ]
    assert execution.simulation.roi_per_item == pytest.approx([0.25])
    assert execution.simulation.assumptions == {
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
        "budget_requested_usd": 250,
        "objective": "maximizar horas de soporte recuperadas",
        "roi_is_objective": False,
    }


@pytest.mark.parametrize(
    "override",
    [
        pd.Timestamp(REFERENCE_DATE) + pd.Timedelta(hours=12),
        pd.Timestamp(REFERENCE_DATE, tz="Europe/Paris"),
    ],
    ids=["different-naive-instant", "different-zoned-instant"],
)
def test_run_simulation_rejects_different_reference_date_before_building_options(
    override: pd.Timestamp,
) -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))
    original_reference_date = analysis.reference_date

    with (
        patch.object(pipeline_module, "build_options") as options_builder,
        pytest.raises(ValueError, match=r"run run_analysis\(\) again"),
    ):
        run_simulation(analysis, settings, 250, reference_date=override)

    options_builder.assert_not_called()
    assert analysis.reference_date == original_reference_date


@pytest.mark.parametrize(
    "explicit_date",
    [
        pd.Timestamp(REFERENCE_DATE),
        pd.Timestamp(REFERENCE_DATE, tz="UTC"),
    ],
    ids=["naive-timestamp", "utc-aware-timestamp"],
)
def test_run_simulation_accepts_explicit_equivalent_reference_date(
    explicit_date: pd.Timestamp,
) -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))

    with patch.object(
        pipeline_module,
        "build_options",
        return_value=([make_option_group()], 100),
    ) as options_builder:
        run_simulation(analysis, settings, 250, reference_date=explicit_date)

    assert options_builder.call_args.args[4] is explicit_date
    assert analysis.reference_date == REFERENCE_DATE


def test_run_simulation_defaults_to_analysis_reference_date() -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))

    with patch.object(
        pipeline_module,
        "build_options",
        return_value=([make_option_group()], 100),
    ) as options_builder:
        run_simulation(analysis, settings, 250)

    assert options_builder.call_args.args[4] is analysis.reference_date


def test_run_simulation_no_candidates_skips_solver() -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))
    budget = 700

    with (
        patch.object(pipeline_module, "build_options", return_value=([], 0)),
        patch.object(pipeline_module, "solve_mckp") as solver,
    ):
        execution = run_simulation(analysis, settings, budget)

    solver.assert_not_called()
    assert execution.status == "no_candidates"
    assert execution.min_cost_usd == 0
    assert execution.budget_requested_usd == budget
    assert "candidatos" in execution.message
    assert_empty_simulation(execution, budget)


def test_run_simulation_insufficient_budget_skips_solver() -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))
    budget = 50

    with (
        patch.object(
            pipeline_module,
            "build_options",
            return_value=([make_option_group()], 100),
        ),
        patch.object(pipeline_module, "solve_mckp") as solver,
    ):
        execution = run_simulation(analysis, settings, budget)

    solver.assert_not_called()
    assert execution.status == "insufficient_budget"
    assert execution.min_cost_usd == 100
    assert execution.budget_requested_usd == budget
    assert "50" in execution.message
    assert "100" in execution.message
    assert_empty_simulation(execution, budget)


def test_run_simulation_budget_equal_to_minimum_calls_solver_and_can_select_none() -> (
    None
):
    analysis = make_analysis()
    settings = make_settings(Path("unused"))
    groups = [[InterventionOption("AST-ZERO", "MAINTENANCE", 100, 0.0)]]

    with (
        patch.object(pipeline_module, "build_options", return_value=(groups, 100)),
        patch.object(
            pipeline_module, "solve_mckp", wraps=pipeline_module.solve_mckp
        ) as solver,
    ):
        execution = run_simulation(analysis, settings, 100)

    solver.assert_called_once_with(groups, 100)
    assert execution.status == "no_interventions_selected"
    assert execution.min_cost_usd == 100
    assert execution.simulation.selected == []
    assert execution.simulation.roi_per_item == []
    assert execution.simulation.budget_remaining_usd == 100
    assert "no seleccionó" in execution.message


@pytest.mark.parametrize("budget", [-1, 10_001, True, False, 1.5, "100"])
def test_run_simulation_rejects_invalid_budget_before_building_options(
    budget: object,
) -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))

    with (
        patch.object(pipeline_module, "build_options") as options_builder,
        pytest.raises(ValueError, match="budget_usd"),
    ):
        run_simulation(analysis, settings, budget)  # type: ignore[arg-type]

    options_builder.assert_not_called()


@pytest.mark.parametrize(
    "failure_stage", ["build_options", "solve_mckp", "compute_roi"]
)
def test_run_simulation_propagates_module_errors(failure_stage: str) -> None:
    analysis = make_analysis()
    settings = make_settings(Path("unused"))
    groups = [make_option_group()]
    error = OptimizerError(f"{failure_stage} failed")

    with (
        patch.object(
            pipeline_module,
            "build_options",
            return_value=(groups, 100),
        ) as options_builder,
        patch.object(
            pipeline_module,
            "solve_mckp",
            wraps=pipeline_module.solve_mckp,
        ) as solver,
        patch.object(
            pipeline_module,
            "compute_roi",
            wraps=pipeline_module.compute_roi,
        ) as roi_calculator,
    ):
        if failure_stage == "build_options":
            options_builder.side_effect = error
        elif failure_stage == "solve_mckp":
            solver.side_effect = error
        else:
            roi_calculator.side_effect = error

        with pytest.raises(OptimizerError, match=f"{failure_stage} failed"):
            run_simulation(analysis, settings, 250)


def test_end_to_end_pipeline_and_budget_simulation_use_synthetic_csvs() -> None:
    project_root = Path(__file__).resolve().parents[1]
    settings = make_settings(
        project_root / "data" / "raw",
        optimizer_max_budget_usd=10_000,
    )

    analysis = run_analysis(settings, REFERENCE_DATE)

    assert analysis.asset_validation.discarded_rows == 0
    assert analysis.ticket_validation.discarded_rows == 0
    assert not analysis.assets.empty
    assert not analysis.tickets.empty
    assert not analysis.ifo_df.empty
    assert analysis.ifo_df["is_critical"].any()
    assert analysis.global_kpis == compute_global_kpis(analysis.ifo_df)

    groups, minimum_cost = pipeline_module.build_options(
        analysis.assets,
        analysis.tickets,
        analysis.ifo_df,
        settings,
        analysis.reference_date,
    )
    assert groups
    assert minimum_cost > 0

    budget = settings.optimizer_max_budget_usd
    execution = run_simulation(analysis, settings, budget)
    simulation = execution.simulation

    assert execution.status == "success"
    assert simulation.total_cost_usd <= budget
    assert simulation.total_cost_usd == simulation.budget_used_usd
    assert len({option.asset_id for option in simulation.selected}) == len(
        simulation.selected
    )
    assert simulation.total_hours_recovered == pytest.approx(
        sum(option.hours_recovered for option in simulation.selected)
    )
    assert len(simulation.roi_per_item) == len(simulation.selected)
    assert simulation.roi_per_item == pytest.approx(
        [
            compute_roi(option, settings.support_hourly_cost_usd)
            for option in simulation.selected
        ]
    )
    assert simulation.budget_remaining_usd == budget - simulation.total_cost_usd
    assert execution.min_cost_usd == minimum_cost
