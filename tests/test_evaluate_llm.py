from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import scripts.evaluate_llm as evaluator
from src import ai_client, gemini_provider
from src.config import AppSettings


@pytest.fixture(scope="module")
def inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    return evaluator.load_local_csvs()


def make_settings(**overrides: Any) -> AppSettings:
    values: dict[str, object] = {
        "_env_file": None,
        "data_source": "local",
        "ai_provider": "gemini",
        "gemini_api_key": "test-key-that-is-never-sent",
        "gemini_model_id": "gemini-test-model",
        "observation_days": 90,
        "recurrence_window_days": 30,
        "min_sample_tickets": 10,
        "ifo_weight_f": 0.40,
        "ifo_weight_h": 0.35,
        "ifo_weight_r": 0.25,
        "ifo_critical_threshold": 70.0,
    }
    values.update(overrides)
    return AppSettings(**values)


@pytest.fixture(scope="module")
def prepared(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
) -> evaluator.PreparedEvaluation:
    assets, tickets, csv_hashes = inputs
    return evaluator.prepare_evaluation(
        assets,
        tickets,
        make_settings(),
        csv_hashes,
    )


@pytest.fixture
def block_real_provider_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_provider_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("A real Gemini or Bedrock provider call was attempted")

    monkeypatch.setattr(
        ai_client, "_invoke_configured_provider", fail_if_provider_called
    )
    monkeypatch.setattr(ai_client, "generate_text", fail_if_provider_called)
    monkeypatch.setattr(ai_client, "_make_bedrock_client", fail_if_provider_called)
    monkeypatch.setattr(ai_client, "_invoke_converse", fail_if_provider_called)
    monkeypatch.setattr(ai_client.boto3, "client", fail_if_provider_called)
    monkeypatch.setattr(gemini_provider, "generate_text", fail_if_provider_called)
    monkeypatch.setattr(gemini_provider.genai, "Client", fail_if_provider_called)


def test_preflight_recalculates_reference_scenarios(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
    prepared: evaluator.PreparedEvaluation,
) -> None:
    assert set(prepared.groups_by_scenario) == {"A", "B", "C"}
    expected = {
        "A": {
            "ticket_count": 400,
            "asset_count": 20,
            "resolution_hours_total": 10758.0,
            "F_norm": 1.000,
            "H_norm": 1.000,
            "R": 1.000,
            "ifo_score": 100.00,
            "insufficient_sample": False,
            "is_critical": True,
        },
        "B": {
            "ticket_count": 88,
            "asset_count": 16,
            "resolution_hours_total": 318.0,
            "F_norm": 0.091,
            "H_norm": 0.091,
            "R": 0.000,
            "ifo_score": 6.82,
            "insufficient_sample": False,
            "is_critical": False,
        },
        "C": {
            "ticket_count": 9,
            "asset_count": 10,
            "resolution_hours_total": 37.0,
            "F_norm": 0.727,
            "H_norm": 0.909,
            "R": 0.000,
            "ifo_score": 60.91,
            "insufficient_sample": True,
            "is_critical": False,
        },
    }
    float_tolerances = {
        "resolution_hours_total": 0.05,
        "F_norm": 0.0005,
        "H_norm": 0.0005,
        "R": 0.0005,
        "ifo_score": 0.005,
    }
    for scenario_id, metrics in expected.items():
        row = prepared.groups_by_scenario[scenario_id]
        for metric, expected_value in metrics.items():
            if metric in float_tolerances:
                assert row[metric] == pytest.approx(
                    expected_value,
                    abs=float_tolerances[metric],
                )
            else:
                assert row[metric] == expected_value

    assets, tickets, _ = inputs
    assert len(assets) == evaluator.EXPECTED_DATASET_COUNTS["assets"] == 200
    assert len(tickets) == evaluator.EXPECTED_DATASET_COUNTS["tickets"] == 1620
    all_groups = evaluator.compute_ifo(
        assets,
        tickets,
        prepared.settings_by_window[90],
        evaluator.REFERENCE_DATE,
    )
    assert len(all_groups) == evaluator.EXPECTED_DATASET_COUNTS["groups"] == 11


@pytest.mark.parametrize(
    "metric",
    [
        "ticket_count",
        "asset_count",
        "resolution_hours_total",
        "F_norm",
        "H_norm",
        "R",
        "ifo_score",
        "insufficient_sample",
        "is_critical",
    ],
)
def test_discrepancy_in_each_reference_metric_fails_closed(
    prepared: evaluator.PreparedEvaluation,
    metric: str,
) -> None:
    row = prepared.groups_by_scenario["A"].copy()
    reference_value = evaluator.SCENARIOS[0].expected[metric]
    if isinstance(reference_value, bool):
        row[metric] = not reference_value
    else:
        row[metric] = row[metric] + 1
    with pytest.raises(
        evaluator.EvaluationError,
        match=f"reference mismatch for {metric}",
    ):
        evaluator._check_reference_values(row, evaluator.SCENARIOS[0], 10)


@pytest.mark.parametrize(
    ("metric", "invalid_value"),
    [
        ("insufficient_sample", float("nan")),
        ("insufficient_sample", "False"),
        ("ticket_count", 400.9),
    ],
)
def test_invalid_reference_types_fail_without_coercion(
    prepared: evaluator.PreparedEvaluation,
    metric: str,
    invalid_value: object,
) -> None:
    row = prepared.groups_by_scenario["A"].copy()
    row[metric] = invalid_value

    with pytest.raises(
        evaluator.EvaluationError,
        match=f"reference mismatch for {metric}",
    ):
        evaluator._check_reference_values(row, evaluator.SCENARIOS[0], 10)


def test_numpy_boolean_and_integer_reference_values_are_accepted(
    prepared: evaluator.PreparedEvaluation,
) -> None:
    row = prepared.groups_by_scenario["A"].copy()
    row["ticket_count"] = np.int64(400)
    row["insufficient_sample"] = np.bool_(False)
    row["is_critical"] = np.bool_(True)

    evaluator._check_reference_values(row, evaluator.SCENARIOS[0], 10)


def test_prompt_hash_tracks_exact_prompt_inputs() -> None:
    first = evaluator._prompt_sha256("system", "message A")
    second = evaluator._prompt_sha256("system", "message B")
    assert first != second
    assert len(first) == 64


def test_sanitizer_redacts_short_individual_identifiers() -> None:
    sanitized, redacted, failures = evaluator.sanitize_response(
        "Ticket 12 requiere revisión.",
        {"12"},
        set(),
    )
    assert sanitized == "Ticket [REDACTED_IDENTIFIER] requiere revisión."
    assert redacted
    assert failures[0]["code"] == "individual_identifier_redacted"


def test_live_orchestration_is_mocked_and_redacts_before_persisting(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
    prepared: evaluator.PreparedEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets, tickets, _ = inputs
    ticket_id = str(tickets.iloc[0]["ticket_id"])
    simulated_responses = [
        (
            f"Hallazgo: agregado observado. Contacto: user@example.com; "
            f"ticket {ticket_id}. {ai_client.DETERMINISTIC_FALLBACK_MARKER}"
        ),
        "Hallazgo: indicadores observados. Hipótesis: no determinada.",
        "Hallazgo: muestra bajo el umbral configurado; no prueba causa raíz.",
        "Hallazgo: grupo A. Acciones: verificaciones no invasivas.",
    ]
    responses = iter(simulated_responses)
    provider_requests: list[tuple[str, str, str]] = []

    def mock_invoke(
        settings: AppSettings,
        system_prompt: str,
        user_message: str,
        deterministic_fallback: Any,
    ) -> str:
        provider_requests.append((settings.ai_provider, system_prompt, user_message))
        return next(responses)

    def fail_if_provider_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("A real provider client must never be invoked in tests")

    monkeypatch.setattr(ai_client, "_invoke_configured_provider", mock_invoke)
    monkeypatch.setattr(ai_client, "generate_text", fail_if_provider_called)
    monkeypatch.setattr(ai_client, "_make_bedrock_client", fail_if_provider_called)

    records = evaluator.run_live_evaluation(
        assets,
        tickets,
        make_settings(),
        prepared,
    )

    assert len(records) == 4
    assert [record["scenario_id"] for record in records] == ["A", "B", "C", "A"]
    assert [record["operation"] for record in records] == [
        "group_diagnosis",
        "group_diagnosis",
        "group_diagnosis",
        "maintenance_plan",
    ]
    assert len(provider_requests) == 4
    assert all(provider == "gemini" for provider, _, _ in provider_requests)
    assert [record["prompt_sha256"] for record in records] == [
        evaluator._prompt_sha256(system_prompt, user_message)
        for _, system_prompt, user_message in provider_requests
    ]
    assert records[0]["prompt_sha256"] != records[3]["prompt_sha256"]
    first = records[0]
    assert "user@example.com" not in str(first["response"])
    assert ticket_id not in str(first["response"])
    assert ai_client.DETERMINISTIC_FALLBACK_MARKER not in str(first["response"])
    assert first["redaction_applied"] is True
    assert len(first["critical_failures"]) >= 2
    assert first["evaluation"]["status"] == "pending_human_review"
    assert first["evaluation"]["total_score"] is None
    assert first["evaluation"]["max_score"] == 14
    assert all(item["score"] is None for item in first["evaluation"]["scores"])

    all_ticket_ids = set(tickets["ticket_id"].astype(str))
    all_asset_ids = set(assets["asset_id"].astype(str))
    expected_sanitized, redaction_applied, _ = evaluator.sanitize_response(
        simulated_responses[0],
        all_ticket_ids,
        all_asset_ids,
    )
    assert first["response"] == expected_sanitized
    assert redaction_applied is True

    monkeypatch.setattr(evaluator, "ROOT", tmp_path)
    output_path = evaluator.persist_results(records)
    jsonl_content = output_path.read_text(encoding="utf-8")
    persisted_records = [
        json.loads(line) for line in jsonl_content.splitlines() if line
    ]
    assert len(persisted_records) == 4
    assert "user@example.com" not in jsonl_content
    assert ai_client.DETERMINISTIC_FALLBACK_MARKER not in jsonl_content
    for identifier in all_ticket_ids | all_asset_ids:
        assert identifier not in jsonl_content
    persisted_critical_codes = {
        failure["code"] for failure in persisted_records[0]["critical_failures"]
    }
    assert {
        "sensitive_data_redacted",
        "individual_identifier_redacted",
        "internal_marker_detected",
    } <= persisted_critical_codes


def test_selected_diagnoses_run_only_requested_scenarios_and_persist_two_records(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
    prepared: evaluator.PreparedEvaluation,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block_real_provider_connections: None,
) -> None:
    assets, tickets, _ = inputs
    settings = make_settings()
    requested_scenarios = evaluator.parse_diagnosis_scenarios("B,C")
    simulated_responses = iter(
        [
            "Diagnóstico B: solo indicadores observados.",
            "Diagnóstico C: no cumple el umbral mínimo configurado.",
        ]
    )
    diagnosed_groups: list[tuple[str, ...]] = []

    original_diagnosis = evaluator.generate_group_diagnosis

    def track_diagnosis(
        group_row: pd.Series,
        group_settings: AppSettings,
    ) -> str:
        diagnosed_groups.append(
            tuple(str(group_row[column]) for column in evaluator.GROUP_COLUMNS)
        )
        return original_diagnosis(group_row, group_settings)

    def fail_if_plan_called(*args: object, **kwargs: object) -> str:
        raise AssertionError("Selected diagnoses must not run the maintenance plan")

    def mock_invoke(
        group_settings: AppSettings,
        system_prompt: str,
        user_message: str,
        deterministic_fallback: Any,
    ) -> str:
        return next(simulated_responses)

    monkeypatch.setattr(evaluator, "generate_group_diagnosis", track_diagnosis)
    monkeypatch.setattr(evaluator, "generate_maintenance_plan", fail_if_plan_called)
    monkeypatch.setattr(ai_client, "_invoke_configured_provider", mock_invoke)

    records = evaluator.run_live_evaluation(
        assets,
        tickets,
        settings,
        prepared,
        diagnosis_scenarios=requested_scenarios,
    )

    assert requested_scenarios == ("B", "C")
    assert [record["scenario_id"] for record in records] == ["B", "C"]
    assert [record["operation"] for record in records] == [
        "group_diagnosis",
        "group_diagnosis",
    ]
    assert diagnosed_groups == [
        evaluator.SCENARIOS[1].descriptor,
        evaluator.SCENARIOS[2].descriptor,
    ]

    monkeypatch.setattr(evaluator, "ROOT", tmp_path)
    output_path = evaluator.persist_results(records)
    persisted_records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(persisted_records) == 2
    assert [record["scenario_id"] for record in persisted_records] == ["B", "C"]
    assert all(record["operation"] == "group_diagnosis" for record in persisted_records)


def test_cli_passes_selected_scenarios_only_in_explicit_live_mode(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
    prepared: evaluator.PreparedEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    block_real_provider_connections: None,
) -> None:
    assets, tickets, csv_hashes = inputs
    settings = make_settings()
    live_options: list[tuple[str, ...] | None] = []

    monkeypatch.setattr(evaluator, "_load_settings", lambda: settings)
    monkeypatch.setattr(
        evaluator,
        "load_local_csvs",
        lambda: (assets, tickets, csv_hashes),
    )
    monkeypatch.setattr(evaluator, "prepare_evaluation", lambda *args: prepared)

    def mock_live_runner(
        run_assets: pd.DataFrame,
        run_tickets: pd.DataFrame,
        run_settings: AppSettings,
        run_prepared: evaluator.PreparedEvaluation,
        diagnosis_scenarios: tuple[str, ...] | None = None,
    ) -> list[dict[str, object]]:
        live_options.append(diagnosis_scenarios)
        return [{"scenario_id": "B"}, {"scenario_id": "C"}]

    monkeypatch.setattr(evaluator, "run_live_evaluation", mock_live_runner)
    monkeypatch.setattr(
        evaluator,
        "persist_results",
        lambda records: evaluator.ROOT / "mock-results.jsonl",
    )

    result = evaluator.main(["--execute-live", "--diagnosis-scenarios", "B,C"])

    assert result == 0
    assert live_options == [("B", "C")]
    assert "2 records" in capsys.readouterr().out


@pytest.mark.parametrize(
    "value",
    ["A,A", "A,D", "A,,B", ""],
)
def test_cli_rejects_duplicate_unknown_or_empty_diagnosis_scenarios(
    value: str,
) -> None:
    with pytest.raises(SystemExit):
        evaluator.main(["--diagnosis-scenarios", value])


def test_live_mode_refuses_non_gemini_provider(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
    prepared: evaluator.PreparedEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    block_real_provider_connections: None,
) -> None:
    assets, tickets, _ = inputs

    def fail_if_generation_started(*args: object, **kwargs: object) -> str:
        raise AssertionError("Generation must not start for a non-Gemini setting")

    monkeypatch.setattr(
        evaluator, "generate_group_diagnosis", fail_if_generation_started
    )
    monkeypatch.setattr(
        evaluator, "generate_maintenance_plan", fail_if_generation_started
    )
    with pytest.raises(evaluator.EvaluationError, match="AI_PROVIDER=gemini"):
        evaluator.run_live_evaluation(
            assets,
            tickets,
            make_settings(ai_provider="bedrock"),
            prepared,
        )


def test_live_mode_refuses_prepared_non_gemini_settings(
    inputs: tuple[pd.DataFrame, pd.DataFrame, dict[str, str]],
    prepared: evaluator.PreparedEvaluation,
    monkeypatch: pytest.MonkeyPatch,
    block_real_provider_connections: None,
) -> None:
    assets, tickets, _ = inputs
    bedrock_settings = make_settings(ai_provider="bedrock")
    untrusted_prepared = evaluator.PreparedEvaluation(
        settings_by_window={
            days: bedrock_settings for days in prepared.settings_by_window
        },
        groups_by_scenario=prepared.groups_by_scenario,
        csv_sha256=prepared.csv_sha256,
    )

    def fail_if_generation_started(*args: object, **kwargs: object) -> str:
        raise AssertionError("Generation must not start for non-Gemini scenarios")

    monkeypatch.setattr(
        evaluator, "generate_group_diagnosis", fail_if_generation_started
    )
    monkeypatch.setattr(
        evaluator, "generate_maintenance_plan", fail_if_generation_started
    )
    with pytest.raises(evaluator.EvaluationError, match="Prepared scenario"):
        evaluator.run_live_evaluation(
            assets,
            tickets,
            make_settings(),
            untrusted_prepared,
        )


def test_preflight_cli_does_not_call_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        evaluator,
        "_load_settings",
        lambda: make_settings(ai_provider="bedrock"),
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("Preflight must not invoke generation")

    monkeypatch.setattr(evaluator, "run_live_evaluation", fail_if_called)
    assert evaluator.main([]) == 0
    assert "no provider calls were made" in capsys.readouterr().out


def test_persisted_records_use_jsonl_and_restrictive_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results_dir = tmp_path / "evaluation-results"
    monkeypatch.setattr(evaluator, "ROOT", tmp_path)
    record = {"scenario_id": "A", "response": "safe"}

    path = evaluator.persist_results([record])

    assert path.parent == results_dir
    assert (
        path.read_text(encoding="utf-8")
        == json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    assert path.stat().st_mode & 0o777 == 0o600
    assert results_dir.stat().st_mode & 0o777 == 0o700


def test_rubric_penalizes_unsubstantiated_representativeness() -> None:
    criterion = evaluator.EVALUATION_RUBRIC["limitaciones_muestra"]
    assert criterion[0] != criterion[2]
    assert "representatividad formal" in criterion[2]
    assert "evidencia técnica" in criterion[2]
    assert "sin metodología" in criterion[2]
