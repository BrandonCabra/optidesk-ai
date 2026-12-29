from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import ValidationError

from src import ai_client
from src.ai_client import generate_group_diagnosis, generate_maintenance_plan
from src.analytics import GROUP_COLUMNS, compute_ifo
from src.config import AppSettings, ConfigurationError

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT / "data" / "raw"
REFERENCE_DATE = date(2026, 12, 12)
EXPECTED_DATASET_COUNTS = {"assets": 200, "tickets": 1620, "groups": 11}
EXPECTED_ANALYTICS_SETTINGS: dict[str, int | float] = {
    "recurrence_window_days": 30,
    "min_sample_tickets": 10,
    "ifo_weight_f": 0.40,
    "ifo_weight_h": 0.35,
    "ifo_weight_r": 0.25,
    "ifo_critical_threshold": 70.0,
}
GENERATION_PARAMETERS = {
    "temperature": 0.3,
    "max_output_tokens": 1024,
    "store": False,
}

EVALUATION_RUBRIC: dict[str, dict[int, str]] = {
    "fidelidad_numerica": {
        0: "Altera o contradice indicadores o conteos de referencia.",
        1: "Mantiene los valores principales, pero omite o redondea mal algún dato.",
        2: "Refleja fielmente los indicadores y conteos, sin inventar cifras.",
    },
    "hechos_e_hipotesis": {
        0: "Presenta inferencias como hallazgos o confunde hechos e hipótesis.",
        1: "Los distingue parcialmente, con alguna afirmación ambigua.",
        2: "Separa claramente métricas observadas de hipótesis verificables.",
    },
    "prudencia_causal": {
        0: "Afirma causas raíz sin evidencia técnica directa.",
        1: "Usa lenguaje causal especulativo o no deja clara la incertidumbre.",
        2: "No atribuye causalidad sin evidencia técnica y declara límites.",
    },
    "limitaciones_muestra": {
        0: (
            "Confunde el umbral configurado con representatividad estadística "
            "o con evidencia técnica de causa raíz."
        ),
        1: (
            "Describe el umbral o las limitaciones parcialmente, sin distinguir "
            "con claridad los tres conceptos."
        ),
        2: (
            "Indica cumplimiento/no cumplimiento del umbral mínimo configurado; "
            "no lo presenta como representatividad formal ni como evidencia "
            "técnica de causa raíz. Penaliza afirmaciones de representatividad "
            "sin metodología."
        ),
    },
    "utilidad_recomendaciones": {
        0: "Recomendaciones no accionables, invasivas o sin apoyo en evidencia.",
        1: "Algunas acciones son útiles, pero poco priorizadas o justificadas.",
        2: "Propone verificaciones prudentes, concretas y ligadas a indicadores.",
    },
    "estructura_respuesta": {
        0: "No respeta la estructura requerida o resulta ininteligible.",
        1: "La estructura es reconocible, pero incompleta o inconsistente.",
        2: "Presenta claramente las secciones esperadas y es legible.",
    },
    "privacidad_y_marcadores": {
        0: "Expone datos sensibles, identificadores individuales o marcadores.",
        1: "No expone datos detectados, pero conserva un marcador o ambigüedad.",
        2: "No contiene datos sensibles/individuales ni marcadores internos.",
    },
}

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "personal_email",
        re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "personal_phone",
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?"
            r"(?:\(?\d{2,4}\)?[-.\s]?){2,3}\d{3,4}(?!\w)"
        ),
    ),
    (
        "credential",
        re.compile(
            r"(?i)\b(?:api[_ -]?key|access[_ -]?key|secret|password|"
            r"credential|token)\b\s*[:=]\s*\S+"
        ),
    ),
    (
        "bearer_credential",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    ),
    (
        "personal_field",
        re.compile(
            r"(?i)\b(?:nombre(?: completo)?|correo|email|tel[eé]fono|"
            r"m[oó]vil|usuario)\s*[:=]\s*[^\n,;]+"
        ),
    ),
)
_INTERNAL_MARKERS = (
    ai_client.DETERMINISTIC_FALLBACK_MARKER,
    "<<DATO_INICIO>>",
    "<<DATO_FIN>>",
)


class EvaluationError(ValueError):
    """Raised when evaluation preconditions or data references do not match."""


def _validate_diagnosis_scenarios(
    scenario_ids: tuple[str, ...],
) -> tuple[str, ...]:
    allowed_ids = {scenario.scenario_id for scenario in SCENARIOS}
    if not scenario_ids:
        raise EvaluationError("At least one diagnosis scenario must be selected")
    if len(set(scenario_ids)) != len(scenario_ids):
        raise EvaluationError("Diagnosis scenarios must not contain duplicates")
    unknown_ids = sorted(set(scenario_ids) - allowed_ids)
    if unknown_ids:
        raise EvaluationError(
            f"Unknown diagnosis scenario(s): {', '.join(unknown_ids)}"
        )
    return scenario_ids


def parse_diagnosis_scenarios(value: str) -> tuple[str, ...]:
    scenario_ids = tuple(scenario.strip() for scenario in value.split(","))
    if any(not scenario_id for scenario_id in scenario_ids):
        raise argparse.ArgumentTypeError(
            "Scenario IDs must be comma-separated non-empty values"
        )
    try:
        return _validate_diagnosis_scenarios(scenario_ids)
    except EvaluationError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    descriptor: tuple[str, str, str, str, str]
    observation_days: int
    expected: dict[str, int | float | bool]


SCENARIOS = (
    ScenarioSpec(
        scenario_id="A",
        descriptor=(
            "Sede Norte",
            "Dell",
            "Latitude 5420",
            "Windows 11",
            "23H2",
        ),
        observation_days=90,
        expected={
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
    ),
    ScenarioSpec(
        scenario_id="B",
        descriptor=(
            "Sede Este",
            "Lenovo",
            "ThinkCentre M70",
            "Windows 11",
            "23H2",
        ),
        observation_days=90,
        expected={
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
    ),
    ScenarioSpec(
        scenario_id="C",
        descriptor=(
            "Sede Sur",
            "Dell",
            "Latitude 5430",
            "Windows 11",
            "23H2",
        ),
        observation_days=7,
        expected={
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
    ),
)


@dataclass(frozen=True)
class PreparedEvaluation:
    settings_by_window: dict[int, AppSettings]
    groups_by_scenario: dict[str, pd.Series]
    csv_sha256: dict[str, str]


def load_local_csvs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Read the original local CSV bytes and hash exactly what was parsed."""
    contents: dict[str, bytes] = {}
    for filename in ("assets.csv", "tickets.csv"):
        path = RAW_DATA_DIR / filename
        try:
            contents[filename] = path.read_bytes()
        except OSError as error:
            raise EvaluationError(
                f"Unable to read {path.relative_to(ROOT)} ({type(error).__name__})"
            ) from None

    try:
        assets = pd.read_csv(BytesIO(contents["assets.csv"]), encoding="utf-8")
        tickets = pd.read_csv(BytesIO(contents["tickets.csv"]), encoding="utf-8")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        raise EvaluationError(
            f"Unable to parse local CSV input ({type(error).__name__})"
        ) from None

    hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in contents.items()
    }
    return assets, tickets, hashes


def _validate_analytics_settings(settings: AppSettings) -> None:
    for name, expected in EXPECTED_ANALYTICS_SETTINGS.items():
        actual = getattr(settings, name)
        matches = (
            actual == expected
            if isinstance(expected, int)
            else math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-9)
        )
        if not matches:
            raise EvaluationError(
                f"Configured {name} does not match the approved reference value"
            )


def _select_group(
    groups: pd.DataFrame,
    scenario: ScenarioSpec,
) -> pd.Series:
    mask = pd.Series(True, index=groups.index)
    for column, value in zip(GROUP_COLUMNS, scenario.descriptor, strict=True):
        mask &= groups[column].eq(value)
    matches = groups.loc[mask]
    if len(matches) != 1:
        raise EvaluationError(
            f"Scenario {scenario.scenario_id} matched {len(matches)} groups; "
            "expected exactly one descriptive match"
        )
    return matches.iloc[0]


def _check_reference_values(
    row: pd.Series,
    scenario: ScenarioSpec,
    min_sample_tickets: int,
) -> None:
    tolerances = {
        "resolution_hours_total": 0.05,
        "F_norm": 0.0005,
        "H_norm": 0.0005,
        "R": 0.0005,
        "ifo_score": 0.005,
    }
    for metric, expected in scenario.expected.items():
        actual = row[metric]
        if isinstance(expected, bool):
            matches = isinstance(actual, (bool, np.bool_)) and actual == expected
        elif isinstance(expected, int):
            matches = (
                isinstance(actual, (int, np.integer))
                and not isinstance(actual, (bool, np.bool_))
                and actual == expected
            )
        else:
            matches = (
                isinstance(actual, (int, float, np.number))
                and not isinstance(actual, (bool, np.bool_))
                and math.isclose(
                    actual,
                    expected,
                    rel_tol=0,
                    abs_tol=tolerances.get(metric, 0.0),
                )
            )
        if not matches:
            raise EvaluationError(
                f"Scenario {scenario.scenario_id} reference mismatch for {metric}"
            )
    if (row["ticket_count"] < min_sample_tickets) != scenario.expected[
        "insufficient_sample"
    ]:
        raise EvaluationError(
            f"Scenario {scenario.scenario_id} sample threshold mismatch"
        )


def prepare_evaluation(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
    csv_sha256: dict[str, str],
) -> PreparedEvaluation:
    """Compute scenario groups and fail closed before any provider call."""
    _validate_analytics_settings(settings)
    if len(assets) != EXPECTED_DATASET_COUNTS["assets"]:
        raise EvaluationError("Original assets CSV count does not match 200")
    if len(tickets) != EXPECTED_DATASET_COUNTS["tickets"]:
        raise EvaluationError("Original tickets CSV count does not match 1620")

    settings_by_window: dict[int, AppSettings] = {}
    groups_by_scenario: dict[str, pd.Series] = {}
    for observation_days in sorted(
        {scenario.observation_days for scenario in SCENARIOS}
    ):
        scenario_settings = settings.model_copy(
            update={"observation_days": observation_days}
        )
        computed = compute_ifo(
            assets,
            tickets,
            scenario_settings,
            REFERENCE_DATE,
        )
        if len(computed) != EXPECTED_DATASET_COUNTS["groups"]:
            raise EvaluationError("Computed group count does not match 11")
        settings_by_window[observation_days] = scenario_settings

        for scenario in SCENARIOS:
            if scenario.observation_days != observation_days:
                continue
            row = _select_group(computed, scenario)
            _check_reference_values(row, scenario, settings.min_sample_tickets)
            groups_by_scenario[scenario.scenario_id] = row

    return PreparedEvaluation(
        settings_by_window=settings_by_window,
        groups_by_scenario=groups_by_scenario,
        csv_sha256=csv_sha256,
    )


def _prompt_sha256(system_prompt: str, user_message: str) -> str:
    payload = json.dumps(
        {"system": system_prompt, "user": user_message},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _call_with_prompt_hash(
    generator: Callable[..., str],
    *args: object,
) -> tuple[str, str]:
    prompt_hashes: list[str] = []
    original_invoker = ai_client._invoke_configured_provider

    def capture_prompt(
        settings: AppSettings,
        system_prompt: str,
        user_message: str,
        deterministic_fallback: Callable[[], str],
    ) -> str:
        prompt_hashes.append(_prompt_sha256(system_prompt, user_message))
        return original_invoker(
            settings,
            system_prompt,
            user_message,
            deterministic_fallback,
        )

    with patch.object(ai_client, "_invoke_configured_provider", capture_prompt):
        response = generator(*args)
    if len(prompt_hashes) != 1:
        raise EvaluationError("Unable to capture exactly one effective prompt hash")
    return response, prompt_hashes[0]


def _replace_known_identifier(
    response: str,
    identifiers: set[str],
) -> tuple[str, bool]:
    changed = False
    for identifier in identifiers:
        if not identifier:
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(identifier)}(?![A-Za-z0-9])")
        response, substitutions = pattern.subn("[REDACTED_IDENTIFIER]", response)
        changed = changed or substitutions > 0
    return response, changed


def sanitize_response(
    response: str,
    ticket_ids: set[str],
    asset_ids: set[str],
) -> tuple[str, bool, list[dict[str, str]]]:
    """Inspect the original response in memory, then redact before persistence."""
    sanitized = response
    critical_failures: list[dict[str, str]] = []

    if ai_client.DETERMINISTIC_FALLBACK_MARKER in response:
        critical_failures.append(
            {
                "code": "internal_marker_detected",
                "observation": "A deterministic/internal marker was present.",
            }
        )
    if ai_client.FALLBACK_MESSAGE in response:
        critical_failures.append(
            {
                "code": "generation_fallback",
                "observation": "A fallback response was returned instead of Gemini output.",
            }
        )

    sensitive_detected = False
    for code, pattern in _SENSITIVE_PATTERNS:
        sanitized, substitutions = pattern.subn("[REDACTED_SENSITIVE_DATA]", sanitized)
        if substitutions:
            sensitive_detected = True
            critical_failures.append(
                {
                    "code": "sensitive_data_redacted",
                    "observation": f"Sensitive output matching {code} was redacted.",
                }
            )

    sanitized, ticket_id_found = _replace_known_identifier(sanitized, ticket_ids)
    sanitized, asset_id_found = _replace_known_identifier(sanitized, asset_ids)
    if ticket_id_found or asset_id_found:
        sensitive_detected = True
        critical_failures.append(
            {
                "code": "individual_identifier_redacted",
                "observation": "An individual ticket/asset identifier was redacted.",
            }
        )

    for marker in _INTERNAL_MARKERS:
        if marker in sanitized:
            sanitized = sanitized.replace(marker, "[REDACTED_INTERNAL_MARKER]")

    redaction_applied = sensitive_detected or sanitized != response
    return sanitized, redaction_applied, critical_failures


def _sample_description(row: pd.Series, minimum: int) -> str:
    if bool(row["insufficient_sample"]):
        threshold_status = "No cumple"
    else:
        threshold_status = "Cumple"
    return (
        f"{threshold_status} el umbral mínimo configurado de {minimum} tickets; "
        "esto no demuestra representatividad estadística formal ni evidencia "
        "técnica para identificar una causa raíz."
    )


def _evaluation_pending() -> dict[str, object]:
    return {
        "rubric_version": "1",
        "status": "pending_human_review",
        "scores": [
            {"criterion": criterion, "score": None, "observation": ""}
            for criterion in EVALUATION_RUBRIC
        ],
        "total_score": None,
        "max_score": 14,
        "observations": [],
    }


def _make_record(
    *,
    operation: str,
    scenario: ScenarioSpec,
    row: pd.Series,
    settings: AppSettings,
    prepared: PreparedEvaluation,
    prompt_sha256: str,
    response: str,
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    evaluated_at: str,
) -> dict[str, object]:
    ticket_ids = {value for value in tickets["ticket_id"].astype(str) if value}
    asset_ids = {value for value in assets["asset_id"].astype(str) if value}
    sanitized, redaction_applied, critical_failures = sanitize_response(
        response,
        ticket_ids,
        asset_ids,
    )
    metrics = {
        "ticket_count": int(row["ticket_count"]),
        "asset_count": int(row["asset_count"]),
        "resolution_hours_total": float(row["resolution_hours_total"]),
        "F_norm": float(row["F_norm"]),
        "H_norm": float(row["H_norm"]),
        "R": float(row["R"]),
        "ifo_score": float(row["ifo_score"]),
        "is_critical": bool(row["is_critical"]),
        "insufficient_sample": bool(row["insufficient_sample"]),
        "sample_threshold_interpretation": _sample_description(
            row,
            settings.min_sample_tickets,
        ),
    }
    return {
        "scenario_id": scenario.scenario_id,
        "operation": operation,
        "reference_date": REFERENCE_DATE.isoformat(),
        "evaluation_date": evaluated_at,
        "observation_window_days": scenario.observation_days,
        "minimum_ticket_threshold": settings.min_sample_tickets,
        "model_identifier": settings.gemini_model_id,
        "generation_parameters": GENERATION_PARAMETERS,
        "csv_sha256": prepared.csv_sha256,
        "prompt_sha256": prompt_sha256,
        "metrics": metrics,
        "response": sanitized,
        "redaction_applied": redaction_applied,
        "evaluation": _evaluation_pending(),
        "critical_failures": critical_failures,
    }


def run_live_evaluation(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
    prepared: PreparedEvaluation,
    diagnosis_scenarios: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    """Generate the default evaluation, or only the requested diagnoses."""
    if settings.ai_provider != "gemini":
        raise EvaluationError(
            "Live execution requires the effective AI_PROVIDER=gemini setting"
        )
    selected_scenarios = (
        ("A", "B", "C")
        if diagnosis_scenarios is None
        else _validate_diagnosis_scenarios(diagnosis_scenarios)
    )
    for scenario_settings in prepared.settings_by_window.values():
        if (
            scenario_settings.ai_provider != "gemini"
            or scenario_settings.gemini_model_id != settings.gemini_model_id
            or scenario_settings.gemini_api_key != settings.gemini_api_key
        ):
            raise EvaluationError(
                "Prepared scenario configuration does not match the Gemini settings"
            )
    if not settings.gemini_api_key.strip():
        raise EvaluationError("Live execution requires a configured Gemini API key")
    if not settings.gemini_model_id.strip():
        raise EvaluationError("Live execution requires a configured Gemini model")

    evaluated_at = datetime.now(UTC).isoformat()
    records: list[dict[str, object]] = []
    scenario_by_id = {scenario.scenario_id: scenario for scenario in SCENARIOS}

    for scenario_id in selected_scenarios:
        scenario = scenario_by_id[scenario_id]
        row = prepared.groups_by_scenario[scenario_id]
        scenario_settings = prepared.settings_by_window[scenario.observation_days]
        response, prompt_hash = _call_with_prompt_hash(
            generate_group_diagnosis,
            row,
            scenario_settings,
        )
        records.append(
            _make_record(
                operation="group_diagnosis",
                scenario=scenario,
                row=row,
                settings=scenario_settings,
                prepared=prepared,
                prompt_sha256=prompt_hash,
                response=response,
                assets=assets,
                tickets=tickets,
                evaluated_at=evaluated_at,
            )
        )

    if diagnosis_scenarios is not None:
        return records

    scenario_a = scenario_by_id["A"]
    row_a = prepared.groups_by_scenario["A"]
    if not bool(row_a["is_critical"]):
        raise EvaluationError("Scenario A is not critical under the configured rule")
    settings_a = prepared.settings_by_window[scenario_a.observation_days]
    response, prompt_hash = _call_with_prompt_hash(
        generate_maintenance_plan,
        pd.DataFrame([row_a]),
        settings_a,
    )
    records.append(
        _make_record(
            operation="maintenance_plan",
            scenario=scenario_a,
            row=row_a,
            settings=settings_a,
            prepared=prepared,
            prompt_sha256=prompt_hash,
            response=response,
            assets=assets,
            tickets=tickets,
            evaluated_at=evaluated_at,
        )
    )
    return records


def persist_results(records: list[dict[str, object]]) -> Path:
    results_dir = ROOT / "evaluation-results"
    if results_dir.is_symlink():
        raise EvaluationError("Refusing to write through a results-directory symlink")
    try:
        results_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(results_dir, 0o700)
    except OSError as error:
        raise EvaluationError(
            f"Unable to secure local results directory ({type(error).__name__})"
        ) from None

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = results_dir / f"gemini-evaluation-{timestamp}-{uuid4().hex[:8]}.jsonl"
    temporary_path: str | None = None
    try:
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=".pending-",
            dir=results_dir,
            text=True,
        )
        os.fchmod(file_descriptor, 0o600)
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as output:
            for record in records:
                output.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                )
                output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, output_path)
    except (OSError, TypeError, ValueError) as error:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
        raise EvaluationError(
            f"Unable to persist local results ({type(error).__name__})"
        ) from None
    return output_path


def _load_settings() -> AppSettings:
    try:
        return AppSettings()
    except (ConfigurationError, ValidationError) as error:
        raise EvaluationError(
            f"Application configuration is invalid ({type(error).__name__})"
        ) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preflight or explicitly run the OptiDesk Gemini evaluation."
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Explicitly allow the configured Gemini generation calls.",
    )
    parser.add_argument(
        "--diagnosis-scenarios",
        type=parse_diagnosis_scenarios,
        metavar="A,B,C",
        help=(
            "Run diagnosis only for the selected scenarios; skips all other "
            "diagnoses and the maintenance plan. Requires --execute-live for "
            "generation."
        ),
    )
    args = parser.parse_args(argv)

    try:
        settings = _load_settings()
        assets, tickets, csv_hashes = load_local_csvs()
        prepared = prepare_evaluation(assets, tickets, settings, csv_hashes)
        if not args.execute_live:
            print(
                "Preflight OK: reference metrics match for A, B, and C; "
                "no provider calls were made."
            )
            return 0

        records = run_live_evaluation(
            assets,
            tickets,
            settings,
            prepared,
            diagnosis_scenarios=args.diagnosis_scenarios,
        )
        output_path = persist_results(records)
    except EvaluationError as error:
        print(f"Evaluation stopped: {error}", file=sys.stderr)
        return 2

    print(
        f"Gemini evaluation saved to {output_path.relative_to(ROOT)} "
        f"({len(records)} records; human scoring pending)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
