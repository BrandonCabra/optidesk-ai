from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import ValidationError

from src.ai_client import (
    DETERMINISTIC_FALLBACK_MARKER,
    FALLBACK_MESSAGE,
    generate_group_diagnosis,
    generate_maintenance_plan,
    strip_internal_data_delimiters,
)
from src.analytics import (
    GROUP_COLUMNS,
    AnalyticsError,
    compute_global_kpis,
    compute_ifo,
)
from src.config import AppSettings, ConfigurationError
from src.ingestion import (
    IngestionError,
    ValidationReport,
    load_assets,
    load_tickets,
    validate_assets,
    validate_tickets,
)
from src.pipeline import PipelineResult, SimulationExecution, run_simulation

REFERENCE_DATE = date(2026, 12, 12)
OBSERVATION_PERIODS = (30, 60, 90)
SIMULATION_CACHE_KEY = "simulation_{observation_days}_{budget_usd}"

_DIAGNOSIS_HEADING = re.compile(
    r"(?:^|[\r\n])\s*(?:#{1,3}\s*)?(?:\d+[.)]\s*)?"
    r"(?:\*\*)?(Hallazgo|Hip[oó]tesis|Acciones\s+recomendadas)(?:\*\*)?\s*:?\s*",
    re.IGNORECASE,
)


@st.cache_data(show_spinner=False)
def _load_validated_data(
    data_source: str,
    s3_bucket: str,
    s3_prefix: str,
    local_data_dir: str,
    aws_region: str,
) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport, ValidationReport]:
    """Load and validate source CSVs once per configured data source."""
    settings = AppSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        data_source=data_source,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
        local_data_dir=Path(local_data_dir),
        aws_region=aws_region,
    )
    raw_assets = load_assets(settings)
    assets, asset_report = validate_assets(raw_assets)
    raw_tickets = load_tickets(settings)
    tickets, ticket_report = validate_tickets(raw_tickets, set(assets["asset_id"]))
    return assets, tickets, asset_report, ticket_report


@st.cache_data(show_spinner=False)
def _compute_period_metrics(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    observation_days: int,
    settings_values: dict[str, Any],
    reference_date: date,
) -> tuple[pd.DataFrame, dict[str, int | float | str]]:
    """Cache IFO results by period while ranking all groups before UI filters."""
    period_settings = {
        **settings_values,
        "observation_days": observation_days,
    }
    settings = AppSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        **period_settings,
    )
    ifo_df = compute_ifo(assets, tickets, settings, reference_date)
    return ifo_df, compute_global_kpis(ifo_df)


def _render_kpis(kpis: dict[str, int | float | str]) -> None:
    columns = st.columns(4)
    columns[0].metric("Tickets en el período", f"{kpis['total_tickets']:,}")
    columns[1].metric(
        "Horas de soporte",
        f"{kpis['total_support_hours']:,.1f}",
    )
    average_ifo = kpis["ifo_average"]
    if average_ifo == "Sin datos":
        ifo_display = "Sin datos"
    else:
        ifo_display = f"{average_ifo:.1f}"
    columns[2].metric("IFO promedio global", ifo_display)
    columns[3].metric("Grupos críticos activos", f"{kpis['critical_groups']:,}")


def _render_data_quality(
    asset_report: ValidationReport,
    ticket_report: ValidationReport,
) -> None:
    with st.expander("Validación de datos"):
        st.caption(
            "Estos conteos corresponden a los archivos de origen completos; "
            "no representan el período de observación."
        )
        reports = (
            ("Validación de activos", asset_report),
            ("Validación de tickets", ticket_report),
        )
        for section_title, report in reports:
            st.subheader(section_title)
            columns = st.columns(3)
            columns[0].metric(
                "Registros totales del archivo de origen",
                f"{report.total_rows:,}",
            )
            columns[1].metric("Registros válidos", f"{report.valid_rows:,}")
            columns[2].metric("Registros descartados", f"{report.discarded_rows:,}")

            has_issues = bool(
                report.discarded_rows
                or report.errors_by_category
                or report.discard_reasons
            )
            if not has_issues:
                st.success(
                    f"{report.dataset_name}: validación satisfactoria; "
                    "no hay errores ni registros descartados."
                )
                continue

            st.warning(
                f"{report.dataset_name}: la validación detectó errores "
                "o registros descartados."
            )
            if report.errors_by_category:
                st.markdown("**Errores por categoría**")
                for category, count in report.errors_by_category.items():
                    st.write(f"- {category}: {count}")
            if report.discard_reasons:
                st.markdown("**Detalle de registros descartados**")
                st.write(report.discard_reasons)


def _display_groups(ifo_df: pd.DataFrame) -> pd.DataFrame:
    display = ifo_df.loc[
        :,
        [
            *GROUP_COLUMNS,
            "ticket_count",
            "resolution_hours_total",
            "ifo_score",
            "is_critical",
            "insufficient_sample",
        ],
    ].copy()
    display["is_critical"] = display["is_critical"].map(
        {True: "🔴 Crítico", False: "⚪ Normal"}
    )
    display["insufficient_sample"] = display["insufficient_sample"].map(
        {
            True: "No cumple el umbral mínimo configurado",
            False: "Cumple el umbral mínimo configurado",
        }
    )
    return display.rename(
        columns={
            "site": "Sede",
            "manufacturer": "Fabricante",
            "model": "Modelo",
            "os_name": "Sistema operativo",
            "os_version": "Versión SO",
            "ticket_count": "Frecuencia de incidentes",
            "resolution_hours_total": "Horas de soporte",
            "ifo_score": "IFO score",
            "is_critical": "Indicador crítico",
            "insufficient_sample": "Muestra",
        }
    )


def _render_ai_sections(response: str) -> None:
    response = strip_internal_data_delimiters(response)

    if response == FALLBACK_MESSAGE:
        st.warning(response)
        return

    if DETERMINISTIC_FALLBACK_MARKER in response:
        st.caption(
            "Análisis generado mediante reglas deterministas de OptiDesk AI. "
            "No se utilizó IA generativa."
        )
        response = response.replace(DETERMINISTIC_FALLBACK_MARKER, "", 1).strip()

    headings = list(_DIAGNOSIS_HEADING.finditer(response))
    if not headings:
        st.info(
            "La respuesta no contiene secciones Hallazgo / Hipótesis / "
            "Acciones recomendadas."
        )
        st.markdown(response)
        return

    for index, heading in enumerate(headings):
        end = (
            headings[index + 1].start() if index + 1 < len(headings) else len(response)
        )
        section_text = response[heading.end() : end].strip()
        section_name = heading.group(1).lower()
        if section_name.startswith("hallazgo"):
            st.info("Hallazgo")
        elif section_name.startswith("hip"):
            st.warning("Hipótesis")
        else:
            st.subheader("Acciones recomendadas")
        if section_text:
            st.markdown(section_text)


def _render_group_detail(
    group: pd.Series,
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
) -> None:
    st.subheader("Detalle histórico del grupo")
    group_mask = pd.Series(True, index=assets.index)
    for column in GROUP_COLUMNS:
        group_mask &= assets[column].eq(group[column])
    group_assets = assets.loc[group_mask]
    asset_ids = set(group_assets["asset_id"])
    history = tickets.loc[
        tickets["asset_id"].isin(asset_ids)
        & (tickets["open_date"] < pd.Timestamp(REFERENCE_DATE))
    ].sort_values(["open_date", "ticket_id"], ascending=[False, True])

    if history.empty:
        st.info("No hay incidentes históricos registrados para este grupo.")
    else:
        st.dataframe(
            history.loc[
                :,
                [
                    "ticket_id",
                    "asset_id",
                    "category",
                    "open_date",
                    "close_date",
                    "resolution_hours",
                ],
            ],
            hide_index=True,
            width="stretch",
        )

    diagnosis_key = f"diagnosis_{settings.observation_days}_{group['group_key']}"
    diagnosis_exists = diagnosis_key in st.session_state
    if st.button(
        "Generar diagnóstico IA",
        key=f"generate_diagnosis_{settings.observation_days}_{group['group_key']}",
        disabled=diagnosis_exists,
    ):
        st.session_state[diagnosis_key] = generate_group_diagnosis(group, settings)

    if diagnosis_key in st.session_state:
        _render_ai_sections(st.session_state[diagnosis_key])


def _render_executive_dashboard(
    ifo_df: pd.DataFrame,
    global_kpis: dict[str, int | float | str],
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
    asset_report: ValidationReport,
    ticket_report: ValidationReport,
) -> None:
    _render_kpis(global_kpis)
    _render_data_quality(asset_report, ticket_report)
    st.caption(
        "Los KPI y percentiles se calculan sobre todos los grupos. "
        "El filtro de sede limita la tabla y los gráficos."
    )

    site_options = sorted(ifo_df["site"].dropna().unique().tolist())
    selected_sites = st.sidebar.multiselect(
        "Sede",
        options=site_options,
        default=site_options,
    )
    visible_groups = ifo_df.loc[ifo_df["site"].isin(selected_sites)].copy()

    if ifo_df.empty:
        st.info("No hay grupos para el período de observación seleccionado.")
    elif visible_groups.empty:
        st.info("No hay grupos que coincidan con el filtro de sede.")
    else:
        st.subheader("Grupos tecnológicos")
        display = _display_groups(visible_groups)
        site_token = ",".join(sorted(selected_sites)) or "none"
        selection = st.dataframe(
            display,
            key=f"group_table_{settings.observation_days}_{site_token}",
            on_select="rerun",
            selection_mode="single-row",
            hide_index=True,
            width="stretch",
            column_config={
                "Frecuencia de incidentes": st.column_config.NumberColumn(format="%d"),
                "Horas de soporte": st.column_config.NumberColumn(format="%.1f"),
                "IFO score": st.column_config.NumberColumn(format="%.1f"),
            },
        )

        selected_rows = selection.selection.rows
        if selected_rows:
            selected_group = visible_groups.iloc[selected_rows[0]]
            _render_group_detail(selected_group, assets, tickets, settings)
        else:
            st.caption("Selecciona una fila para consultar su historial.")

    chart_columns = st.columns(2)
    if visible_groups.empty or not visible_groups["ticket_count"].gt(0).any():
        chart_columns[0].info("No hay tickets para graficar por sede.")
    else:
        tickets_by_site = (
            visible_groups.groupby("site", as_index=False)[["ticket_count"]]
            .sum()
            .sort_values(by="ticket_count", ascending=False)
        )
        figure = px.bar(
            tickets_by_site,
            x="site",
            y="ticket_count",
            labels={"site": "Sede", "ticket_count": "Tickets"},
            title="Distribución de tickets por sede",
            template="plotly_white",
        )
        chart_columns[0].plotly_chart(figure, width="stretch")

    hours_by_model = (
        visible_groups.groupby(["manufacturer", "model"], as_index=False)[
            ["resolution_hours_total"]
        ]
        .sum()
        .sort_values(by="resolution_hours_total", ascending=False)
    )
    hours_by_model = hours_by_model.loc[
        hours_by_model["resolution_hours_total"] > 0
    ].copy()
    if hours_by_model.empty:
        chart_columns[1].info("No hay horas de soporte para graficar.")
    else:
        hours_by_model["manufacturer_model"] = (
            hours_by_model["manufacturer"] + " / " + hours_by_model["model"]
        )
        figure = px.bar(
            hours_by_model,
            x="resolution_hours_total",
            y="manufacturer_model",
            orientation="h",
            labels={
                "manufacturer_model": "Fabricante / Modelo",
                "resolution_hours_total": "Horas de soporte",
            },
            title="Horas de soporte por fabricante y modelo",
            template="plotly_white",
        )
        chart_columns[1].plotly_chart(figure, width="stretch")


def _selected_interventions(
    execution: SimulationExecution,
    assets: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for option, roi in zip(
        execution.simulation.selected,
        execution.simulation.roi_per_item,
        strict=True,
    ):
        asset = assets.loc[assets["asset_id"] == option.asset_id].iloc[0]
        rows.append(
            {
                "Sede": asset["site"],
                "Fabricante": asset["manufacturer"],
                "Modelo": asset["model"],
                "asset_id": option.asset_id,
                "Intervención": option.intervention,
                "Costo (USD)": option.cost_usd,
                "Horas recuperadas": option.hours_recovered,
                "ROI": roi,
            }
        )
    return pd.DataFrame(rows)


def _render_simulator(
    analysis: PipelineResult,
    settings: AppSettings,
    assets: pd.DataFrame,
) -> None:
    budget = st.number_input(
        "Presupuesto disponible (USD)",
        min_value=0,
        max_value=settings.optimizer_max_budget_usd,
        value=min(5_000, settings.optimizer_max_budget_usd),
        step=100,
        format="%d",
    )
    simulation_key = SIMULATION_CACHE_KEY.format(
        observation_days=settings.observation_days,
        budget_usd=budget,
    )
    if simulation_key not in st.session_state:
        try:
            st.session_state[simulation_key] = run_simulation(
                analysis,
                settings,
                int(budget),
                reference_date=REFERENCE_DATE,
            )
        except ValueError as error:
            st.error(f"No se pudo ejecutar la simulación: {error}")
            return

    execution: SimulationExecution = st.session_state[simulation_key]
    if execution.status == "no_candidates":
        st.info(
            "No hay activos elegibles para intervención en los grupos críticos actuales."
        )
    elif execution.status == "insufficient_budget":
        st.warning(execution.message)
    elif execution.status == "no_interventions_selected":
        st.info(execution.message)
    elif execution.status == "success":
        st.success(execution.message)
    else:
        st.error(f"Estado de simulación no reconocido: {execution.status}")
        return

    simulation = execution.simulation
    summary_columns = st.columns(2)
    summary_columns[0].metric(
        "Costo seleccionado", f"USD {simulation.total_cost_usd:,}"
    )
    summary_columns[1].metric(
        "Horas recuperadas estimadas",
        f"{simulation.total_hours_recovered:,.1f}",
    )
    if simulation.selected:
        st.dataframe(
            _selected_interventions(execution, assets),
            hide_index=True,
            width="stretch",
            column_config={
                "Costo (USD)": st.column_config.NumberColumn(format="USD %d"),
                "Horas recuperadas": st.column_config.NumberColumn(format="%.1f"),
                "ROI": st.column_config.NumberColumn(format="%.1%"),
            },
        )
    else:
        st.caption("No hay intervenciones seleccionadas para este presupuesto.")

    with st.expander("Supuestos del modelo"):
        st.markdown(
            f"""
- Horizonte de observación: **{settings.observation_days} días**.
- Ventana histórica de reincidencia: **{settings.recurrence_window_days} días**.
- Efectividad de mantenimiento: **{settings.effectiveness_maintenance:.0%}**.
- Efectividad de reinstalación: **{settings.effectiveness_reimage:.0%}**.
- Efectividad de reemplazo: **{settings.effectiveness_replace:.0%}**.
- Costo de soporte: **USD {settings.support_hourly_cost_usd:,.2f}/hora**.
- Objetivo: maximizar las horas de soporte recuperadas; el ROI es informativo.

**Advertencia:** los resultados son proyecciones basadas en estos supuestos,
no garantías de ahorro ni de recuperación de horas.
"""
        )


def _render_maintenance_plan(
    ifo_df: pd.DataFrame,
    settings: AppSettings,
) -> None:
    critical_groups = ifo_df.loc[ifo_df["is_critical"]].copy()
    if critical_groups.empty:
        st.info("No hay grupos críticos en el período de observación seleccionado.")
        return

    plan_key = f"maintenance_plan_{settings.observation_days}"
    plan_exists = plan_key in st.session_state
    if st.button(
        "Generar plan de mantenimiento",
        disabled=plan_exists,
    ):
        try:
            plan = generate_maintenance_plan(critical_groups, settings)
        except ValueError:
            st.error(
                "No se pudo generar el plan de mantenimiento porque los grupos "
                "no superaron la validación de consistencia. Verifique los "
                "grupos analíticos e inténtelo de nuevo."
            )
        else:
            st.session_state[plan_key] = plan

    if plan_key in st.session_state:
        _render_ai_sections(st.session_state[plan_key])


def main() -> None:
    st.set_page_config(page_title="OptiDesk AI", page_icon="🖥️", layout="wide")
    st.title("OptiDesk AI")
    st.caption(f"Fecha de referencia: {REFERENCE_DATE.isoformat()}")

    try:
        base_settings = AppSettings()
    except (ConfigurationError, ValidationError) as error:
        st.error(f"Configuración inválida: {error}")
        st.stop()

    try:
        assets, tickets, asset_report, ticket_report = _load_validated_data(
            base_settings.data_source,
            base_settings.s3_bucket,
            base_settings.s3_prefix,
            str(base_settings.local_data_dir),
            base_settings.aws_region,
        )
    except IngestionError as error:
        st.error(f"No se pudieron cargar o validar los datos: {error}")
        st.stop()

    observation_days = st.sidebar.selectbox(
        "Período de observación (días)",
        options=OBSERVATION_PERIODS,
        index=OBSERVATION_PERIODS.index(90),
    )
    settings = base_settings.model_copy(update={"observation_days": observation_days})

    try:
        ifo_df, global_kpis = _compute_period_metrics(
            assets,
            tickets,
            observation_days,
            base_settings.model_dump(mode="python"),
            REFERENCE_DATE,
        )
    except AnalyticsError as error:
        st.error(f"No se pudo calcular el análisis del período: {error}")
        st.stop()

    analysis = PipelineResult(
        assets=assets,
        tickets=tickets,
        ifo_df=ifo_df,
        global_kpis=global_kpis,
        asset_validation=asset_report,
        ticket_validation=ticket_report,
        reference_date=REFERENCE_DATE,
    )
    tabs = st.tabs(
        [
            "Dashboard ejecutivo",
            "Simulador presupuestal",
            "Planes de mantenimiento",
        ]
    )

    with tabs[0]:
        _render_executive_dashboard(
            ifo_df,
            global_kpis,
            assets,
            tickets,
            settings,
            asset_report,
            ticket_report,
        )
    with tabs[1]:
        _render_simulator(analysis, settings, assets)
    with tabs[2]:
        _render_maintenance_plan(ifo_df, settings)


if __name__ == "__main__":
    main()
