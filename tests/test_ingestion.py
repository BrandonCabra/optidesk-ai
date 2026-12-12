from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, call, patch

import pandas as pd
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from src.config import AppSettings
from src.ingestion import (
    ASSETS_COLUMNS,
    TICKETS_COLUMNS,
    LocalIngestionError,
    S3IngestionError,
    SchemaValidationError,
    load_assets,
    load_tickets,
    validate_assets,
    validate_tickets,
)


def _assets_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "asset_id": "AST-0001",
                "site": "Sede Norte",
                "manufacturer": "Dell",
                "model": "Latitude 5420",
                "os_name": "Windows 11",
                "os_version": "23H2",
                "purchase_date": "2026-07-01",
                "maintenance_cost_usd": 100,
                "reimage_cost_usd": 500,
                "replacement_cost_usd": 1200,
            },
            {
                "asset_id": "AST-0002",
                "site": "Sede Sur",
                "manufacturer": "Lenovo",
                "model": "ThinkPad T14",
                "os_name": "Windows 11",
                "os_version": "23H2",
                "purchase_date": "2026-07-02",
                "maintenance_cost_usd": 120,
                "reimage_cost_usd": 550,
                "replacement_cost_usd": 1400,
            },
        ],
        columns=ASSETS_COLUMNS,
    )


def _tickets_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticket_id": "TCK-0001",
                "asset_id": "AST-0001",
                "category": "Hardware",
                "open_date": "2026-09-13T10:00:00",
                "close_date": "2026-09-13T10:30:00",
                "resolution_hours": 0.5,
            }
        ],
        columns=TICKETS_COLUMNS,
    )


def _local_settings(directory: Path) -> AppSettings:
    return AppSettings(
        _env_file=None,
        data_source="local",
        local_data_dir=directory,
    )


def _s3_settings(
    directory: Path, prefix: str = "///staging/optidesk///"
) -> AppSettings:
    return AppSettings(
        _env_file=None,
        data_source="s3",
        s3_bucket="synthetic-assets",
        s3_prefix=prefix,
        aws_region="us-west-2",
        local_data_dir=directory,
    )


def _set_cell(frame: pd.DataFrame, column: str, value, row: int = 0) -> None:
    frame[column] = frame[column].astype("object")
    frame.at[row, column] = value


def _client_error(code: str, message: str = "synthetic service failure") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "GetObject")


def test_existing_local_csvs_validate_without_discarding_rows() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    settings = _local_settings(data_dir)

    assets = load_assets(settings)
    tickets = load_tickets(settings)
    valid_assets, asset_report = validate_assets(assets)
    valid_tickets, ticket_report = validate_tickets(
        tickets, set(valid_assets["asset_id"])
    )

    assert asset_report.discarded_rows == 0
    assert ticket_report.discarded_rows == 0
    assert asset_report.valid_rows == 200
    assert ticket_report.valid_rows == 1620
    assert list(valid_assets.columns) == ASSETS_COLUMNS
    assert list(valid_tickets.columns) == TICKETS_COLUMNS


def test_local_loaders_read_both_datasets(tmp_path: Path) -> None:
    _assets_frame().to_csv(tmp_path / "assets.csv", index=False)
    _tickets_frame().to_csv(tmp_path / "tickets.csv", index=False)
    settings = _local_settings(tmp_path)

    assert load_assets(settings).shape == (2, len(ASSETS_COLUMNS))
    assert load_tickets(settings).shape == (1, len(TICKETS_COLUMNS))


@pytest.mark.parametrize(
    ("validator", "frame", "missing_column"),
    [
        (validate_assets, _assets_frame(), "site"),
        (validate_tickets, _tickets_frame(), "category"),
    ],
)
def test_missing_columns_are_fatal(validator, frame, missing_column: str) -> None:
    broken = frame.drop(columns=[missing_column])

    with pytest.raises(SchemaValidationError, match="missing columns"):
        if validator is validate_assets:
            validator(broken)
        else:
            validator(broken, {"AST-0001"})


@pytest.mark.parametrize(
    ("validator", "frame"),
    [
        (validate_assets, _assets_frame()),
        (validate_tickets, _tickets_frame()),
    ],
)
def test_additional_columns_are_fatal(validator, frame) -> None:
    frame["unexpected"] = "value"

    with pytest.raises(SchemaValidationError, match="unauthorized additional"):
        if validator is validate_assets:
            validator(frame)
        else:
            validator(frame, {"AST-0001"})


@pytest.mark.parametrize(
    ("validator", "frame", "identifier"),
    [
        (validate_assets, pd.concat([_assets_frame(), _assets_frame()]), "AST-0001"),
        (
            validate_tickets,
            pd.concat([_tickets_frame(), _tickets_frame()]),
            "TCK-0001",
        ),
    ],
)
def test_duplicate_primary_keys_reject_the_entire_file(
    validator,
    frame: pd.DataFrame,
    identifier: str,
) -> None:
    with pytest.raises(SchemaValidationError, match=identifier):
        if validator is validate_assets:
            validator(frame)
        else:
            validator(frame, {"AST-0001"})


def test_empty_dataframe_is_fatal() -> None:
    with pytest.raises(SchemaValidationError, match="no data rows"):
        validate_assets(pd.DataFrame(columns=ASSETS_COLUMNS))


@pytest.mark.parametrize(
    ("asset_id", "site", "purchase_date", "maintenance_cost_usd", "expected_reason"),
    [
        (None, "Sede Norte", "2026-07-01", 100, "missing_asset_id"),
        ("  ", "Sede Norte", "2026-07-01", 100, "missing_asset_id"),
        ("AST-0001", None, "2026-07-01", 100, "missing_site"),
        ("AST-0001", " ", "2026-07-01", 100, "missing_site"),
        ("AST-0001", "Sede Norte", "not-a-date", 100, "invalid_purchase_date"),
        ("AST-0001", "Sede Norte", "2026-07-01", None, "invalid_maintenance_cost_usd"),
        ("AST-0001", "Sede Norte", "2026-07-01", "abc", "invalid_maintenance_cost_usd"),
        ("AST-0001", "Sede Norte", "2026-07-01", 100.5, "invalid_maintenance_cost_usd"),
        ("AST-0001", "Sede Norte", "2026-07-01", 0, "invalid_maintenance_cost_usd"),
        ("AST-0001", "Sede Norte", "2026-07-01", -1, "invalid_maintenance_cost_usd"),
    ],
)
def test_asset_row_errors_are_discarded_and_reported(
    asset_id,
    site,
    purchase_date,
    maintenance_cost_usd,
    expected_reason: str,
) -> None:
    frame = _assets_frame().iloc[[0]].copy()
    _set_cell(frame, "asset_id", asset_id)
    _set_cell(frame, "site", site)
    _set_cell(frame, "purchase_date", purchase_date)
    _set_cell(frame, "maintenance_cost_usd", maintenance_cost_usd)

    valid, report = validate_assets(frame)

    assert valid.empty
    assert report.total_rows == 1
    assert report.valid_rows == 0
    assert report.discarded_rows == 1
    assert report.errors_by_category == {expected_reason: 1}
    assert expected_reason in report.discard_reasons[0]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("reimage_cost_usd", "not-a-number"),
        ("reimage_cost_usd", 300.5),
        ("reimage_cost_usd", 0),
        ("replacement_cost_usd", -5),
    ],
)
def test_invalid_cost_fields_are_counted_by_field(column: str, value) -> None:
    frame = _assets_frame().iloc[[0]].copy()
    _set_cell(frame, column, value)

    valid, report = validate_assets(frame)

    assert valid.empty
    assert report.errors_by_category == {f"invalid_{column}": 1}


@pytest.mark.parametrize(
    ("maintenance_cost", "reimage_cost", "replacement_cost", "expected_discard"),
    [
        (500, 500, 1200, True),
        (100, 1200, 1200, True),
        (100, 500, 1200, False),
    ],
)
def test_intervention_costs_must_be_strictly_ordered(
    maintenance_cost: int,
    reimage_cost: int,
    replacement_cost: int,
    expected_discard: bool,
) -> None:
    frame = _assets_frame().iloc[[0]].copy()
    _set_cell(frame, "maintenance_cost_usd", maintenance_cost)
    _set_cell(frame, "reimage_cost_usd", reimage_cost)
    _set_cell(frame, "replacement_cost_usd", replacement_cost)

    valid, report = validate_assets(frame)

    if expected_discard:
        assert valid.empty
        assert report.errors_by_category == {"incoherent_intervention_costs": 1}
        assert "incoherent_intervention_costs" in report.discard_reasons[0]
        assert report.discarded_rows == 1
    else:
        assert len(valid) == 1
        assert report.errors_by_category == {}
        assert report.discarded_rows == 0


@pytest.mark.parametrize(
    ("column", "value", "expected_reason"),
    [
        ("ticket_id", None, "missing_ticket_id"),
        ("ticket_id", " ", "missing_ticket_id"),
        ("asset_id", None, "missing_asset_id"),
        ("asset_id", "AST-9999", "orphan_asset_id"),
        ("category", None, "missing_category"),
        ("category", " ", "missing_category"),
        ("category", "Facilities", "invalid_category"),
        ("open_date", "not-a-date", "invalid_open_date"),
        ("close_date", "not-a-date", "invalid_close_date"),
        ("close_date", "2026-09-13T09:59:59", "close_before_open"),
        ("resolution_hours", None, "invalid_resolution_hours"),
        ("resolution_hours", "not-a-number", "invalid_resolution_hours"),
        ("resolution_hours", float("nan"), "invalid_resolution_hours"),
        ("resolution_hours", float("inf"), "invalid_resolution_hours"),
        ("resolution_hours", 0, "invalid_resolution_hours"),
        ("resolution_hours", -1, "invalid_resolution_hours"),
    ],
)
def test_ticket_row_errors_are_discarded_and_reported(
    column: str,
    value,
    expected_reason: str,
) -> None:
    frame = _tickets_frame()
    _set_cell(frame, column, value)

    valid, report = validate_tickets(frame, {"AST-0001"})

    assert valid.empty
    assert report.total_rows == 1
    assert report.valid_rows == 0
    assert report.discarded_rows == 1
    assert report.errors_by_category == {expected_reason: 1}
    assert expected_reason in report.discard_reasons[0]


def test_same_day_ticket_compares_full_timestamps_and_is_valid() -> None:
    frame = _tickets_frame()
    _set_cell(frame, "open_date", "2026-09-13T10:00:00")
    _set_cell(frame, "close_date", "2026-09-13T10:00:30")

    valid, report = validate_tickets(frame, {"AST-0001"})

    assert report.discarded_rows == 0
    assert valid.loc[0, "close_date"] > valid.loc[0, "open_date"]


def test_assets_without_tickets_are_preserved() -> None:
    valid_assets, report = validate_assets(_assets_frame())

    assert report.valid_rows == 2
    assert valid_assets["asset_id"].tolist() == ["AST-0001", "AST-0002"]


def test_validation_report_accumulates_categories() -> None:
    frame = pd.concat(
        [
            _assets_frame().iloc[[0]],
            _assets_frame().iloc[[1]],
            _assets_frame().iloc[[0]],
        ],
        ignore_index=True,
    )
    frame["asset_id"] = ["AST-0001", "AST-0002", "AST-0003"]
    _set_cell(frame, "site", "", row=1)
    _set_cell(frame, "purchase_date", "invalid", row=2)

    valid, report = validate_assets(frame)

    assert len(valid) == 1
    assert report.total_rows == 3
    assert report.valid_rows == 1
    assert report.discarded_rows == 2
    assert report.errors_by_category == {
        "missing_site": 1,
        "invalid_purchase_date": 1,
    }
    assert len(report.discard_reasons) == 2


def test_local_missing_file_raises_local_ingestion_error(tmp_path: Path) -> None:
    with pytest.raises(LocalIngestionError, match="does not exist"):
        load_assets(_local_settings(tmp_path))


def test_s3_loaders_read_csvs_and_normalize_prefix(tmp_path: Path) -> None:
    assets_content = _assets_frame().to_csv(index=False).encode("utf-8")
    tickets_content = _tickets_frame().to_csv(index=False).encode("utf-8")
    client = Mock()
    client.get_object.side_effect = [
        {"Body": BytesIO(assets_content)},
        {"Body": BytesIO(tickets_content)},
    ]
    settings = _s3_settings(tmp_path)

    with patch("src.ingestion.boto3.client", return_value=client) as client_factory:
        assets = load_assets(settings)
        tickets = load_tickets(settings)

    assert list(assets.columns) == ASSETS_COLUMNS
    assert list(tickets.columns) == TICKETS_COLUMNS
    assert client_factory.call_args_list[0].args == ("s3",)
    assert client_factory.call_args_list[0].kwargs == {"region_name": "us-west-2"}
    assert client.get_object.call_args_list == [
        call(Bucket="synthetic-assets", Key="staging/optidesk/assets.csv"),
        call(Bucket="synthetic-assets", Key="staging/optidesk/tickets.csv"),
    ]


@pytest.mark.parametrize(
    ("error_code", "message"),
    [
        ("NoSuchBucket", "bucket does not exist"),
        ("NoSuchKey", "object not found"),
        ("AccessDenied", "Access denied"),
    ],
)
def test_s3_client_errors_are_classified_without_local_fallback(
    tmp_path: Path,
    error_code: str,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _assets_frame().to_csv(tmp_path / "assets.csv", index=False)
    settings = _s3_settings(tmp_path)
    client = Mock()
    client.get_object.side_effect = _client_error(
        error_code, "aws_secret_access_key=must-not-be-logged"
    )

    with (
        patch("src.ingestion.boto3.client", return_value=client),
        pytest.raises(S3IngestionError, match=message) as error_info,
    ):
        load_assets(settings)

    assert "must-not-be-logged" not in str(error_info.value)
    assert "must-not-be-logged" not in caplog.text


def test_s3_connection_error_is_safe_and_does_not_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _assets_frame().to_csv(tmp_path / "assets.csv", index=False)
    settings = _s3_settings(tmp_path)
    client = Mock()
    client.get_object.side_effect = EndpointConnectionError(
        endpoint_url="https://example.invalid/aws_secret_access_key=private"
    )

    with (
        patch("src.ingestion.boto3.client", return_value=client),
        pytest.raises(S3IngestionError, match="Connection failure"),
    ):
        load_assets(settings)

    assert "private" not in caplog.text
