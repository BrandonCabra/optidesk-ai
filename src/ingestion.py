from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
)

from src.config import AppSettings

logger = logging.getLogger(__name__)

ASSETS_COLUMNS = [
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
TICKETS_COLUMNS = [
    "ticket_id",
    "asset_id",
    "category",
    "open_date",
    "close_date",
    "resolution_hours",
]
ASSET_TEXT_COLUMNS = ["site", "manufacturer", "model", "os_name", "os_version"]
COST_COLUMNS = [
    "maintenance_cost_usd",
    "reimage_cost_usd",
    "replacement_cost_usd",
]
VALID_CATEGORIES = {
    "Hardware",
    "Operating System",
    "Network",
    "Security",
    "Application",
    "Peripheral",
    "Identity",
    "Storage",
}


class IngestionError(Exception):
    """Base exception for ingestion and input validation failures."""


class SchemaValidationError(IngestionError):
    """Raised when an input file cannot satisfy the fixed CSV schema."""


class LocalIngestionError(IngestionError):
    """Raised when a configured local CSV cannot be read."""


class S3IngestionError(IngestionError):
    """Raised when an S3 CSV cannot be read."""


@dataclass
class ValidationReport:
    dataset_name: str
    total_rows: int
    valid_rows: int
    discarded_rows: int
    errors_by_category: dict[str, int]
    discard_reasons: list[str]


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(value, str) and not value.strip()


def _normalized_text(value: Any) -> str | None:
    if _is_blank(value):
        return None
    return str(value).strip()


def _safe_identifier(value: Any) -> str:
    normalized = _normalized_text(value)
    if normalized is None:
        return "<missing>"
    if (
        re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", normalized)
        or re.search(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", normalized, re.IGNORECASE)
        or re.search(
            r"(?i)(?:secret|token|password|credential)\s*[:=]\s*\S+", normalized
        )
    ):
        return "<redacted>"
    return normalized.replace("\r", "\\r").replace("\n", "\\n")[:80]


def _validate_schema(df: pd.DataFrame, expected: list[str], dataset: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(f"{dataset} must be provided as a DataFrame")

    errors: list[str] = []
    duplicate_columns = [
        _safe_identifier(column) for column in df.columns[df.columns.duplicated()]
    ]
    missing_columns = sorted(set(expected) - set(df.columns))
    additional_columns = [
        _safe_identifier(column)
        for column in sorted(set(df.columns) - set(expected), key=str)
    ]
    if duplicate_columns:
        errors.append(f"duplicate columns: {duplicate_columns}")
    if missing_columns:
        errors.append(f"missing columns: {missing_columns}")
    if additional_columns:
        errors.append(f"unauthorized additional columns: {additional_columns}")
    if df.empty:
        errors.append("file contains no data rows")
    if errors:
        message = f"Invalid {dataset} schema: " + "; ".join(errors)
        logger.error("%s", message)
        raise SchemaValidationError(message)


def _duplicate_identifiers(df: pd.DataFrame, column: str) -> list[str]:
    row_positions: defaultdict[str, list[int]] = defaultdict(list)
    for position, value in enumerate(df[column].tolist()):
        normalized = _normalized_text(value)
        if normalized is not None:
            row_positions[normalized].append(position)
    return [
        _safe_identifier(identifier)
        for identifier, positions in row_positions.items()
        if len(positions) > 1
    ]


def _parse_datetime(value: Any) -> pd.Timestamp | None:
    if _is_blank(value) or isinstance(value, (bool, int, float, np.number)):
        return None
    if not isinstance(value, (str, pd.Timestamp, np.datetime64)):
        from datetime import date, datetime

        if not isinstance(value, (date, datetime)):
            return None
    try:
        parsed = pd.to_datetime(value, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(parsed):
        return None
    timestamp = pd.Timestamp(parsed)
    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _parse_finite_number(value: Any) -> float | None:
    if _is_blank(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(pd.to_numeric(value, errors="coerce"))
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _parse_positive_integer(value: Any) -> int | None:
    number = _parse_finite_number(value)
    if number is None or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _finish_validation(
    dataset_name: str,
    total_rows: int,
    valid_df: pd.DataFrame,
    discard_reasons: list[str],
) -> ValidationReport:
    errors_by_category = dict(
        Counter(reason.rsplit(": ", maxsplit=1)[-1] for reason in discard_reasons)
    )
    report = ValidationReport(
        dataset_name=dataset_name,
        total_rows=total_rows,
        valid_rows=len(valid_df),
        discarded_rows=total_rows - len(valid_df),
        errors_by_category=errors_by_category,
        discard_reasons=discard_reasons,
    )
    for reason in discard_reasons:
        logger.warning("%s validation discarded %s", dataset_name, reason)
    logger.info(
        "%s validation completed: total_rows=%d valid_rows=%d "
        "discarded_rows=%d errors_by_category=%s",
        dataset_name,
        report.total_rows,
        report.valid_rows,
        report.discarded_rows,
        report.errors_by_category,
    )
    return report


def _record_discard(
    discard_reasons: list[str],
    dataset_name: str,
    identifier_column: str,
    row_number: int,
    identifier: Any,
    category: str,
    related_identifier: Any = None,
) -> None:
    reason = f"row {row_number} ({identifier_column}={_safe_identifier(identifier)})"
    if related_identifier is not None:
        reason += f" related_id={_safe_identifier(related_identifier)}"
    discard_reasons.append(f"{reason}: {category}")


def validate_assets(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    _validate_schema(df, ASSETS_COLUMNS, "assets.csv")
    duplicates = _duplicate_identifiers(df, "asset_id")
    if duplicates:
        message = f"Duplicate asset_id values in assets.csv: {duplicates}"
        logger.error("%s", message)
        raise SchemaValidationError(message)

    keep_rows = np.ones(len(df), dtype=bool)
    discard_reasons: list[str] = []
    for position, (_, row) in enumerate(df.iterrows()):
        asset_id = row["asset_id"]
        reason: str | None = None
        if _is_blank(asset_id):
            reason = "missing_asset_id"
        else:
            for column in ASSET_TEXT_COLUMNS:
                if _is_blank(row[column]):
                    reason = f"missing_{column}"
                    break
            if reason is None and _parse_datetime(row["purchase_date"]) is None:
                reason = "invalid_purchase_date"
            if reason is None:
                parsed_costs: list[int] = []
                for column in COST_COLUMNS:
                    cost = _parse_positive_integer(row[column])
                    if cost is None:
                        reason = f"invalid_{column}"
                        break
                    parsed_costs.append(cost)
                if reason is None and not (
                    parsed_costs[0] < parsed_costs[1] < parsed_costs[2]
                ):
                    reason = "incoherent_intervention_costs"

        if reason is not None:
            keep_rows[position] = False
            _record_discard(
                discard_reasons,
                "assets",
                "asset_id",
                position + 2,
                asset_id,
                reason,
            )

    valid_df = df.iloc[keep_rows].loc[:, ASSETS_COLUMNS].copy()
    for column in ["asset_id", *ASSET_TEXT_COLUMNS]:
        valid_df[column] = valid_df[column].map(
            lambda value: str(value).strip() if not _is_blank(value) else value
        )
    valid_df["purchase_date"] = pd.to_datetime(
        valid_df["purchase_date"], errors="raise", format="mixed"
    )
    for column in COST_COLUMNS:
        valid_df[column] = pd.to_numeric(valid_df[column], errors="raise").astype(
            "int64"
        )

    report = _finish_validation("assets.csv", len(df), valid_df, discard_reasons)
    return valid_df.reset_index(drop=True), report


def validate_tickets(
    df: pd.DataFrame,
    valid_asset_ids: set[str],
) -> tuple[pd.DataFrame, ValidationReport]:
    _validate_schema(df, TICKETS_COLUMNS, "tickets.csv")
    duplicates = _duplicate_identifiers(df, "ticket_id")
    if duplicates:
        message = f"Duplicate ticket_id values in tickets.csv: {duplicates}"
        logger.error("%s", message)
        raise SchemaValidationError(message)

    normalized_asset_ids = {
        normalized
        for asset_id in valid_asset_ids
        if (normalized := _normalized_text(asset_id)) is not None
    }
    keep_rows = np.ones(len(df), dtype=bool)
    discard_reasons: list[str] = []
    for position, (_, row) in enumerate(df.iterrows()):
        ticket_id = row["ticket_id"]
        asset_id = row["asset_id"]
        normalized_asset_id = _normalized_text(asset_id)
        category = _normalized_text(row["category"])
        reason: str | None = None

        if _is_blank(ticket_id):
            reason = "missing_ticket_id"
        elif normalized_asset_id is None:
            reason = "missing_asset_id"
        elif normalized_asset_id not in normalized_asset_ids:
            reason = "orphan_asset_id"
        elif category is None:
            reason = "missing_category"
        elif category not in VALID_CATEGORIES:
            reason = "invalid_category"

        resolution_hours = _parse_finite_number(row["resolution_hours"])
        if reason is None and (resolution_hours is None or resolution_hours <= 0):
            reason = "invalid_resolution_hours"
        open_date = _parse_datetime(row["open_date"])
        close_date = _parse_datetime(row["close_date"])
        if reason is None and open_date is None:
            reason = "invalid_open_date"
        if reason is None and close_date is None:
            reason = "invalid_close_date"
        if (
            reason is None
            and open_date is not None
            and close_date is not None
            and close_date < open_date
        ):
            reason = "close_before_open"

        if reason is not None:
            keep_rows[position] = False
            _record_discard(
                discard_reasons,
                "tickets",
                "ticket_id",
                position + 2,
                ticket_id,
                reason,
                related_identifier=asset_id,
            )

    valid_df = df.iloc[keep_rows].loc[:, TICKETS_COLUMNS].copy()
    for column in ["ticket_id", "asset_id", "category"]:
        valid_df[column] = valid_df[column].map(
            lambda value: str(value).strip() if not _is_blank(value) else value
        )
    valid_df["open_date"] = pd.to_datetime(
        valid_df["open_date"], errors="raise", format="mixed", utc=True
    ).dt.tz_localize(None)
    valid_df["close_date"] = pd.to_datetime(
        valid_df["close_date"], errors="raise", format="mixed", utc=True
    ).dt.tz_localize(None)
    valid_df["resolution_hours"] = pd.to_numeric(
        valid_df["resolution_hours"], errors="raise"
    ).astype("float64")

    report = _finish_validation("tickets.csv", len(df), valid_df, discard_reasons)
    return valid_df.reset_index(drop=True), report


def _read_csv_content(content: bytes, dataset_name: str) -> pd.DataFrame:
    try:
        dataframe = pd.read_csv(BytesIO(content), encoding="utf-8")
    except pd.errors.EmptyDataError:
        message = f"{dataset_name} is empty or has no readable header"
        logger.error("%s", message)
        raise SchemaValidationError(message) from None
    except pd.errors.ParserError:
        message = f"{dataset_name} is malformed or unreadable"
        logger.error("%s", message)
        raise SchemaValidationError(message) from None
    except UnicodeDecodeError:
        message = f"{dataset_name} is not valid UTF-8 CSV"
        logger.error("%s", message)
        raise SchemaValidationError(message) from None
    return dataframe


def _load_local_csv(settings: AppSettings, filename: str) -> pd.DataFrame:
    path = Path(settings.local_data_dir) / filename
    try:
        if not path.is_file():
            message = f"Local CSV file does not exist: {path}"
            logger.error("%s", message)
            raise LocalIngestionError(message)
        dataframe = pd.read_csv(path, encoding="utf-8")
    except LocalIngestionError:
        raise
    except (OSError, PermissionError) as error:
        message = f"Unable to read local CSV file: {path}"
        logger.error("%s (%s)", message, type(error).__name__)
        raise LocalIngestionError(message) from None
    except pd.errors.EmptyDataError:
        message = f"{filename} is empty or has no readable header"
        logger.error("%s", message)
        raise SchemaValidationError(message) from None
    except pd.errors.ParserError:
        message = f"{filename} is malformed or unreadable"
        logger.error("%s", message)
        raise SchemaValidationError(message) from None
    except UnicodeDecodeError:
        message = f"{filename} is not valid UTF-8 CSV"
        logger.error("%s", message)
        raise SchemaValidationError(message) from None

    logger.info(
        "Loaded %s from local path %s: %d rows",
        filename,
        path,
        len(dataframe),
    )
    return dataframe


def _s3_object_key(settings: AppSettings, filename: str) -> str:
    prefix = settings.s3_prefix.strip("/")
    return f"{prefix}/{filename}" if prefix else filename


def _client_error_message(
    error: ClientError,
    dataset_name: str,
    bucket: str,
    key: str,
) -> str:
    raw_code = error.response.get("Error", {}).get("Code", "Unknown")
    error_code = re.sub(r"[^A-Za-z0-9_-]", "", str(raw_code))[:40] or "Unknown"
    location = f"s3://{bucket}/{key}"
    if error_code == "NoSuchBucket":
        return f"S3 bucket does not exist while loading {dataset_name}"
    if error_code in {"NoSuchKey", "NotFound", "404"}:
        return f"S3 object not found for {dataset_name}: {location}"
    if error_code in {"AccessDenied", "403", "Forbidden"}:
        return f"Access denied reading {dataset_name} from S3"
    if error_code in {"InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken"}:
        return f"AWS authentication failed while reading {dataset_name} from S3"
    return f"S3 returned error {error_code} while reading {dataset_name}"


def _load_s3_csv(settings: AppSettings, filename: str) -> pd.DataFrame:
    key = _s3_object_key(settings, filename)
    try:
        client = boto3.client("s3", region_name=settings.aws_region)
        response = client.get_object(Bucket=settings.s3_bucket, Key=key)
        body = response["Body"]
        try:
            content = body.read()
        finally:
            body.close()
    except ClientError as error:
        message = _client_error_message(error, filename, settings.s3_bucket, key)
        logger.error("%s", message)
        raise S3IngestionError(message) from None
    except BotoCoreError as error:
        if isinstance(
            error,
            (
                EndpointConnectionError,
                ConnectTimeoutError,
                ReadTimeoutError,
                ConnectionClosedError,
            ),
        ):
            message = f"Connection failure while reading {filename} from S3"
        elif isinstance(error, NoCredentialsError):
            message = f"AWS credentials unavailable while reading {filename} from S3"
        else:
            message = f"AWS SDK failure while reading {filename} from S3"
        logger.error("%s (%s)", message, type(error).__name__)
        raise S3IngestionError(message) from None
    except (OSError, KeyError, AttributeError, TypeError) as error:
        message = f"Unable to read S3 response for {filename}"
        logger.error("%s (%s)", message, type(error).__name__)
        raise S3IngestionError(message) from None

    dataframe = _read_csv_content(content, filename)
    logger.info(
        "Loaded %s from S3 location s3://%s/%s: %d rows",
        filename,
        settings.s3_bucket,
        key,
        len(dataframe),
    )
    return dataframe


def _load_csv(settings: AppSettings, filename: str) -> pd.DataFrame:
    if settings.data_source == "local":
        return _load_local_csv(settings, filename)
    if settings.data_source == "s3":
        return _load_s3_csv(settings, filename)
    raise IngestionError(f"Unsupported data source: {settings.data_source}")


def load_assets(settings: AppSettings) -> pd.DataFrame:
    return _load_csv(settings, "assets.csv")


def load_tickets(settings: AppSettings) -> pd.DataFrame:
    return _load_csv(settings, "tickets.csv")
