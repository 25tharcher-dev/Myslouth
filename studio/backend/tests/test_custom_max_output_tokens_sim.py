# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Simulation suite for the per-connection ``max_output_tokens`` override.

Covers the parts of that feature a single happy-path test cannot reach:

* the schema migration matrix for ``providers_db._ensure_schema`` -- a fresh file,
  a database a PREVIOUS Studio release actually wrote, every combination of
  missing columns, repeated migration, and what a NULL means;
* forwards compatibility -- a user who upgrades, saves an override, then reverts
  to the previous release, whose ``providers_db`` has never heard of the column;
* the validation boundaries of the ``ProviderCreate`` / ``ProviderUpdate`` field,
  through both the Python constructor and the JSON body an HTTP request carries;
* the route-level contract for every provider type in the registry, asserted
  against the stored row rather than only the response;
* exact round-tripping at the largest value the field accepts;
* the metadata rollback when a credential write fails mid-update.

No network, no GPU, no server: the routes are driven as plain coroutines and every
database is a per-test temporary file.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sqlite3
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Literal

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError

from auth import storage as auth_storage
from core.inference.providers import PROVIDER_REGISTRY, get_provider_info
from models.providers import MAX_JSON_SAFE_INTEGER, ProviderCreate, ProviderUpdate
from storage import credential_secrets, providers_db


# ── Route module under test ───────────────────────────────────────
#
# routes/providers.py imports its siblings as ``routes.*``. Loading it by path
# under a private name (the pattern test_credential_routes.py uses) keeps this
# file importable without the whole ``routes`` package, while still executing the
# real module -- ``storage.providers_db`` is a shared import, so the fixtures
# below isolate the database for the route and for direct storage calls alike.


def _load_route_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_routes_dir = Path(__file__).resolve().parents[1] / "routes"
_previous_routes = sys.modules.get("routes")
_routes_package = types.ModuleType("routes")
_routes_package.__path__ = [str(_routes_dir)]
sys.modules["routes"] = _routes_package
try:
    _load_route_module("routes.provider_credentials", _routes_dir / "provider_credentials.py")
    providers_route = _load_route_module(
        "_max_output_sim_providers_route", _routes_dir / "providers.py"
    )
finally:
    sys.modules.pop("routes.provider_credentials", None)
    if _previous_routes is None:
        sys.modules.pop("routes", None)
    else:
        sys.modules["routes"] = _previous_routes


CREDENTIAL = ("alice", None)

# Every registry type that is NOT the generic Custom entry. Read from the registry
# rather than hardcoded, so a provider added later is covered without an edit here.
NON_CUSTOM_PROVIDER_TYPES = tuple(t for t in PROVIDER_REGISTRY if t != "custom")


# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture()
def isolated_providers_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A per-test studio.db for direct ``providers_db`` calls."""
    db_path = tmp_path / "studio.db"
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: db_path)
    monkeypatch.setattr(providers_db, "ensure_dir", lambda _path: None)
    providers_db._schema_ready = False
    yield db_path
    providers_db._schema_ready = False


@pytest.fixture()
def provider_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every database the provider routes touch. Yields the studio.db path."""
    auth_db = tmp_path / "auth.db"
    studio_db = tmp_path / "studio.db"
    monkeypatch.setattr(auth_storage, "DB_PATH", auth_db)
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", None)
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: studio_db)
    monkeypatch.setattr(credential_secrets, "studio_db_path", lambda: studio_db)
    monkeypatch.setattr(providers_db, "ensure_dir", lambda _path: None)
    monkeypatch.setattr(credential_secrets, "ensure_dir", lambda _path: None)
    monkeypatch.setattr(
        credential_secrets,
        "get_or_create_credential_encryption_key",
        auth_storage.get_or_create_credential_encryption_key,
    )
    providers_db._schema_ready = False
    credential_secrets._schema_ready = False
    yield studio_db
    providers_db._schema_ready = False
    credential_secrets._schema_ready = False
    auth_storage._credential_encryption_key_cache = None


# ── Helpers ───────────────────────────────────────────────────────


def _columns(db_path: Path, table: str = "llm_providers") -> list[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    finally:
        conn.close()


def _column_info(db_path: Path, column: str) -> dict:
    """The raw ``PRAGMA table_info`` row for *column*, so declared type and
    nullability are asserted against SQLite rather than against the DDL string."""
    conn = sqlite3.connect(str(db_path))
    try:
        for row in conn.execute("PRAGMA table_info(llm_providers)").fetchall():
            if row[1] == column:
                return {"type": row[2], "notnull": row[3], "default": row[4], "pk": row[5]}
    finally:
        conn.close()
    raise AssertionError(f"column {column!r} is missing")


def _raw_max_output_tokens(db_path: Path, provider_id: str):
    """Read the column straight out of SQLite, bypassing every layer under test."""
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT max_output_tokens FROM llm_providers WHERE id = ?", (provider_id,)
        ).fetchone()
    finally:
        conn.close()
    assert row is not None, f"no row for {provider_id!r}"
    return row[0]


_PRE_PR_TABLE_DDL = """
    CREATE TABLE llm_providers (
        id TEXT NOT NULL PRIMARY KEY,
        provider_type TEXT NOT NULL,
        display_name TEXT NOT NULL,
        base_url TEXT NOT NULL,
        is_enabled INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
"""

_OPTIONAL_COLUMN_DDL = {
    "models_json": "ALTER TABLE llm_providers ADD COLUMN models_json TEXT NOT NULL DEFAULT '[]'",
    "available_models_json": (
        "ALTER TABLE llm_providers ADD COLUMN available_models_json TEXT NOT NULL DEFAULT '[]'"
    ),
    "max_output_tokens": "ALTER TABLE llm_providers ADD COLUMN max_output_tokens INTEGER",
}


def _build_table_with(db_path: Path, present: tuple[str, ...]) -> None:
    """Create an ``llm_providers`` table carrying exactly *present* optional columns."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(_PRE_PR_TABLE_DDL)
        for name in ("models_json", "available_models_json", "max_output_tokens"):
            if name in present:
                conn.execute(_OPTIONAL_COLUMN_DDL[name])
        conn.commit()
    finally:
        conn.close()


def _insert_legacy_row(db_path: Path, provider_id: str, present: tuple[str, ...]) -> None:
    """Insert a row naming only the columns that exist, the way older code would."""
    cols = ["id", "provider_type", "display_name", "base_url", "is_enabled"]
    vals = [provider_id, "custom", "Legacy", "https://example.com/v1", 1]
    if "models_json" in present:
        cols.append("models_json")
        vals.append('["a/b"]')
    if "available_models_json" in present:
        cols.append("available_models_json")
        vals.append('["a/b", "c/d"]')
    cols += ["created_at", "updated_at"]
    vals += ["2020-01-01T00:00:00+00:00", "2020-01-01T00:00:00+00:00"]
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            f"INSERT INTO llm_providers ({', '.join(cols)}) VALUES ({', '.join('?' * len(vals))})",
            vals,
        )
        conn.commit()
    finally:
        conn.close()


# ── The pre-PR storage module, verbatim ───────────────────────────

_BASELINE_COMMIT = "6d4a9ff4b"

# storage/providers_db.py exactly as it stood at _BASELINE_COMMIT, the commit this
# PR branched from. Embedded rather than fetched, so the forwards-compatibility
# tests below run in a source tarball with no git history; the copy is checked
# against the real blob by test_embedded_pre_pr_module_matches_the_baseline_commit
# whenever the repository IS available.
_PRE_PR_PROVIDERS_DB_SOURCE = r'''# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""SQLite storage for external LLM provider configurations.

Same pattern as studio_db.py (module-level functions, raw sqlite3, WAL,
per-function connections). API keys are NOT stored here: they live only in
the browser (localStorage) and are sent encrypted per-request.

Enabled model selections and discovered catalog IDs are stored server-side so
remote Studio clients see the same connection state (#7281).
"""

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

from utils.paths import studio_db_path, ensure_dir

_schema_lock = threading.Lock()
_schema_ready = False


def _encode_models_json(models: Optional[list[str]]) -> str:
    if not models:
        return "[]"
    return json.dumps([str(model).strip() for model in models if str(model).strip()])


def _decode_models_json(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(model).strip() for model in parsed if str(model).strip()]


def _row_models(row: sqlite3.Row) -> tuple[list[str], list[str]]:
    return (
        _decode_models_json(row["models_json"] if "models_json" in row.keys() else None),
        _decode_models_json(
            row["available_models_json"] if "available_models_json" in row.keys() else None
        ),
    )


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the llm_providers table if absent. Called once per process."""
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_providers (
            id TEXT NOT NULL PRIMARY KEY,
            provider_type TEXT NOT NULL,
            display_name TEXT NOT NULL,
            base_url TEXT NOT NULL,
            is_enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(llm_providers)").fetchall()}
    if "models_json" not in existing_cols:
        conn.execute("ALTER TABLE llm_providers ADD COLUMN models_json TEXT NOT NULL DEFAULT '[]'")
    if "available_models_json" not in existing_cols:
        conn.execute(
            "ALTER TABLE llm_providers ADD COLUMN available_models_json TEXT NOT NULL DEFAULT '[]'"
        )


def get_connection() -> sqlite3.Connection:
    """Open studio.db with WAL mode, create table once per process."""
    global _schema_ready
    db_path = studio_db_path()
    ensure_dir(db_path.parent)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    if not _schema_ready:
        with _schema_lock:
            if not _schema_ready:
                try:
                    _ensure_schema(conn)
                    _schema_ready = True
                except Exception:
                    conn.close()
                    raise
    return conn


def create_provider(
    id: str,
    provider_type: str,
    display_name: str,
    base_url: str,
    models: Optional[list[str]] = None,
    available_models: Optional[list[str]] = None,
) -> None:
    """Insert a new provider configuration."""
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO llm_providers (
                id, provider_type, display_name, base_url,
                models_json, available_models_json,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                id,
                provider_type,
                display_name,
                base_url,
                _encode_models_json(models),
                _encode_models_json(available_models),
                now,
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def update_provider(
    id: str,
    display_name: Optional[str] = None,
    base_url: Optional[str] = None,
    is_enabled: Optional[bool] = None,
    models: Optional[list[str]] = None,
    available_models: Optional[list[str]] = None,
) -> bool:
    """Update fields on an existing provider. Returns True if a row was updated."""
    updates = []
    params = []
    if display_name is not None:
        updates.append("display_name = ?")
        params.append(display_name)
    if base_url is not None:
        updates.append("base_url = ?")
        params.append(base_url)
    if is_enabled is not None:
        updates.append("is_enabled = ?")
        params.append(1 if is_enabled else 0)
    if models is not None:
        updates.append("models_json = ?")
        params.append(_encode_models_json(models))
    if available_models is not None:
        updates.append("available_models_json = ?")
        params.append(_encode_models_json(available_models))
    if not updates:
        return False
    updates.append("updated_at = ?")
    params.append(datetime.now(timezone.utc).isoformat())
    params.append(id)

    conn = get_connection()
    try:
        cursor = conn.execute(
            f"UPDATE llm_providers SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def delete_provider(id: str) -> bool:
    """Delete a provider by ID. Returns True if a row was deleted."""
    conn = get_connection()
    try:
        cursor = conn.execute("DELETE FROM llm_providers WHERE id = ?", (id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def get_provider(id: str) -> Optional[dict]:
    """Fetch a single provider by ID."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM llm_providers WHERE id = ?", (id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        models, available_models = _row_models(row)
        data["models"] = models
        data["available_models"] = available_models
        return data
    finally:
        conn.close()


def list_providers() -> list[dict]:
    """List all provider configurations, ordered by creation time."""
    conn = get_connection()
    try:
        rows = conn.execute("SELECT * FROM llm_providers ORDER BY created_at").fetchall()
        providers: list[dict] = []
        for row in rows:
            data = dict(row)
            models, available_models = _row_models(row)
            data["models"] = models
            data["available_models"] = available_models
            providers.append(data)
        return providers
    finally:
        conn.close()
'''


@pytest.fixture()
def pre_pr_providers_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The baseline-commit ``providers_db``, loaded as its own module.

    Its own ``_schema_ready`` flag and ``_schema_lock``, so it migrates the file it
    is pointed at exactly as a separate Studio process would.
    """
    source_path = tmp_path / "pre_pr_providers_db.py"
    source_path.write_text(_PRE_PR_PROVIDERS_DB_SOURCE, encoding = "utf-8")
    name = f"_pre_pr_providers_db_{tmp_path.name}"
    spec = importlib.util.spec_from_file_location(name, source_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ensure_dir", lambda _path: None)
    try:
        yield module
    finally:
        sys.modules.pop(name, None)


def _point_at(module, db_path: Path) -> None:
    module.studio_db_path = lambda: db_path
    module._schema_ready = False


# ── 1. Schema migration matrix ────────────────────────────────────


def test_schema_is_created_when_the_database_file_does_not_exist(isolated_providers_db: Path):
    assert not isolated_providers_db.exists()
    providers_db.get_connection().close()

    cols = _columns(isolated_providers_db)
    assert "max_output_tokens" in cols
    info = _column_info(isolated_providers_db, "max_output_tokens")
    # Nullable with no default: NULL is the representation of "no override", and
    # nothing may coerce it to 0 or to a cap.
    assert info["type"] == "INTEGER"
    assert info["notnull"] == 0
    assert info["default"] is None


def test_schema_is_created_on_a_zero_byte_database_file(isolated_providers_db: Path):
    """An empty file is a valid empty SQLite database; the migration must not choke."""
    isolated_providers_db.touch()
    assert isolated_providers_db.stat().st_size == 0

    providers_db.get_connection().close()
    assert "max_output_tokens" in _columns(isolated_providers_db)

    providers_db.create_provider(
        id = "fresh",
        provider_type = "custom",
        display_name = "Fresh",
        base_url = "https://example.com/v1",
        max_output_tokens = 4096,
    )
    assert providers_db.get_provider("fresh")["max_output_tokens"] == 4096


def test_a_real_pre_pr_database_migrates_and_keeps_its_rows(
    isolated_providers_db: Path, pre_pr_providers_db
):
    """The upgrade case, against a database the PREVIOUS release actually wrote.

    Not a hand-written CREATE TABLE: the baseline module builds the file, including
    its own two ALTER-added columns, and writes rows through its own INSERT.
    """
    _point_at(pre_pr_providers_db, isolated_providers_db)
    pre_pr_providers_db.create_provider(
        id = "old-custom",
        provider_type = "custom",
        display_name = "Old Custom",
        base_url = "https://example.com/v1",
        models = ["vendor/model"],
        available_models = ["vendor/model", "vendor/other"],
    )
    pre_pr_providers_db.create_provider(
        id = "old-openai",
        provider_type = "openai",
        display_name = "Old OpenAI",
        base_url = "https://api.openai.com/v1",
    )
    assert "max_output_tokens" not in _columns(isolated_providers_db)

    # Now the new code opens the very same file.
    row = providers_db.get_provider("old-custom")
    assert row["max_output_tokens"] is None
    assert row["models"] == ["vendor/model"]
    assert row["available_models"] == ["vendor/model", "vendor/other"]
    assert row["display_name"] == "Old Custom"
    assert row["created_at"] == row["updated_at"]
    assert providers_db.get_provider("old-openai")["max_output_tokens"] is None
    assert {p["id"] for p in providers_db.list_providers()} == {"old-custom", "old-openai"}

    # And the migrated row now accepts an override.
    assert providers_db.update_provider(id = "old-custom", max_output_tokens = 262144)
    assert _raw_max_output_tokens(isolated_providers_db, "old-custom") == 262144
    assert _raw_max_output_tokens(isolated_providers_db, "old-openai") is None


@pytest.mark.parametrize(
    "present",
    [
        (),
        ("models_json",),
        ("available_models_json",),
        ("max_output_tokens",),
        ("models_json", "available_models_json"),
        ("models_json", "max_output_tokens"),
        ("available_models_json", "max_output_tokens"),
        ("models_json", "available_models_json", "max_output_tokens"),
    ],
    ids = lambda present: "+".join(present) or "none",
)
def test_every_missing_column_combination_is_backfilled(
    isolated_providers_db: Path, present: tuple[str, ...]
):
    """All eight states of the three optional columns converge on the full schema.

    ``_ensure_schema`` reads ``PRAGMA table_info`` ONCE and then decides all three
    ALTERs from that single snapshot, so a partially migrated table -- which is what
    an interrupted upgrade leaves behind -- is the case that matters.
    """
    _build_table_with(isolated_providers_db, present)
    _insert_legacy_row(isolated_providers_db, "row-1", present)

    providers_db.get_connection().close()

    cols = _columns(isolated_providers_db)
    for name in ("models_json", "available_models_json", "max_output_tokens"):
        assert name in cols, f"{name} missing after migration from {present!r}"

    row = providers_db.get_provider("row-1")
    assert row is not None
    assert row["max_output_tokens"] is None
    assert row["display_name"] == "Legacy"
    # The backfill DEFAULT applies to pre-existing rows for the two JSON columns;
    # the row keeps whatever it already had where the column already existed.
    assert row["models"] == (["a/b"] if "models_json" in present else [])
    assert row["available_models"] == (["a/b", "c/d"] if "available_models_json" in present else [])

    # The migrated table is writable through the new INSERT, which names all three.
    providers_db.create_provider(
        id = "row-2",
        provider_type = "custom",
        display_name = "New",
        base_url = "https://example.com/v1",
        max_output_tokens = 8192,
    )
    assert _raw_max_output_tokens(isolated_providers_db, "row-2") == 8192


@pytest.mark.parametrize("runs", [2, 3])
def test_ensure_schema_is_idempotent(isolated_providers_db: Path, runs: int):
    """Repeated migration must not raise ``duplicate column name``.

    ``_schema_ready`` short-circuits the second call inside one process, so the
    guard is exercised directly rather than through ``get_connection``.
    """
    conn = sqlite3.connect(str(isolated_providers_db))
    try:
        for _ in range(runs):
            providers_db._ensure_schema(conn)
        conn.commit()
        cols = [row[1] for row in conn.execute("PRAGMA table_info(llm_providers)").fetchall()]
    finally:
        conn.close()

    assert cols.count("max_output_tokens") == 1
    assert cols.count("models_json") == 1
    assert cols.count("available_models_json") == 1


def test_ensure_schema_is_idempotent_across_independent_module_instances(
    isolated_providers_db: Path,
):
    """A second Studio process opening the same file must not re-run the ALTERs.

    Sequential, which is the realistic shape: ``_schema_ready`` is per process, so a
    second process starts with the flag unset and migrates a file that is already
    migrated.
    """
    providers_db.get_connection().close()

    spec = importlib.util.spec_from_file_location(
        "_second_providers_db", Path(providers_db.__file__)
    )
    second = importlib.util.module_from_spec(spec)
    sys.modules["_second_providers_db"] = second
    try:
        spec.loader.exec_module(second)
        second.studio_db_path = lambda: isolated_providers_db
        second.ensure_dir = lambda _path: None
        second.get_connection().close()
    finally:
        sys.modules.pop("_second_providers_db", None)

    assert _columns(isolated_providers_db).count("max_output_tokens") == 1


def test_null_max_output_tokens_survives_unrelated_storage_updates(isolated_providers_db: Path):
    """NULL means "no override" and only an explicit request may change it."""
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
    )
    assert _raw_max_output_tokens(isolated_providers_db, "p1") is None

    # Omitting the argument leaves the column alone (the _UNSET sentinel), which is
    # what distinguishes "not mentioned" from "explicitly cleared".
    assert providers_db.update_provider(id = "p1", display_name = "Renamed")
    assert _raw_max_output_tokens(isolated_providers_db, "p1") is None

    assert providers_db.update_provider(id = "p1", max_output_tokens = 16384)
    assert _raw_max_output_tokens(isolated_providers_db, "p1") == 16384

    assert providers_db.update_provider(id = "p1", models = ["x/y"], is_enabled = False)
    assert _raw_max_output_tokens(isolated_providers_db, "p1") == 16384

    assert providers_db.update_provider(id = "p1", max_output_tokens = None)
    assert _raw_max_output_tokens(isolated_providers_db, "p1") is None


def test_update_provider_with_only_a_cleared_override_is_still_a_write(isolated_providers_db: Path):
    """``max_output_tokens = None`` is a field, not an absence: it must return True.

    The sentinel default is what makes this distinguishable; a plain ``None`` default
    would make this call indistinguishable from ``update_provider(id = ...)`` and
    return False without writing.
    """
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        max_output_tokens = 9999,
    )
    assert providers_db.update_provider(id = "p1", max_output_tokens = None) is True
    assert _raw_max_output_tokens(isolated_providers_db, "p1") is None
    # Nothing at all named still writes nothing.
    assert providers_db.update_provider(id = "p1") is False


# ── 2. Downgrade / forwards compatibility ─────────────────────────


def test_the_previous_release_still_reads_and_writes_a_migrated_database(
    isolated_providers_db: Path, pre_pr_providers_db
):
    """The revert case: upgrade, save an override, then run the OLD code again.

    The old module's ``SELECT *`` -> ``dict(row)`` sees a column it has never heard
    of, its INSERT does not name that column, and its UPDATE cannot mention it. None
    of that may fail, and none of it may destroy a value the newer release stored.
    """
    providers_db.create_provider(
        id = "with-override",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        models = ["vendor/model"],
        max_output_tokens = 131072,
    )
    assert _raw_max_output_tokens(isolated_providers_db, "with-override") == 131072

    _point_at(pre_pr_providers_db, isolated_providers_db)

    # a) the old migration sees a schema from the future and leaves it alone
    pre_pr_providers_db.get_connection().close()
    assert _columns(isolated_providers_db).count("max_output_tokens") == 1

    # b) SELECT * -> dict(row) works, and simply carries the extra key
    old_row = pre_pr_providers_db.get_provider("with-override")
    assert old_row is not None
    assert old_row["display_name"] == "Custom"
    assert old_row["models"] == ["vendor/model"]
    assert old_row["max_output_tokens"] == 131072
    assert pre_pr_providers_db.list_providers()[0]["id"] == "with-override"

    # c) the old INSERT, which does not name the column, still works
    pre_pr_providers_db.create_provider(
        id = "old-insert",
        provider_type = "custom",
        display_name = "Made By Old Code",
        base_url = "https://example.com/v1",
    )
    assert _raw_max_output_tokens(isolated_providers_db, "old-insert") is None

    # d) an old UPDATE cannot mention the column, so it must PRESERVE it
    assert pre_pr_providers_db.update_provider(
        id = "with-override", display_name = "Renamed By Old Code", models = ["vendor/other"]
    )
    assert _raw_max_output_tokens(isolated_providers_db, "with-override") == 131072

    assert pre_pr_providers_db.delete_provider("old-insert")

    # e) and the new code reads back what the old code wrote, override intact
    providers_db._schema_ready = False
    row = providers_db.get_provider("with-override")
    assert row["display_name"] == "Renamed By Old Code"
    assert row["models"] == ["vendor/other"]
    assert row["max_output_tokens"] == 131072


class _PreviousProviderResponse(BaseModel):
    """``models.providers.ProviderResponse`` as it stood at the baseline commit.

    Identical to today's model minus ``max_output_tokens``. It exists to prove the
    old response builder still constructs from a row carrying the new key -- pydantic
    ignores unknown keyword arguments only if they are never passed, so the real
    question is whether the old builder's explicit field list is still satisfiable.
    """

    id: str
    provider_type: str
    display_name: str
    base_url: str
    is_enabled: bool = True
    has_api_key: bool = False
    auth_kind: Literal["api_key", "chatgpt_oauth"] = "api_key"
    auth_status: Literal["disconnected", "connected", "reauthorization_required"] = "disconnected"
    models: list[str] = Field(default_factory = list)
    available_models: list[str] = Field(default_factory = list)
    created_at: str
    updated_at: str


def _previous_provider_response(row: dict) -> _PreviousProviderResponse:
    """``routes.providers._provider_response`` as it stood at the baseline commit.

    Transcribed with only the response class swapped and the ``openai_codex`` branch
    dropped (it is unreachable for the rows under test and would need the OAuth
    module). Everything the old builder indexed off the row is indexed here.
    """
    return _PreviousProviderResponse(
        id = row["id"],
        provider_type = row["provider_type"],
        display_name = row["display_name"],
        base_url = row["base_url"],
        is_enabled = bool(row["is_enabled"]),
        has_api_key = credential_secrets.has_secret(
            credential_secrets.PROVIDER_API_KEY_KIND, row["id"]
        ),
        auth_kind = "api_key",
        auth_status = (
            "connected"
            if credential_secrets.has_secret(credential_secrets.PROVIDER_API_KEY_KIND, row["id"])
            else "disconnected"
        ),
        models = row.get("models") or [],
        available_models = row.get("available_models") or [],
        created_at = row["created_at"],
        updated_at = row["updated_at"],
    )


def test_the_previous_response_builder_still_builds_from_a_migrated_row(
    provider_routes: Path, pre_pr_providers_db
):
    """A downgraded frontend gets a response with no ``max_output_tokens`` key at all."""
    providers_db.create_provider(
        id = "with-override",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        max_output_tokens = MAX_JSON_SAFE_INTEGER,
    )
    _point_at(pre_pr_providers_db, provider_routes)

    row = pre_pr_providers_db.get_provider("with-override")
    response = _previous_provider_response(row)

    assert response.id == "with-override"
    assert response.display_name == "Custom"
    assert response.has_api_key is False
    assert "max_output_tokens" not in response.model_dump()


@pytest.mark.parametrize("value", [None, 64, 131072, MAX_JSON_SAFE_INTEGER])
def test_any_stored_override_survives_a_full_downgrade_upgrade_cycle(
    isolated_providers_db: Path, pre_pr_providers_db, value
):
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        max_output_tokens = value,
    )
    _point_at(pre_pr_providers_db, isolated_providers_db)
    pre_pr_providers_db.update_provider(id = "p1", is_enabled = False)
    pre_pr_providers_db.update_provider(id = "p1", display_name = "Round Tripped")

    providers_db._schema_ready = False
    row = providers_db.get_provider("p1")
    assert row["max_output_tokens"] == value
    assert row["display_name"] == "Round Tripped"
    assert bool(row["is_enabled"]) is False


def test_embedded_pre_pr_module_matches_the_baseline_commit():
    """Pin the embedded copy to the real blob, whenever git history is available."""
    repo_root = Path(__file__).resolve().parents[3]
    if not (repo_root / ".git").exists():
        pytest.skip("not a git checkout")
    try:
        blob = subprocess.run(
            ["git", "show", f"{_BASELINE_COMMIT}:studio/backend/storage/providers_db.py"],
            cwd = repo_root,
            capture_output = True,
            timeout = 60,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git unavailable")
    if blob.returncode != 0:
        pytest.skip(f"{_BASELINE_COMMIT} not reachable from this checkout")

    # Compared as text with newlines normalised: a Windows checkout with
    # core.autocrlf=true hands back CRLF, which says nothing about the source.
    expected = blob.stdout.decode("utf-8").replace("\r\n", "\n")
    assert _PRE_PR_PROVIDERS_DB_SOURCE.replace("\r\n", "\n") == expected


# ── 3. Validation boundaries ──────────────────────────────────────

ACCEPTED_VALUES = [64, 65, 4096, 32768, 384000, 1_048_576, MAX_JSON_SAFE_INTEGER, None]

REJECTED_VALUES = [
    63,
    0,
    -1,
    -64,
    MAX_JSON_SAFE_INTEGER + 1,  # 2**53
    2**63 - 1,
    2**63,  # would overflow a SQLite INTEGER; must never reach the driver
    2**64,
    "4096",
    "",
    4096.5,
    4096.0,  # strict mode takes no float, not even an integral one
    True,  # bool is an int subclass in Python; strict mode must still refuse it
    False,
    float("inf"),
    float("-inf"),
    float("nan"),
    1e309,  # parses to inf
    [4096],
    {"value": 4096},
]


@pytest.mark.parametrize("model", [ProviderCreate, ProviderUpdate], ids = ["create", "update"])
@pytest.mark.parametrize("value", ACCEPTED_VALUES, ids = repr)
def test_accepted_values_validate(model, value):
    kwargs = {"max_output_tokens": value}
    if model is ProviderCreate:
        kwargs |= {"provider_type": "custom", "display_name": "Custom"}
    payload = model(**kwargs)
    assert payload.max_output_tokens == value
    assert type(payload.max_output_tokens) is type(value)
    assert "max_output_tokens" in payload.model_fields_set


@pytest.mark.parametrize("model", [ProviderCreate, ProviderUpdate], ids = ["create", "update"])
@pytest.mark.parametrize("value", REJECTED_VALUES, ids = repr)
def test_rejected_values_do_not_validate(model, value):
    kwargs = {"max_output_tokens": value}
    if model is ProviderCreate:
        kwargs |= {"provider_type": "custom", "display_name": "Custom"}
    with pytest.raises(ValidationError):
        model(**kwargs)


@pytest.mark.parametrize(
    ("literal", "accepted"),
    [
        ("64", True),
        ("63", False),
        ("32768", True),
        ("384000", True),
        ("9007199254740991", True),
        ("9007199254740992", False),
        ("9223372036854775808", False),
        ("null", True),
        ("0", False),
        ("-1", False),
        ('"4096"', False),
        ("4096.5", False),
        ("4096.0", False),
        ("true", False),
        ("false", False),
        ("1e309", False),
    ],
)
def test_the_json_body_path_agrees_with_the_python_path(literal: str, accepted: bool):
    """What an HTTP request actually carries: a JSON body, not Python objects.

    Pydantic runs a different validator for JSON input, and lax/strict behaviour has
    historically differed between the two. ``true`` in particular is the JSON spelling
    of the bool-is-an-int trap.
    """
    body = f'{{"provider_type": "custom", "display_name": "C", "max_output_tokens": {literal}}}'
    if accepted:
        payload = ProviderCreate.model_validate_json(body)
        assert "max_output_tokens" in payload.model_fields_set
        assert payload.max_output_tokens is None or isinstance(payload.max_output_tokens, int)
        assert not isinstance(payload.max_output_tokens, bool)
    else:
        with pytest.raises(ValidationError):
            ProviderCreate.model_validate_json(body)


@pytest.mark.parametrize("model", [ProviderCreate, ProviderUpdate], ids = ["create", "update"])
def test_omitted_and_explicit_null_are_distinguishable(model):
    """The whole contract rests on ``model_fields_set``, so pin it in both directions."""
    base = {"provider_type": "custom", "display_name": "C"} if model is ProviderCreate else {}

    omitted = model.model_validate(dict(base))
    assert omitted.max_output_tokens is None
    assert "max_output_tokens" not in omitted.model_fields_set

    explicit = model.model_validate(base | {"max_output_tokens": None})
    assert explicit.max_output_tokens is None
    assert "max_output_tokens" in explicit.model_fields_set

    # And through JSON, which is the path a real request takes.
    import json as _json

    omitted_json = model.model_validate_json(_json.dumps(base))
    assert "max_output_tokens" not in omitted_json.model_fields_set
    explicit_json = model.model_validate_json(_json.dumps(base | {"max_output_tokens": None}))
    assert "max_output_tokens" in explicit_json.model_fields_set


def test_a_value_too_large_for_sqlite_is_refused_by_the_schema_not_the_driver():
    """``le`` sits below the 64-bit ceiling, so the driver never sees an overflow.

    The second half pins WHY that matters: handed a value above 2**63-1, sqlite3
    raises rather than truncating, so an unbounded field would have turned a bad
    request into a 500 instead of a 422.
    """
    assert MAX_JSON_SAFE_INTEGER < 2**63 - 1
    with pytest.raises(ValidationError):
        ProviderCreate(provider_type = "custom", display_name = "C", max_output_tokens = 2**63)

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (v INTEGER)")
        with pytest.raises(OverflowError):
            conn.execute("INSERT INTO t VALUES (?)", (2**63,))
    finally:
        conn.close()


# ── 4. Contract semantics per provider type ───────────────────────


def _create_kwargs(provider_type: str) -> dict:
    """A payload that clears every OTHER validation gate for *provider_type*.

    The ChatGPT-subscription entry refuses an explicit base URL and demands a subset
    of its curated models, so a one-size payload would fail there for reasons that
    have nothing to do with this feature.
    """
    info = get_provider_info(provider_type)
    assert info is not None
    kwargs = {"provider_type": provider_type, "display_name": provider_type}
    if info.get("auth_kind") == "chatgpt_oauth":
        kwargs["models"] = list(info["default_models"])[:1]
    else:
        kwargs["base_url"] = info["base_url"] or "https://example.com/v1"
    return kwargs


def _run(coro):
    return asyncio.run(coro)


def _create(payload: ProviderCreate):
    return _run(
        providers_route.create_provider_config(payload, credential = CREDENTIAL, via_api_key = False)
    )


def _update(provider_id: str, payload: ProviderUpdate):
    return _run(
        providers_route.update_provider_config(
            provider_id, payload, credential = CREDENTIAL, via_api_key = False
        )
    )


@pytest.mark.parametrize("provider_type", NON_CUSTOM_PROVIDER_TYPES)
def test_non_custom_create_accepts_an_omitted_override(provider_routes: Path, provider_type: str):
    created = _create(ProviderCreate(**_create_kwargs(provider_type)))
    assert created.max_output_tokens is None
    assert _raw_max_output_tokens(provider_routes, created.id) is None


@pytest.mark.parametrize("provider_type", NON_CUSTOM_PROVIDER_TYPES)
def test_non_custom_create_accepts_an_explicit_null_override(
    provider_routes: Path, provider_type: str
):
    """The dialog sends ``max_output_tokens: null`` for anything it RENDERS as Custom.

    ``resolveUiProviderTypeFromConfig`` reports "custom" for rows STORED as another
    type once they carry a custom name or base URL, and a blank field serialises as
    null rather than as an omission. Refusing that null turned an unrelated edit of
    such a connection into a 400 about a field the user never touched. Clearing an
    override that cannot exist is a no-op, so nothing is being let through here.
    """
    payload = ProviderCreate(**_create_kwargs(provider_type), max_output_tokens = None)
    assert "max_output_tokens" in payload.model_fields_set

    created = _create(payload)
    assert created.max_output_tokens is None
    assert _raw_max_output_tokens(provider_routes, created.id) is None


@pytest.mark.parametrize("provider_type", NON_CUSTOM_PROVIDER_TYPES)
@pytest.mark.parametrize("value", [64, 65536, MAX_JSON_SAFE_INTEGER])
def test_non_custom_create_rejects_a_non_null_override(
    provider_routes: Path, provider_type: str, value: int
):
    with pytest.raises(HTTPException) as error:
        _create(ProviderCreate(**_create_kwargs(provider_type), max_output_tokens = value))
    assert error.value.status_code == 400
    assert "generic Custom" in error.value.detail
    # Rejected before anything is written.
    assert providers_db.list_providers() == []


@pytest.mark.parametrize("provider_type", NON_CUSTOM_PROVIDER_TYPES)
def test_non_custom_update_accepts_an_explicit_null_override_as_a_no_op(
    provider_routes: Path, provider_type: str
):
    providers_db.create_provider(
        id = "p1",
        provider_type = provider_type,
        display_name = "Existing",
        base_url = "https://example.com/v1",
        models = ["vendor/model"],
    )
    before = providers_db.get_provider("p1")

    updated = _update("p1", ProviderUpdate(max_output_tokens = None))

    assert updated.max_output_tokens is None
    assert _raw_max_output_tokens(provider_routes, "p1") is None
    after = providers_db.get_provider("p1")
    for field in ("display_name", "base_url", "is_enabled", "models", "available_models"):
        assert after[field] == before[field], field


@pytest.mark.parametrize("provider_type", NON_CUSTOM_PROVIDER_TYPES)
def test_non_custom_update_rejects_a_non_null_override(provider_routes: Path, provider_type: str):
    providers_db.create_provider(
        id = "p1",
        provider_type = provider_type,
        display_name = "Existing",
        base_url = "https://example.com/v1",
    )
    with pytest.raises(HTTPException) as error:
        _update("p1", ProviderUpdate(max_output_tokens = 65536))
    assert error.value.status_code == 400
    assert "generic Custom" in error.value.detail
    assert _raw_max_output_tokens(provider_routes, "p1") is None
    assert providers_db.get_provider("p1")["display_name"] == "Existing"


@pytest.mark.parametrize("provider_type", NON_CUSTOM_PROVIDER_TYPES)
def test_non_custom_update_rejects_a_non_null_override_before_other_metadata_lands(
    provider_routes: Path, provider_type: str
):
    """The refusal must precede the write, or a rejected request still renames the row."""
    providers_db.create_provider(
        id = "p1",
        provider_type = provider_type,
        display_name = "Existing",
        base_url = "https://example.com/v1",
    )
    with pytest.raises(HTTPException):
        _update(
            "p1",
            ProviderUpdate(display_name = "Must Not Persist", max_output_tokens = 65536),
        )
    assert providers_db.get_provider("p1")["display_name"] == "Existing"


@pytest.mark.parametrize("provider_type", ["custom", *NON_CUSTOM_PROVIDER_TYPES])
@pytest.mark.parametrize("field_was_set", [True, False])
@pytest.mark.parametrize("value", [None, 64, 65536, MAX_JSON_SAFE_INTEGER])
def test_the_contract_predicate_directly(provider_type: str, field_was_set: bool, value):
    """The whole truth table of ``_validate_max_output_tokens_contract``.

    Called with all three arguments on purpose: ``value`` carries a default, so a
    future two-argument call would silently validate nothing, and this pins the
    intended three-argument shape as the one the routes use.
    """
    should_raise = field_was_set and value is not None and provider_type != "custom"
    if should_raise:
        with pytest.raises(HTTPException) as error:
            providers_route._validate_max_output_tokens_contract(
                provider_type, field_was_set, value
            )
        assert error.value.status_code == 400
    else:
        assert (
            providers_route._validate_max_output_tokens_contract(
                provider_type, field_was_set, value
            )
            is None
        )


def test_custom_create_set_update_preserve_and_clear(provider_routes: Path):
    """The full lifecycle for the one type that may carry an override, checked in SQLite."""
    created = _create(
        ProviderCreate(
            provider_type = "custom",
            display_name = "Custom",
            base_url = "https://example.com/v1",
            models = ["vendor/model"],
            max_output_tokens = 131072,
        )
    )
    assert created.max_output_tokens == 131072
    assert _raw_max_output_tokens(provider_routes, created.id) == 131072

    changed = _update(created.id, ProviderUpdate(max_output_tokens = 65536))
    assert changed.max_output_tokens == 65536
    assert _raw_max_output_tokens(provider_routes, created.id) == 65536

    # An unrelated edit must not disturb it: the key is absent from model_fields_set,
    # so the storage layer is never handed the column at all.
    renamed = _update(created.id, ProviderUpdate(display_name = "Renamed"))
    assert renamed.display_name == "Renamed"
    assert renamed.max_output_tokens == 65536
    assert _raw_max_output_tokens(provider_routes, created.id) == 65536

    for payload in (
        ProviderUpdate(models = ["vendor/other"]),
        ProviderUpdate(is_enabled = False),
        ProviderUpdate(available_models = ["vendor/other", "vendor/third"]),
        ProviderUpdate(base_url = "https://example.com/v1"),
    ):
        assert _update(created.id, payload).max_output_tokens == 65536
        assert _raw_max_output_tokens(provider_routes, created.id) == 65536

    cleared = _update(created.id, ProviderUpdate(max_output_tokens = None))
    assert cleared.max_output_tokens is None
    assert _raw_max_output_tokens(provider_routes, created.id) is None

    # And it can be set again after being cleared.
    assert _update(created.id, ProviderUpdate(max_output_tokens = 4096)).max_output_tokens == 4096
    assert _raw_max_output_tokens(provider_routes, created.id) == 4096


def test_custom_create_without_an_override_stores_null(provider_routes: Path):
    created = _create(
        ProviderCreate(
            provider_type = "custom",
            display_name = "Custom",
            base_url = "https://example.com/v1",
        )
    )
    assert created.max_output_tokens is None
    assert _raw_max_output_tokens(provider_routes, created.id) is None


def test_custom_create_with_an_explicit_null_stores_null(provider_routes: Path):
    created = _create(
        ProviderCreate(
            provider_type = "custom",
            display_name = "Custom",
            base_url = "https://example.com/v1",
            max_output_tokens = None,
        )
    )
    assert created.max_output_tokens is None
    assert _raw_max_output_tokens(provider_routes, created.id) is None


def test_an_override_only_update_is_recognised_as_a_metadata_request(provider_routes: Path):
    """``max_output_tokens`` alone must not fall through to "No fields to update"."""
    created = _create(
        ProviderCreate(
            provider_type = "custom",
            display_name = "Custom",
            base_url = "https://example.com/v1",
        )
    )
    updated = _update(created.id, ProviderUpdate(max_output_tokens = 8192))
    assert updated.max_output_tokens == 8192

    with pytest.raises(HTTPException) as error:
        _update(created.id, ProviderUpdate())
    assert error.value.status_code == 400
    assert error.value.detail == "No fields to update"


def test_the_override_is_listed_and_fetched_back(provider_routes: Path):
    created = _create(
        ProviderCreate(
            provider_type = "custom",
            display_name = "Custom",
            base_url = "https://example.com/v1",
            max_output_tokens = 262144,
        )
    )
    listed = _run(providers_route.list_provider_configs(_current_subject = "alice"))
    assert [(p.id, p.max_output_tokens) for p in listed] == [(created.id, 262144)]


def test_an_unknown_provider_type_is_still_rejected_first(provider_routes: Path):
    """The override check must not run before the type is known to exist."""
    with pytest.raises(HTTPException) as error:
        _create(
            ProviderCreate(
                provider_type = "not-a-provider",
                display_name = "X",
                max_output_tokens = 4096,
            )
        )
    assert error.value.status_code == 400
    assert "Unknown provider type" in error.value.detail


def test_updating_a_missing_provider_is_a_404_not_an_override_error(provider_routes: Path):
    with pytest.raises(HTTPException) as error:
        _update("does-not-exist", ProviderUpdate(max_output_tokens = 4096))
    assert error.value.status_code == 404


# ── 5. Round-trip exactness ───────────────────────────────────────


@pytest.mark.parametrize(
    "value", [64, 4096, 32768, 384000, 2**31 - 1, 2**31, 2**32, MAX_JSON_SAFE_INTEGER]
)
def test_values_round_trip_through_sqlite_exactly(isolated_providers_db: Path, value: int):
    """A SQLite INTEGER is up to 8 bytes, so 2**53-1 must come back identical.

    Asserted on type as well as value: a float round trip would still compare equal
    at 2**53-1 while having silently changed what the column holds.
    """
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        max_output_tokens = value,
    )
    raw = _raw_max_output_tokens(isolated_providers_db, "p1")
    assert raw == value
    assert type(raw) is int

    stored = providers_db.get_provider("p1")["max_output_tokens"]
    assert stored == value
    assert type(stored) is int

    assert providers_db.update_provider(id = "p1", max_output_tokens = value)
    assert _raw_max_output_tokens(isolated_providers_db, "p1") == value

    conn = sqlite3.connect(str(isolated_providers_db))
    try:
        typeof = conn.execute(
            "SELECT typeof(max_output_tokens) FROM llm_providers WHERE id = 'p1'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert typeof == "integer"


def test_the_largest_accepted_value_round_trips_through_the_route(provider_routes: Path):
    created = _create(
        ProviderCreate(
            provider_type = "custom",
            display_name = "Custom",
            base_url = "https://example.com/v1",
            max_output_tokens = MAX_JSON_SAFE_INTEGER,
        )
    )
    assert created.max_output_tokens == MAX_JSON_SAFE_INTEGER
    assert _raw_max_output_tokens(provider_routes, created.id) == MAX_JSON_SAFE_INTEGER
    # And through the JSON the response is actually serialised as.
    assert created.model_dump_json().count(str(MAX_JSON_SAFE_INTEGER)) == 1


# ── 6. Rollback on a failed credential write ──────────────────────


def _fail_credential_writes(monkeypatch, providers_route_module):
    monkeypatch.setattr(
        providers_route_module,
        "resolve_provider_api_key_or_400",
        lambda _provider_id, _envelope, **_kwargs: "sk-replacement",
    )

    def fail_save(_provider_id: str, _api_key: str):
        raise RuntimeError("simulated credential write failure")

    monkeypatch.setattr(credential_secrets, "save_provider_api_key", fail_save)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (65536, 131072),  # a changed override is rolled back to the old one
        (None, 131072),  # a CLEARED override is restored, not left cleared
    ],
    ids = ["changed", "cleared"],
)
def test_a_failed_credential_write_restores_the_previous_override(
    provider_routes: Path, monkeypatch, requested, expected
):
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Original",
        base_url = "https://example.com/v1",
        max_output_tokens = 131072,
    )
    _fail_credential_writes(monkeypatch, providers_route)

    with pytest.raises(RuntimeError, match = "credential write failure"):
        _update(
            "p1",
            ProviderUpdate(
                display_name = "Must Not Persist",
                max_output_tokens = requested,
                encrypted_api_key = "envelope",
            ),
        )

    assert _raw_max_output_tokens(provider_routes, "p1") == expected
    assert providers_db.get_provider("p1")["display_name"] == "Original"


def test_a_failed_credential_write_preserves_an_override_the_request_never_mentioned(
    provider_routes: Path, monkeypatch
):
    """The rollback restores the column unconditionally, so it must restore the same value."""
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Original",
        base_url = "https://example.com/v1",
        max_output_tokens = 131072,
    )
    _fail_credential_writes(monkeypatch, providers_route)

    with pytest.raises(RuntimeError, match = "credential write failure"):
        _update(
            "p1",
            ProviderUpdate(display_name = "Must Not Persist", encrypted_api_key = "envelope"),
        )

    assert _raw_max_output_tokens(provider_routes, "p1") == 131072
    assert providers_db.get_provider("p1")["display_name"] == "Original"


def test_a_failed_credential_write_restores_a_null_override(provider_routes: Path, monkeypatch):
    """The mirror case: a row with no override must not acquire one from a rollback."""
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Original",
        base_url = "https://example.com/v1",
    )
    _fail_credential_writes(monkeypatch, providers_route)

    with pytest.raises(RuntimeError, match = "credential write failure"):
        _update(
            "p1",
            ProviderUpdate(max_output_tokens = 65536, encrypted_api_key = "envelope"),
        )

    assert _raw_max_output_tokens(provider_routes, "p1") is None


def test_a_failed_key_clear_also_restores_the_override(provider_routes: Path, monkeypatch):
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Original",
        base_url = "https://example.com/v1",
        max_output_tokens = 131072,
    )
    credential_secrets.save_provider_api_key("p1", "sk-original")

    def fail_delete(_provider_id: str):
        raise RuntimeError("simulated credential delete failure")

    monkeypatch.setattr(credential_secrets, "delete_provider_api_key", fail_delete)

    with pytest.raises(RuntimeError, match = "credential delete failure"):
        _update("p1", ProviderUpdate(max_output_tokens = 4096, clear_api_key = True))

    assert _raw_max_output_tokens(provider_routes, "p1") == 131072


def test_a_failed_credential_write_on_create_leaves_no_row_behind(
    provider_routes: Path, monkeypatch
):
    monkeypatch.setattr(
        providers_route,
        "resolve_provider_api_key_or_400",
        lambda _provider_id, _envelope, **_kwargs: "sk-new",
    )

    def fail_save(_provider_id: str, _api_key: str):
        raise RuntimeError("simulated credential write failure")

    monkeypatch.setattr(credential_secrets, "save_provider_api_key", fail_save)

    with pytest.raises(RuntimeError, match = "credential write failure"):
        _create(
            ProviderCreate(
                provider_type = "custom",
                display_name = "Custom",
                base_url = "https://example.com/v1",
                max_output_tokens = 131072,
                encrypted_api_key = "envelope",
            )
        )
    assert providers_db.list_providers() == []


# ── 7. Portability floor ──────────────────────────────────────────


def test_the_sqlite_feature_floor_is_met():
    """The migration needs only ALTER TABLE ADD COLUMN and PRAGMA table_info.

    ADD COLUMN landed in SQLite 3.2.0 (2005) and ``PRAGMA table_info`` predates it,
    so every SQLite bundled with a supported CPython on Windows, macOS and Linux
    clears the bar by two decades. Asserted rather than assumed, and asserted by
    RUNNING both statements, since a distribution could in principle ship a build
    with SQLITE_OMIT_ALTERTABLE.
    """
    assert sqlite3.sqlite_version_info >= (3, 2, 0), sqlite3.sqlite_version

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (a TEXT)")
        conn.execute("ALTER TABLE t ADD COLUMN b INTEGER")
        cols = {row[1]: row for row in conn.execute("PRAGMA table_info(t)").fetchall()}
        assert set(cols) == {"a", "b"}
        assert cols["b"][2] == "INTEGER"
        assert cols["b"][3] == 0  # nullable
        assert cols["b"][4] is None  # no default
        with pytest.raises(sqlite3.OperationalError, match = "duplicate column"):
            conn.execute("ALTER TABLE t ADD COLUMN b INTEGER")
    finally:
        conn.close()


def test_the_migration_touches_no_platform_specific_machinery():
    """A grep-shaped guard: the storage module stays free of OS-specific constructs.

    The feature is a nullable INTEGER column and a Pydantic bound. Nothing about it
    should ever need a path separator, a lock primitive, a subprocess or a platform
    branch -- so if one appears here, it arrived by accident.
    """
    source = Path(providers_db.__file__).read_text(encoding = "utf-8")
    for needle in (
        "fcntl",
        "msvcrt",
        "flock",
        "os.path",
        "subprocess",
        "platform.system",
        "sys.platform",
        "os.name",
        "os.symlink",
        "\\\\",
    ):
        assert needle not in source, f"{needle!r} appeared in providers_db.py"
    # Paths arrive as pathlib objects from utils.paths and are handed to sqlite3 as
    # str(), which is correct on every platform including a Windows drive letter.
    assert "sqlite3.connect(str(db_path))" in source


def test_the_schema_survives_a_reopen_from_a_second_connection(isolated_providers_db: Path):
    """WAL plus a per-call connection: a committed row must be visible to the next open.

    The storage module opens and closes a connection per function, so every test above
    is already exercising this -- but pin it explicitly, since WAL behaviour is the one
    part of the stack that genuinely differs across filesystems.
    """
    providers_db.create_provider(
        id = "p1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        max_output_tokens = 131072,
    )
    threads_saw = []

    def read():
        threads_saw.append(providers_db.get_provider("p1")["max_output_tokens"])

    workers = [threading.Thread(target = read) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert threads_saw == [131072] * 4
