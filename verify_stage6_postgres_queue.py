"""
Stage 6.6D — Live PostgreSQL Integration Verification for Stage 6.6B Queue Queries.

Directly tests `ui/queue_service.py` against a live PostgreSQL test database configured
via `TEST_POSTGRES_URL` (strictly requiring `current_database() == 'pdf_ai_assistant_test'`):
1. `get_queue_overview_for_user()` (SQL GROUP BY status aggregation + active job list).
2. `list_user_documents_with_status()` (SQL ROW_NUMBER window ranking + active prioritization).
3. `list_document_jobs()` (single-query tenant JOIN, SQL filtering, LIMIT/OFFSET pagination).
4. `cancel_active_jobs_for_document()` (strict tenant + document scoping).

Never mocks SQLAlchemy engines/sessions or falls back to SQLite.
"""

from __future__ import annotations

import os
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from unittest import mock

from sqlalchemy import delete, event, func, inspect, select, text

from auth.service import AuthenticatedUser
import db.config as db_config
from db.models import Document, ProcessingJob, User
from db.repositories import OwnershipViolationError, create_document
import ui.queue_service as queue_service

EXPECTED_TEST_DB_NAME = "pdf_ai_assistant_test"


def _require_live_test_postgres_url() -> str:
    raw = (os.getenv("TEST_POSTGRES_URL") or "").strip()
    if not raw:
        raise RuntimeError(
            "TEST_POSTGRES_URL environment variable is required for Stage 6.6D live PostgreSQL verification."
        )
    normalized = db_config.normalize_database_url(raw)
    if not normalized.startswith("postgresql"):
        raise RuntimeError("TEST_POSTGRES_URL must point to a PostgreSQL database.")
    return normalized


class Stage6PostgresQueueIntegrationTests(unittest.TestCase):
    pg_url: str = ""
    pg_version: str = ""
    pg_db_name: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pg_url = _require_live_test_postgres_url()
        db_config.reset_db_engine()
        engine = db_config.get_engine(cls.pg_url)

        with engine.connect() as conn:
            row = conn.execute(text("SELECT current_database(), version()")).fetchone()
            assert row is not None
            cls.pg_db_name = str(row[0])
            cls.pg_version = str(row[1])
            if cls.pg_db_name != EXPECTED_TEST_DB_NAME:
                db_config.reset_db_engine()
                raise RuntimeError(
                    f"Refusing to run against database {cls.pg_db_name!r}; expected {EXPECTED_TEST_DB_NAME!r}."
                )

        insp = inspect(engine)
        existing_tables = set(insp.get_table_names())
        required_tables = {"users", "documents", "processing_jobs", "alembic_version"}
        missing_tables = required_tables - existing_tables
        if missing_tables:
            db_config.reset_db_engine()
            raise RuntimeError(
                f"Expected migrated tables missing in {EXPECTED_TEST_DB_NAME}: {sorted(missing_tables)}."
            )

        job_cols = {col["name"] for col in insp.get_columns("processing_jobs")}
        required_job_cols = {
            "stage",
            "attempt_count",
            "max_attempts",
            "next_run_at",
            "worker_id",
            "locked_at",
            "lease_expires_at",
            "last_heartbeat_at",
            "cancel_requested_at",
            "error_code",
            "options_json",
            "updated_at",
        }
        missing_cols = required_job_cols - job_cols
        if missing_cols:
            db_config.reset_db_engine()
            raise RuntimeError(
                f"processing_jobs is missing Stage 6.2 columns: {sorted(missing_cols)}."
            )

        job_indexes = {idx["name"] for idx in insp.get_indexes("processing_jobs")}
        if "uq_processing_jobs_active_doc_type" not in job_indexes:
            db_config.reset_db_engine()
            raise RuntimeError("Missing expected index uq_processing_jobs_active_doc_type on processing_jobs.")

        print(f"[PG_VERIFIED] database={cls.pg_db_name} version={cls.pg_version}")

    @classmethod
    def tearDownClass(cls) -> None:
        db_config.reset_db_engine()

    def setUp(self) -> None:
        self._created_user_ids: list[uuid.UUID] = []
        self._active_user: AuthenticatedUser | None = None

    def tearDown(self) -> None:
        if self._created_user_ids:
            try:
                engine = db_config.get_engine(self.pg_url)
                with engine.begin() as conn:
                    conn.execute(
                        delete(ProcessingJob).where(ProcessingJob.user_id.in_(self._created_user_ids))
                    )
                    conn.execute(
                        delete(Document).where(Document.user_id.in_(self._created_user_ids))
                    )
                    conn.execute(
                        delete(User).where(User.id.in_(self._created_user_ids))
                    )
                with engine.connect() as conn:
                    rem = conn.execute(
                        select(func.count(User.id)).where(User.id.in_(self._created_user_ids))
                    ).scalar_one()
                    self.assertEqual(int(rem or 0), 0)
            finally:
                self._created_user_ids.clear()
        db_config.reset_db_engine()

    def _create_isolated_user(self, label: str) -> AuthenticatedUser:
        uid = uuid.uuid4()
        tag = uuid.uuid4().hex[:10]
        email = f"stage6_6d_{label}_{tag}@example.test"
        subject = f"auth0|stage6-6d-{label}-{tag}"
        with db_config.get_db_session(self.pg_url) as session:
            session.add(
                User(
                    id=uid,
                    email=email,
                    password_hash=None,
                    auth_provider="auth0",
                    external_subject=subject,
                    full_name=f"Stage6 6D {label}",
                    role="user",
                    plan_tier="free",
                    is_active=True,
                    email_verified=True,
                )
            )
        self._created_user_ids.append(uid)
        return AuthenticatedUser(
            id=uid,
            email=email,
            full_name=f"Stage6 6D {label}",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject=subject,
        )

    def _pg_context(self):
        return (
            mock.patch.dict(
                os.environ,
                {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self.pg_url},
                clear=False,
            ),
            mock.patch(
                "auth.service.require_authenticated_user",
                side_effect=lambda: self._active_user,
            ),
        )

    def test_01_empty_results_for_new_tenant_on_live_postgresql(self) -> None:
        alice = self._create_isolated_user("empty")
        self._active_user = alice
        p_env, p_auth = self._pg_context()

        with p_env, p_auth:
            overview = queue_service.get_queue_overview_for_user()
            self.assertTrue(overview["enabled"])
            self.assertEqual(overview["queued"], 0)
            self.assertEqual(overview["running"], 0)
            self.assertEqual(overview["retry_scheduled"], 0)
            self.assertEqual(overview["completed"], 0)
            self.assertEqual(overview["failed"], 0)
            self.assertEqual(overview["cancelled"], 0)
            self.assertEqual(overview["active_total"], 0)
            self.assertFalse(overview["has_active"])
            self.assertEqual(overview["active_jobs"], [])

            self.assertEqual(queue_service.list_user_documents_with_status(), [])
            self.assertEqual(queue_service.list_document_jobs(), [])

    def test_02_group_by_large_history_row_number_active_priority_and_no_n_plus_1(self) -> None:
        alice = self._create_isolated_user("alice_bulk")
        bob = self._create_isolated_user("bob_noise")
        base_time = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
        alice_docs: list[uuid.UUID] = []

        with db_config.get_db_session(self.pg_url) as session:
            # 5 completed docs + 1 pending doc for Alice
            for idx in range(6):
                did = uuid.uuid4()
                alice_docs.append(did)
                create_document(
                    session,
                    user_id=alice.id,
                    document_id=did,
                    original_filename=f"pg_bulk_{idx:02d}.pdf",
                    pdf_storage_key=f"tenants/{alice.id.hex}/{did.hex}/{did.hex}_pg_bulk_{idx:02d}.pdf",
                    file_size_bytes=1024 + idx,
                    sha256_hash=f"{idx:02x}" * 32,
                    total_pages=10,
                    status="pending" if idx == 0 else "completed",
                )

            pending_doc_id = alice_docs[0]
            oldest_completed_id = alice_docs[1]

            # Active jobs created BEFORE 520 newer terminal jobs (must not be hidden by old caps)
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=alice.id,
                    document_id=oldest_completed_id,
                    job_type="summarize",
                    status="queued",
                    stage="queued",
                    total_units=8,
                    completed_units=0,
                    attempt_count=0,
                    max_attempts=3,
                    next_run_at=base_time,
                    options_json={"force_refresh": False},
                    created_at=base_time,
                    updated_at=base_time,
                )
            )
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=alice.id,
                    document_id=pending_doc_id,
                    job_type="ocr_index",
                    status="running",
                    stage="ocr",
                    total_units=10,
                    completed_units=3,
                    attempt_count=1,
                    max_attempts=3,
                    worker_id="pg-live-w1",
                    locked_at=base_time + timedelta(seconds=1),
                    lease_expires_at=base_time + timedelta(minutes=5),
                    last_heartbeat_at=base_time + timedelta(seconds=1),
                    options_json={},
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                )
            )

            # Seed 520 newer terminal jobs for Alice: 240 completed, 160 failed, 120 cancelled
            terminal_rows: list[ProcessingJob] = []
            for j in range(520):
                ts = base_time + timedelta(minutes=10 + j)
                target_did = alice_docs[1 + (j % 5)]
                if j < 240:
                    st_name = "completed"
                    j_type = "ocr_index" if j % 2 == 0 else "summarize"
                elif j < 400:
                    st_name = "failed"
                    j_type = "summarize"
                else:
                    st_name = "cancelled"
                    j_type = "ocr_index"
                terminal_rows.append(
                    ProcessingJob(
                        id=uuid.uuid4(),
                        user_id=alice.id,
                        document_id=target_did,
                        job_type=j_type,
                        status=st_name,
                        stage=st_name,
                        total_units=10,
                        completed_units=10 if st_name == "completed" else 2,
                        attempt_count=1,
                        max_attempts=3,
                        options_json={},
                        created_at=ts,
                        completed_at=ts,
                        updated_at=ts,
                    )
                )
            session.add_all(terminal_rows)

            # Ensure oldest_completed_id has an explicit newest completed ocr_index job
            final_ts = base_time + timedelta(days=2)
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=alice.id,
                    document_id=oldest_completed_id,
                    job_type="ocr_index",
                    status="completed",
                    stage="completed",
                    total_units=10,
                    completed_units=10,
                    attempt_count=1,
                    max_attempts=3,
                    options_json={},
                    created_at=final_ts,
                    completed_at=final_ts,
                    updated_at=final_ts,
                )
            )

            # Cross-tenant noise for Bob (1 active + 12 completed) that Alice must never see
            bob_doc_id = uuid.uuid4()
            create_document(
                session,
                user_id=bob.id,
                document_id=bob_doc_id,
                original_filename="bob_pg_secret.pdf",
                pdf_storage_key=f"tenants/{bob.id.hex}/{bob_doc_id.hex}/{bob_doc_id.hex}_bob_pg_secret.pdf",
                file_size_bytes=512,
                sha256_hash="bb" * 32,
                total_pages=4,
                status="completed",
            )
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=bob.id,
                    document_id=bob_doc_id,
                    job_type="summarize",
                    status="queued",
                    stage="queued",
                    total_units=4,
                    completed_units=0,
                    attempt_count=0,
                    max_attempts=3,
                    next_run_at=final_ts,
                    options_json={},
                    created_at=final_ts,
                    updated_at=final_ts,
                )
            )
            for idx in range(12):
                session.add(
                    ProcessingJob(
                        id=uuid.uuid4(),
                        user_id=bob.id,
                        document_id=bob_doc_id,
                        job_type="ocr_index",
                        status="completed",
                        stage="completed",
                        total_units=4,
                        completed_units=4,
                        attempt_count=1,
                        max_attempts=3,
                        options_json={},
                        created_at=final_ts + timedelta(minutes=idx + 1),
                        completed_at=final_ts + timedelta(minutes=idx + 1),
                        updated_at=final_ts + timedelta(minutes=idx + 1),
                    )
                )

        engine = db_config.get_engine(self.pg_url)
        executed_sql: list[str] = []

        def _capture_sql(conn, cursor, statement, parameters, context, executemany):
            del conn, cursor, parameters, context, executemany
            executed_sql.append(statement)

        self._active_user = alice
        p_env, p_auth = self._pg_context()
        with p_env, p_auth:
            event.listen(engine, "before_cursor_execute", _capture_sql)
            try:
                executed_sql.clear()
                overview = queue_service.get_queue_overview_for_user(limit=50)
                overview_q_count = len(executed_sql)

                executed_sql.clear()
                all_docs = queue_service.list_user_documents_with_status(include_non_completed=True)
                docs_all_q_count = len(executed_sql)

                executed_sql.clear()
                completed_docs = queue_service.list_user_documents_with_status(include_non_completed=False)
                docs_completed_q_count = len(executed_sql)
            finally:
                event.remove(engine, "before_cursor_execute", _capture_sql)

            # Bounded constant SQL query count (zero N+1 queries)
            self.assertEqual(overview_q_count, 2)
            self.assertEqual(docs_all_q_count, 2)
            self.assertEqual(docs_completed_q_count, 2)

            # Exact Alice totals across 523 jobs (0 Bob leakage)
            self.assertTrue(overview["enabled"])
            self.assertEqual(overview["queued"], 1)
            self.assertEqual(overview["running"], 1)
            self.assertEqual(overview["retry_scheduled"], 0)
            self.assertEqual(overview["completed"], 241)
            self.assertEqual(overview["failed"], 160)
            self.assertEqual(overview["cancelled"], 120)
            self.assertEqual(overview["active_total"], 2)
            self.assertTrue(overview["has_active"])
            self.assertEqual(len(overview["active_jobs"]), 2)
            self.assertEqual(
                {j["document_id"] for j in overview["active_jobs"]},
                {pending_doc_id.hex, oldest_completed_id.hex},
            )
            self.assertNotIn("bob_pg_secret.pdf", [j.get("document_name") for j in overview["active_jobs"]])

            # Window function prioritization & document filtering
            self.assertEqual(len(all_docs), 6)
            self.assertEqual(len(completed_docs), 5)
            by_id = {d["document_id"]: d for d in all_docs}
            self.assertEqual(by_id[oldest_completed_id.hex]["summary_job"]["status"], "queued")
            self.assertEqual(by_id[oldest_completed_id.hex]["ocr_job"]["status"], "completed")
            self.assertEqual(by_id[pending_doc_id.hex]["ocr_job"]["status"], "running")

    def test_03_row_number_deterministic_tie_breaking_on_postgresql(self) -> None:
        alice = self._create_isolated_user("tiebreak")
        same_ts = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
        doc_id = uuid.uuid4()

        # Construct controlled UUIDs so tie-breaking order (id DESC vs active priority) is unambiguous
        id_term_low = uuid.UUID("00000000-0000-4000-8000-000000000001")
        id_term_high = uuid.UUID("ffffffff-ffff-4fff-bfff-ffffffffffff")
        id_active_low = uuid.UUID("00000000-0000-4000-8000-000000000002")
        id_term_higher = uuid.UUID("ffffffff-ffff-4fff-bfff-fffffffffffe")

        with db_config.get_db_session(self.pg_url) as session:
            create_document(
                session,
                user_id=alice.id,
                document_id=doc_id,
                original_filename="tiebreak.pdf",
                pdf_storage_key=f"tenants/{alice.id.hex}/{doc_id.hex}/{doc_id.hex}_tiebreak.pdf",
                file_size_bytes=256,
                sha256_hash="11" * 32,
                total_pages=2,
                status="completed",
            )
            # Two terminal summarize jobs at exact same created_at -> higher UUID must win
            session.add_all(
                [
                    ProcessingJob(
                        id=id_term_low,
                        user_id=alice.id,
                        document_id=doc_id,
                        job_type="summarize",
                        status="failed",
                        stage="failed",
                        total_units=2,
                        completed_units=1,
                        attempt_count=1,
                        max_attempts=3,
                        error_code="NETWORK_OR_TIMEOUT",
                        options_json={},
                        created_at=same_ts,
                        completed_at=same_ts,
                        updated_at=same_ts,
                    ),
                    ProcessingJob(
                        id=id_term_high,
                        user_id=alice.id,
                        document_id=doc_id,
                        job_type="summarize",
                        status="completed",
                        stage="completed",
                        total_units=2,
                        completed_units=2,
                        attempt_count=1,
                        max_attempts=3,
                        options_json={},
                        created_at=same_ts,
                        completed_at=same_ts,
                        updated_at=same_ts,
                    ),
                    # Active ocr_index with LOWER UUID vs terminal ocr_index with HIGHER UUID at same timestamp -> active must win
                    ProcessingJob(
                        id=id_active_low,
                        user_id=alice.id,
                        document_id=doc_id,
                        job_type="ocr_index",
                        status="retry_scheduled",
                        stage="retry_scheduled",
                        total_units=2,
                        completed_units=1,
                        attempt_count=1,
                        max_attempts=3,
                        next_run_at=same_ts + timedelta(seconds=30),
                        options_json={},
                        created_at=same_ts,
                        updated_at=same_ts,
                    ),
                    ProcessingJob(
                        id=id_term_higher,
                        user_id=alice.id,
                        document_id=doc_id,
                        job_type="ocr_index",
                        status="completed",
                        stage="completed",
                        total_units=2,
                        completed_units=2,
                        attempt_count=1,
                        max_attempts=3,
                        options_json={},
                        created_at=same_ts,
                        completed_at=same_ts,
                        updated_at=same_ts,
                    ),
                ]
            )

        self._active_user = alice
        p_env, p_auth = self._pg_context()
        with p_env, p_auth:
            docs = queue_service.list_user_documents_with_status()
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["summary_job"]["job_id"], id_term_high.hex)
            self.assertEqual(docs[0]["summary_job"]["status"], "completed")
            self.assertEqual(docs[0]["ocr_job"]["job_id"], id_active_low.hex)
            self.assertEqual(docs[0]["ocr_job"]["status"], "retry_scheduled")

    def test_04_list_document_jobs_sql_pagination_filters_and_isolation(self) -> None:
        alice = self._create_isolated_user("pag_alice")
        bob = self._create_isolated_user("pag_bob")
        doc1 = uuid.uuid4()
        doc2 = uuid.uuid4()
        bob_doc = uuid.uuid4()
        t0 = datetime(2026, 12, 20, 8, 0, 0, tzinfo=timezone.utc)

        with db_config.get_db_session(self.pg_url) as session:
            create_document(
                session,
                user_id=alice.id,
                document_id=doc1,
                original_filename="pag_doc1.pdf",
                pdf_storage_key=f"tenants/{alice.id.hex}/{doc1.hex}/{doc1.hex}_pag1.pdf",
                file_size_bytes=128,
                sha256_hash="22" * 32,
                total_pages=3,
                status="completed",
            )
            create_document(
                session,
                user_id=alice.id,
                document_id=doc2,
                original_filename="pag_doc2.pdf",
                pdf_storage_key=f"tenants/{alice.id.hex}/{doc2.hex}/{doc2.hex}_pag2.pdf",
                file_size_bytes=128,
                sha256_hash="33" * 32,
                total_pages=3,
                status="pending",
            )
            create_document(
                session,
                user_id=bob.id,
                document_id=bob_doc,
                original_filename="pag_bob.pdf",
                pdf_storage_key=f"tenants/{bob.id.hex}/{bob_doc.hex}/{bob_doc.hex}_bob.pdf",
                file_size_bytes=128,
                sha256_hash="44" * 32,
                total_pages=3,
                status="pending",
            )
            # 6 failed summarize jobs on doc1 + 1 active summarize job on doc1 + 1 active ocr on doc2
            for idx in range(6):
                session.add(
                    ProcessingJob(
                        id=uuid.uuid4(),
                        user_id=alice.id,
                        document_id=doc1,
                        job_type="summarize",
                        status="failed",
                        stage="failed",
                        total_units=3,
                        completed_units=1,
                        attempt_count=3,
                        max_attempts=3,
                        options_json={},
                        created_at=t0 + timedelta(minutes=idx),
                        completed_at=t0 + timedelta(minutes=idx),
                        updated_at=t0 + timedelta(minutes=idx),
                    )
                )
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=alice.id,
                    document_id=doc1,
                    job_type="summarize",
                    status="queued",
                    stage="queued",
                    total_units=3,
                    completed_units=0,
                    attempt_count=0,
                    max_attempts=3,
                    next_run_at=t0 + timedelta(minutes=10),
                    options_json={},
                    created_at=t0 + timedelta(minutes=10),
                    updated_at=t0 + timedelta(minutes=10),
                )
            )
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=alice.id,
                    document_id=doc2,
                    job_type="ocr_index",
                    status="queued",
                    stage="queued",
                    total_units=3,
                    completed_units=0,
                    attempt_count=0,
                    max_attempts=3,
                    next_run_at=t0 + timedelta(minutes=11),
                    options_json={},
                    created_at=t0 + timedelta(minutes=11),
                    updated_at=t0 + timedelta(minutes=11),
                )
            )
            session.add(
                ProcessingJob(
                    id=uuid.uuid4(),
                    user_id=bob.id,
                    document_id=bob_doc,
                    job_type="ocr_index",
                    status="queued",
                    stage="queued",
                    total_units=3,
                    completed_units=0,
                    attempt_count=0,
                    max_attempts=3,
                    next_run_at=t0 + timedelta(minutes=12),
                    options_json={},
                    created_at=t0 + timedelta(minutes=12),
                    updated_at=t0 + timedelta(minutes=12),
                )
            )

        engine = db_config.get_engine(self.pg_url)
        executed_sql: list[str] = []

        def _capture_sql(conn, cursor, statement, parameters, context, executemany):
            del conn, cursor, parameters, context, executemany
            executed_sql.append(statement)

        self._active_user = alice
        p_env, p_auth = self._pg_context()
        with p_env, p_auth:
            event.listen(engine, "before_cursor_execute", _capture_sql)
            try:
                executed_sql.clear()
                page1 = queue_service.list_document_jobs(status="failed", limit=2, offset=0)
                q_cnt = len(executed_sql)
                page2 = queue_service.list_document_jobs(status="failed", limit=2, offset=2)
                page3 = queue_service.list_document_jobs(status="failed", limit=2, offset=4)
                active_page = queue_service.list_document_jobs(active_only=True, limit=10, offset=0)
                bob_lookup = queue_service.list_document_jobs(document_id=bob_doc.hex)
            finally:
                event.remove(engine, "before_cursor_execute", _capture_sql)

            self.assertEqual(q_cnt, 1)
            self.assertEqual(len(page1), 2)
            self.assertEqual(len(page2), 2)
            self.assertEqual(len(page3), 2)
            all_paged_ids = [j["job_id"] for j in (*page1, *page2, *page3)]
            self.assertEqual(len(set(all_paged_ids)), 6)
            self.assertTrue(all(j["document_name"] == "pag_doc1.pdf" for j in (*page1, *page2, *page3)))

            self.assertEqual(len(active_page), 2)
            self.assertTrue(all(j["is_active"] for j in active_page))
            self.assertEqual(bob_lookup, [])

    def test_05_cancel_active_jobs_for_document_scoped_to_tenant_and_doc(self) -> None:
        alice = self._create_isolated_user("cancel_alice")
        bob = self._create_isolated_user("cancel_bob")
        doc_a = uuid.uuid4()
        doc_b = uuid.uuid4()
        bob_doc = uuid.uuid4()

        with db_config.get_db_session(self.pg_url) as session:
            create_document(
                session,
                user_id=alice.id,
                document_id=doc_a,
                original_filename="cancel_a.pdf",
                pdf_storage_key=f"tenants/{alice.id.hex}/{doc_a.hex}/{doc_a.hex}_a.pdf",
                file_size_bytes=128,
                sha256_hash="55" * 32,
                total_pages=2,
                status="completed",
            )
            create_document(
                session,
                user_id=alice.id,
                document_id=doc_b,
                original_filename="keep_b.pdf",
                pdf_storage_key=f"tenants/{alice.id.hex}/{doc_b.hex}/{doc_b.hex}_b.pdf",
                file_size_bytes=128,
                sha256_hash="66" * 32,
                total_pages=2,
                status="pending",
            )
            create_document(
                session,
                user_id=bob.id,
                document_id=bob_doc,
                original_filename="keep_bob.pdf",
                pdf_storage_key=f"tenants/{bob.id.hex}/{bob_doc.hex}/{bob_doc.hex}_bob.pdf",
                file_size_bytes=128,
                sha256_hash="77" * 32,
                total_pages=2,
                status="pending",
            )

        self._active_user = alice
        p_env, p_auth = self._pg_context()
        with p_env, p_auth:
            j_a1 = queue_service.enqueue_ocr_job(doc_a.hex, total_pages=2)
            j_a2 = queue_service.enqueue_summary_job(doc_a.hex, total_batches=1)
            j_b = queue_service.enqueue_ocr_job(doc_b.hex, total_pages=2)

            self._active_user = bob
            j_bob = queue_service.enqueue_ocr_job(bob_doc.hex, total_pages=2)

            # Cancel Alice doc_a -> cancels j_a1 & j_a2 only
            self._active_user = alice
            cancelled = queue_service.cancel_active_jobs_for_document(doc_a.hex)
            self.assertEqual({c["job_id"] for c in cancelled}, {j_a1["job_id"], j_a2["job_id"]})
            self.assertTrue(all(c["status"] == "cancelled" for c in cancelled))

            # Alice doc_b remains queued
            b_status = queue_service.get_job_status(j_b["job_id"])
            self.assertIsNotNone(b_status)
            self.assertEqual(b_status["status"], "queued")

            # Alice cannot cancel Bob's document jobs
            with self.assertRaises(OwnershipViolationError):
                queue_service.cancel_active_jobs_for_document(bob_doc.hex)

            # Verify Bob's job is still queued
            self._active_user = bob
            bob_status = queue_service.get_job_status(j_bob["job_id"])
            self.assertIsNotNone(bob_status)
            self.assertEqual(bob_status["status"], "queued")


if __name__ == "__main__":
    unittest.main(verbosity=2)
