"""
database_loader.py
------------------
Enterprise-grade PostgreSQL migration engine for ERP finance onboarding.

Loads a cleaned expenses DataFrame into a normalised relational schema,
respecting FK dependency order within a single ACID transaction.

Tables loaded (in order):
    departments → cost_centers → employees → vendors
    → vendor_aliases → ledger_entries

Usage:
    loader = DatabaseLoader.from_env()        # reads env vars
    loader = DatabaseLoader(host="...", ...)  # explicit config
    loader.load_all(df)
"""

from __future__ import annotations

import logging
import os
from typing import Callable, List, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_HOST     = "localhost"
DEFAULT_PORT     = 5432
DEFAULT_DATABASE = "erp_finance"
DEFAULT_USER     = "postgres"

INSERT_BATCH_SIZE = 1_000

# ---------------------------------------------------------------------------
# SQL statements
# ---------------------------------------------------------------------------

_SQL = {
    "departments": text("""
        INSERT INTO departments (department_name)
        VALUES (:department_name)
        ON CONFLICT (department_name) DO NOTHING
    """),

    "cost_centers": text("""
        INSERT INTO cost_centers (cost_center_code)
        VALUES (:cost_center_code)
        ON CONFLICT (cost_center_code) DO NOTHING
    """),

    "employees": text("""
        INSERT INTO employees (employee_name, department_name)
        VALUES (:employee_name, :department_name)
        ON CONFLICT (employee_name) DO NOTHING
    """),

    "vendors": text("""
        INSERT INTO vendors (vendor_name)
        VALUES (:vendor_name)
        ON CONFLICT (vendor_name) DO NOTHING
    """),

    "vendor_aliases": text("""
        INSERT INTO vendor_aliases (alias_name, canonical_vendor)
        VALUES (:alias_name, :canonical_vendor)
        ON CONFLICT (alias_name) DO NOTHING
    """),

    "ledger_entries": text("""
        INSERT INTO ledger_entries (
            txn_id, employee_name, vendor_name, department_name,
            amount_inr, expense_category, txn_date
        )
        VALUES (
            :txn_id, :employee_name, :vendor_name, :department_name,
            :amount_inr, :expense_category, :txn_date
        )
        ON CONFLICT (txn_id) DO NOTHING
    """),
}

# ---------------------------------------------------------------------------
# Database loader
# ---------------------------------------------------------------------------

class DatabaseLoader:
    """
    Transactional ERP migration loader for PostgreSQL.

    All six table loads run inside a single session. On any error the entire
    transaction is rolled back, leaving the database in a clean state.

    Parameters
    ----------
    host, port, database, user, password:
        PostgreSQL connection parameters.
    engine:
        Pass a pre-built SQLAlchemy ``Engine`` to override connection params
        (useful for testing with an in-memory SQLite engine).
    """

    def __init__(
        self,
        host:     str = DEFAULT_HOST,
        port:     int = DEFAULT_PORT,
        database: str = DEFAULT_DATABASE,
        user:     str = DEFAULT_USER,
        password: str = "",
        engine:   Optional[Engine] = None,
    ) -> None:
        if engine:
            self._engine = engine
        else:
            url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
            self._engine = create_engine(url, pool_pre_ping=True)

        self._Session = sessionmaker(bind=self._engine)

    @classmethod
    def from_env(cls) -> DatabaseLoader:
        """
        Construct a loader from environment variables.

        Expected vars:
            DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
        """
        return cls(
            host=     os.environ.get("DB_HOST",     DEFAULT_HOST),
            port=     int(os.environ.get("DB_PORT", DEFAULT_PORT)),
            database= os.environ.get("DB_NAME",     DEFAULT_DATABASE),
            user=     os.environ.get("DB_USER",     DEFAULT_USER),
            password= os.environ.get("DB_PASSWORD", ""),
        )

    # ------------------------------------------------------------------
    # Transaction wrapper
    # ------------------------------------------------------------------

    def _run_transaction(self, operation: Callable[[Session], None]) -> None:
        """
        Execute *operation* inside a managed session.

        Commits on success; rolls back and re-raises on any SQLAlchemy error.
        """
        session = self._Session()
        try:
            operation(session)
            session.commit()
            logger.info("Transaction committed.")
        except SQLAlchemyError:
            session.rollback()
            logger.exception("Transaction rolled back due to database error.")
            raise
        finally:
            session.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _requires_columns(dataframe: pd.DataFrame, *columns: str) -> bool:
        """Return True only when all *columns* are present in *dataframe*."""
        missing = [c for c in columns if c not in dataframe.columns]
        if missing:
            logger.debug("Skipping load — missing columns: %s", missing)
            return False
        return True

    @staticmethod
    def _batched(records: List[dict], batch_size: int = INSERT_BATCH_SIZE):
        """Yield successive slices of *records*."""
        for start in range(0, len(records), batch_size):
            yield start, records[start : start + batch_size]

    # ------------------------------------------------------------------
    # Table loaders
    # ------------------------------------------------------------------

    def _load_departments(self, session: Session, df: pd.DataFrame) -> None:
        if not self._requires_columns(df, "department"):
            return
        logger.info("Loading departments.")
        rows = [{"department_name": d} for d in df["department"].dropna().unique()]
        session.execute(_SQL["departments"], rows)

    def _load_cost_centers(self, session: Session, df: pd.DataFrame) -> None:
        if not self._requires_columns(df, "cost_center"):
            return
        logger.info("Loading cost centers.")
        rows = [{"cost_center_code": c} for c in df["cost_center"].dropna().unique()]
        session.execute(_SQL["cost_centers"], rows)

    def _load_employees(self, session: Session, df: pd.DataFrame) -> None:
        if not self._requires_columns(df, "submitted_by", "department"):
            return
        logger.info("Loading employees.")
        rows = [
            {"employee_name": row["submitted_by"], "department_name": row["department"]}
            for _, row in df[["submitted_by", "department"]].drop_duplicates().iterrows()
        ]
        session.execute(_SQL["employees"], rows)

    def _load_vendors(self, session: Session, df: pd.DataFrame) -> None:
        vendor_col = "canonical_vendor" if "canonical_vendor" in df.columns else "vendor"
        if not self._requires_columns(df, vendor_col):
            return
        logger.info("Loading vendors (source column: '%s').", vendor_col)
        rows = [{"vendor_name": v} for v in df[vendor_col].dropna().unique()]
        session.execute(_SQL["vendors"], rows)

    def _load_vendor_aliases(self, session: Session, df: pd.DataFrame) -> None:
        if not self._requires_columns(df, "vendor_raw", "canonical_vendor"):
            return
        logger.info("Loading vendor aliases.")
        rows = [
            {"alias_name": row["vendor_raw"], "canonical_vendor": row["canonical_vendor"]}
            for _, row in df[["vendor_raw", "canonical_vendor"]].drop_duplicates().iterrows()
        ]
        session.execute(_SQL["vendor_aliases"], rows)

    def _load_ledger_entries(self, session: Session, df: pd.DataFrame) -> None:
        if not self._requires_columns(df, "txn_id", "submitted_by", "amount_inr"):
            return
        logger.info("Loading ledger entries — %d rows.", len(df))

        records = [
            {
                "txn_id":           row.get("txn_id"),
                "employee_name":    row.get("submitted_by"),
                "vendor_name":      row.get("canonical_vendor") or row.get("vendor"),
                "department_name":  row.get("department"),
                "amount_inr":       row.get("amount_inr"),
                "expense_category": row.get("expense_category", "Miscellaneous"),
                "txn_date":         row.get("entry_date"),
            }
            for row in df.to_dict(orient="records")
        ]

        for start, batch in self._batched(records):
            session.execute(_SQL["ledger_entries"], batch)
            logger.info(
                "  Ledger batch inserted: rows %d–%d.",
                start + 1,
                start + len(batch),
            )

    # ------------------------------------------------------------------
    # Public API — master pipeline
    # ------------------------------------------------------------------

    def load_all(self, dataframe: pd.DataFrame) -> None:
        """
        Run the full FK-ordered migration pipeline inside one transaction.

        Load order:
            departments → cost_centers → employees → vendors
            → vendor_aliases → ledger_entries

        Parameters
        ----------
        dataframe:
            Cleaned, classified expenses DataFrame.

        Raises
        ------
        SQLAlchemyError
            Propagated after rollback if any stage fails.
        """
        logger.info("ERP migration pipeline starting — %d rows.", len(dataframe))

        def _pipeline(session: Session) -> None:
            self._load_departments(session, dataframe)
            self._load_cost_centers(session, dataframe)
            self._load_employees(session, dataframe)
            self._load_vendors(session, dataframe)
            self._load_vendor_aliases(session, dataframe)
            self._load_ledger_entries(session, dataframe)

        self._run_transaction(_pipeline)
        logger.info("ERP migration pipeline complete.")


# ---------------------------------------------------------------------------
# CLI / smoke-test entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "cleaned_expenses.csv"

    try:
        df = pd.read_csv(csv_path)
        logger.info("Loaded %d rows from '%s'.", len(df), csv_path)

        loader = DatabaseLoader.from_env()
        loader.load_all(df)

    except FileNotFoundError:
        logger.error("CSV file not found: '%s'.", csv_path)
        sys.exit(1)
    except SQLAlchemyError:
        logger.exception("Migration aborted due to a database error.")
        sys.exit(1)
    except Exception:
        logger.exception("Unexpected failure during migration.")
        sys.exit(1)
