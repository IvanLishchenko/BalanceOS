from sqlalchemy import inspect, text

from app.config import FEATURES_TABLE, quote_table_name, split_table_name
from app.database.database import Base, engine
from app.database import models  # noqa: F401 - registers ORM tables


def _ensure_existing_predictions_compatible() -> None:
    inspector = inspect(engine)
    if not inspector.has_table("predictions", schema="public"):
        return

    # Lab 3 created predictions without a primary key and required actual_label.
    # Add a key for linking inference_inputs and allow inference rows to omit truth.
    statements = [
        'ALTER TABLE public.predictions ADD COLUMN IF NOT EXISTS id BIGSERIAL',
        'ALTER TABLE public.predictions ADD COLUMN IF NOT EXISTS source_timestamp TIMESTAMPTZ',
        'ALTER TABLE public.predictions ADD COLUMN IF NOT EXISTS predicted_category TEXT',
        'ALTER TABLE public.predictions ALTER COLUMN actual_label DROP NOT NULL',
    ]
    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))
        primary_key = inspect(connection).get_pk_constraint("predictions", schema="public")
        if not primary_key.get("constrained_columns"):
            connection.execute(text(
                "ALTER TABLE public.predictions "
                "ADD CONSTRAINT predictions_lab4_pkey PRIMARY KEY (id)"
            ))


def _ensure_feature_timestamps() -> None:
    schema, table = split_table_name(FEATURES_TABLE)
    if not inspect(engine).has_table(table, schema=schema):
        raise RuntimeError(
            f"Feature table {FEATURES_TABLE} does not exist. Run the previous lab first "
            "or set FEATURES_TABLE in .env."
        )

    qualified_table = quote_table_name(FEATURES_TABLE)
    with engine.begin() as connection:
        connection.execute(text(
            f'ALTER TABLE {qualified_table} '
            'ADD COLUMN IF NOT EXISTS "timestamp" TIMESTAMPTZ'
        ))
        connection.execute(text(
            f'UPDATE {qualified_table} SET "timestamp" = CURRENT_TIMESTAMP '
            'WHERE "timestamp" IS NULL'
        ))
        connection.execute(text(
            f'ALTER TABLE {qualified_table} ALTER COLUMN "timestamp" '
            'SET DEFAULT CURRENT_TIMESTAMP'
        ))
        connection.execute(text(
            f'ALTER TABLE {qualified_table} ALTER COLUMN "timestamp" SET NOT NULL'
        ))


def initialize_database() -> None:
    _ensure_existing_predictions_compatible()
    Base.metadata.create_all(bind=engine)
    _ensure_feature_timestamps()