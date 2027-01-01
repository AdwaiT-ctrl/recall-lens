"""Review writes and the corresponding event are one PostgreSQL transaction."""

import os
from typing import Literal
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    notice: str = Field(pattern=r"^\d{5,6}$")
    release: str = Field(pattern=r"^[0-9a-f]{16}$")
    decision: Literal["investigate", "different_product", "needs_identifiers"]


def db():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=4)


def setup():
    with db() as con:
        con.execute("""
        create table if not exists reviews(
          request_id uuid primary key, notice text not null, release text not null,
          decision text not null check(decision in ('investigate','different_product','needs_identifiers')),
          created_at timestamptz not null default now());
        create table if not exists outbox(
          request_id uuid primary key references reviews, body jsonb not null,
          created_at timestamptz not null default now(),sent_at timestamptz);
        create index if not exists pending on outbox(created_at) where sent_at is null;
        create table if not exists review_facts(
          request_id uuid primary key, notice text not null, release text not null,
          decision text not null, received_at timestamptz not null default now());
        """)


def insert(review):
    values = (review.request_id, review.notice, review.release, review.decision)
    with db() as con:
        added = con.execute(
            """insert into reviews(request_id,notice,release,decision)
          values (%s,%s,%s,%s) on conflict do nothing returning request_id""",
            values,
        ).fetchone()
        if not added:
            old = con.execute(
                "select notice,release,decision from reviews where request_id=%s",
                (review.request_id,),
            ).fetchone()
            if old != values[1:]:
                raise ValueError("Idempotency key already used for a different review")
            return False
        con.execute(
            "insert into outbox(request_id,body) values (%s,%s)",
            (review.request_id, Jsonb(review.model_dump(mode="json"))),
        )
    return True


def project(review):
    with db() as con:
        con.execute(
            """insert into review_facts(request_id,notice,release,decision)
                     values (%s,%s,%s,%s) on conflict(request_id) do nothing""",
            (review.request_id, review.notice, review.release, review.decision),
        )
