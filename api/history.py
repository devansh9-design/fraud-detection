"""Opt-in, browser-scoped PostgreSQL history. Store scores only, never raw features."""

import hashlib
import os
import secrets

import psycopg
from fastapi import HTTPException, Request, Response
from psycopg.types.json import Jsonb

COOKIE = "fraud_history"


def enabled():
    return bool(os.getenv("FRAUD_DATABASE_URL"))


def connect():
    return psycopg.connect(os.environ["FRAUD_DATABASE_URL"], connect_timeout=6)


def initialize():
    if enabled():
        with connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS fraud_batches (
                id BIGSERIAL PRIMARY KEY, owner TEXT NOT NULL,
                created TIMESTAMPTZ NOT NULL DEFAULT now(), scores JSONB NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS fraud_owner ON fraud_batches(owner, id DESC)")


def owner(request: Request, response: Response, create=False):
    key = request.cookies.get(COOKIE)
    if not key and create:
        key = secrets.token_urlsafe(32)
        response.set_cookie(
            COOKIE,
            key,
            max_age=30 * 86400,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https" or bool(os.getenv("RENDER")),
        )
    return hashlib.sha256(key.encode()).hexdigest() if key else None


def save(request, response, result):
    if not enabled():
        raise HTTPException(409, "History requires a configured PostgreSQL database.")
    user = owner(request, response, create=True)
    summary = {key: result[key] for key in ("model_version", "threshold")}
    summary["probabilities"] = [row["probability"] for row in result["rows"]]
    with connect() as db:
        db.execute("DELETE FROM fraud_batches WHERE created < now() - interval '30 days'")
        db.execute("INSERT INTO fraud_batches(owner,scores) VALUES (%s,%s)", (user, Jsonb(summary)))
        db.execute(
            """DELETE FROM fraud_batches WHERE id IN
            (SELECT id FROM fraud_batches WHERE owner=%s ORDER BY id DESC OFFSET 10)""",
            (user,),
        )


def read(request: Request, response: Response):
    user = owner(request, response)
    response.headers["Cache-Control"] = "no-store"
    if not enabled() or not user:
        return {"enabled": enabled(), "batches": []}
    with connect() as db:
        records = db.execute(
            """SELECT created,scores FROM fraud_batches WHERE owner=%s
            AND created >= now() - interval '30 days' ORDER BY id DESC LIMIT 10""",
            (user,),
        ).fetchall()
    return {"enabled": True, "batches": [{"created": date, **scores} for date, scores in records]}


def clear(request: Request, response: Response):
    user = owner(request, response)
    if enabled() and user:
        with connect() as db:
            db.execute("DELETE FROM fraud_batches WHERE owner=%s", (user,))
    response.delete_cookie(COOKIE)
    return {"cleared": True}
