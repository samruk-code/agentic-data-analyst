"""Users of the web app, their logins, conversations, and questions, in the schema "web".

Only the owner role can read it: neither the agent's tools nor the audit role have access.
"""

import hashlib
import json
import secrets
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from agent.checkpoints import WEB_PREFIX
from app.config import Settings
from tools.registry import DATABASE, FILES

SCHEMA = "web"
ACTIVE = ("queued", "running")
MAX_TITLE = 80
MIN_PASSWORD = 10

_TABLES = """
CREATE SCHEMA IF NOT EXISTS {schema};
CREATE TABLE IF NOT EXISTS {schema}.users (
    user_id              text PRIMARY KEY,
    username             text NOT NULL UNIQUE CHECK (username = lower(username)),
    password             text NOT NULL,
    use_database         boolean NOT NULL,
    use_files            boolean NOT NULL,
    approve_personal     boolean NOT NULL,
    created_at           timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS {schema}.logins (
    token_hash   text PRIMARY KEY,
    user_id      text NOT NULL REFERENCES {schema}.users ON DELETE CASCADE,
    expires_at   timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS {schema}.conversations (
    session_id   text PRIMARY KEY,
    user_id      text NOT NULL REFERENCES {schema}.users ON DELETE CASCADE,
    title        text NOT NULL,
    updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS {schema}.turns (
    job_id       text PRIMARY KEY,
    session_id   text NOT NULL REFERENCES {schema}.conversations ON DELETE CASCADE,
    question     text NOT NULL,
    status       text NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued', 'running', 'finished', 'failed', 'cancelled')),
    answer       text,
    steps        jsonb NOT NULL DEFAULT '[]',
    figures      jsonb NOT NULL DEFAULT '[]',
    error        text,
    rating       smallint CHECK (rating IN (-1, 1)),
    comment      text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    started_at   timestamptz,
    finished_at  timestamptz
);
CREATE INDEX IF NOT EXISTS turns_session_idx ON {schema}.turns (session_id, created_at);
-- Two questions at once would overwrite each other's checkpoints.
CREATE UNIQUE INDEX IF NOT EXISTS one_active_turn ON {schema}.turns (session_id)
    WHERE status IN ('queued', 'running');
"""


class AccountError(Exception):
    """A request that cannot be done. The message is meant for the user."""


class Busy(AccountError):
    pass


@dataclass(frozen=True)
class User:
    user_id: str
    username: str
    use_database: bool
    use_files: bool
    approve_personal: bool

    @property
    def sources(self) -> frozenset[str]:
        allowed = {DATABASE: self.use_database, FILES: self.use_files}
        return frozenset(name for name, yes in allowed.items() if yes)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=2**26)
    return f"{salt.hex()}${key.hex()}"


def password_matches(password: str, stored: str) -> bool:
    salt = bytes.fromhex(stored.split("$")[0])
    return secrets.compare_digest(hash_password(password, salt), stored)


# Checked for unknown names too, so that the response time does not tell which names exist.
_NO_USER = hash_password(secrets.token_hex())


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, settings: Settings, schema: str = SCHEMA) -> None:
        self._engine = create_engine(
            settings.database_url, connect_args={"connect_timeout": 5}, pool_pre_ping=True
        )
        self._schema = schema
        self._login_days = settings.login_days
        with self._engine.begin() as connection:
            # The API and the workers may start together.
            connection.execute(text("SELECT pg_advisory_xact_lock(hashtext(:s))"), {"s": schema})
            connection.exec_driver_sql(_TABLES.format(schema=f'"{schema}"'))

    def close(self) -> None:
        self._engine.dispose()

    def _run(self, statement: str, **values: Any) -> list[dict[str, Any]]:
        statement = statement.replace("web.", f'"{self._schema}".')
        with self._engine.begin() as connection:
            result = connection.execute(text(statement), values)
            return [dict(row) for row in result.mappings()] if result.returns_rows else []

    # Users and logins

    def add_user(
        self,
        username: str,
        password: str,
        sources: Collection[str] = (DATABASE, FILES),
        approve_personal: bool = False,
    ) -> User:
        username = username.strip().lower()
        if not username or not username.replace("-", "").replace("_", "").isalnum():
            raise AccountError("A username has only letters, digits, - and _.")
        if len(password) < MIN_PASSWORD:
            raise AccountError(f"The password needs at least {MIN_PASSWORD} characters.")
        user = User(uuid4().hex, username, DATABASE in sources, FILES in sources, approve_personal)
        try:
            self._run(
                "INSERT INTO web.users VALUES "
                "(:user_id, :username, :password, :use_database, :use_files, :approve_personal)",
                password=hash_password(password),
                **vars(user),
            )
        except IntegrityError as error:
            raise AccountError(f"There is already a user {username!r}.") from error
        return user

    def users(self) -> list[User]:
        rows = self._run(f"SELECT {_USER} FROM web.users AS u ORDER BY username")
        return [User(**row) for row in rows]

    def user(self, user_id: str) -> User | None:
        rows = self._run(f"SELECT {_USER} FROM web.users AS u WHERE user_id = :id", id=user_id)
        return User(**rows[0]) if rows else None

    def remove_user(self, username: str) -> User | None:
        rows = self._run(
            f"DELETE FROM web.users AS u WHERE username = :name RETURNING {_USER}",
            name=username.lower(),
        )
        return User(**rows[0]) if rows else None

    def log_in(self, username: str, password: str) -> str | None:
        """A new token, or None if the name or password is wrong. Only its hash is stored."""
        rows = self._run(
            "SELECT user_id, password FROM web.users WHERE username = :name",
            name=username.strip().lower(),
        )
        if not password_matches(password, rows[0]["password"] if rows else _NO_USER) or not rows:
            return None
        token = secrets.token_urlsafe(32)
        self._run("DELETE FROM web.logins WHERE expires_at < now()")
        self._run(
            "INSERT INTO web.logins VALUES (:hash, :user_id, now() + :days * interval '1 day')",
            hash=_hash_token(token),
            user_id=rows[0]["user_id"],
            days=self._login_days,
        )
        return token

    def authenticate(self, token: str) -> User | None:
        rows = self._run(
            f"SELECT {_USER} FROM web.logins AS l JOIN web.users AS u USING (user_id) "
            "WHERE token_hash = :hash AND expires_at > now()",
            hash=_hash_token(token),
        )
        return User(**rows[0]) if rows else None

    def log_out(self, token: str) -> None:
        self._run("DELETE FROM web.logins WHERE token_hash = :hash", hash=_hash_token(token))

    # Conversations. Every lookup names the user, so nobody can reach another one's.

    def create_conversation(self, user: User) -> str:
        session_id = f"{WEB_PREFIX}{uuid4()}"
        self._run(
            "INSERT INTO web.conversations VALUES (:id, :user_id, 'New conversation')",
            id=session_id,
            user_id=user.user_id,
        )
        return session_id

    def conversations(self, user: User) -> list[dict[str, Any]]:
        return self._run(
            "SELECT session_id, title, updated_at FROM web.conversations "
            "WHERE user_id = :user_id ORDER BY updated_at DESC",
            user_id=user.user_id,
        )

    def owns(self, user: User, session_id: str) -> bool:
        return bool(
            self._run(
                "SELECT 1 FROM web.conversations WHERE session_id = :id AND user_id = :user_id",
                id=session_id,
                user_id=user.user_id,
            )
        )

    def delete_conversation(self, user: User, session_id: str) -> None:
        active = self._run(
            "SELECT 1 FROM web.turns WHERE session_id = :id AND status = ANY(:active)",
            id=session_id,
            active=list(ACTIVE),
        )
        if active:
            raise Busy("This conversation is still working on a question.")
        self._run(
            "DELETE FROM web.conversations WHERE session_id = :id AND user_id = :user_id",
            id=session_id,
            user_id=user.user_id,
        )

    def delete_idle(self, days: float) -> None:
        self._run(
            "DELETE FROM web.conversations WHERE updated_at < now() - :days * interval '1 day'",
            days=days,
        )

    # Questions

    def add_turn(self, session_id: str, question: str) -> str:
        """Raises Busy if the conversation is still working on another question."""
        job_id = uuid4().hex
        try:
            self._run(
                "INSERT INTO web.turns (job_id, session_id, question) VALUES (:id, :s, :q)",
                id=job_id,
                s=session_id,
                q=question,
            )
        except IntegrityError as error:
            raise Busy("This conversation is still working on a question.") from error
        self._run(
            "UPDATE web.conversations SET updated_at = now(), title = CASE "
            "WHEN title = 'New conversation' THEN :title ELSE title END WHERE session_id = :s",
            s=session_id,
            title=" ".join(question.split())[:MAX_TITLE],
        )
        return job_id

    def turns(self, session_id: str) -> list[dict[str, Any]]:
        return self._run(
            "SELECT * FROM web.turns WHERE session_id = :id ORDER BY created_at", id=session_id
        )

    def turn(self, job_id: str, user: User | None = None) -> dict[str, Any] | None:
        """A question with its owner. With user, only if it is theirs."""
        rows = self._run(
            "SELECT t.*, c.user_id FROM web.turns AS t JOIN web.conversations AS c "
            "USING (session_id) WHERE job_id = :id",
            id=job_id,
        )
        if not rows or (user and rows[0]["user_id"] != user.user_id):
            return None
        return rows[0]

    def start(self, job_id: str) -> bool:
        """Whether the turn was still waiting. A job that is delivered twice runs once."""
        return bool(
            self._run(
                "UPDATE web.turns SET status = 'running', started_at = now() "
                "WHERE job_id = :id AND status = 'queued' RETURNING 1",
                id=job_id,
            )
        )

    def finish(
        self,
        job_id: str,
        status: str,
        *,
        answer: str | None = None,
        error: str | None = None,
        steps: list[dict[str, Any]] | None = None,
        figures: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Store the outcome. Only the first one counts."""
        return bool(
            self._run(
                "UPDATE web.turns SET status = :status, answer = :answer, error = :error, "
                "steps = CAST(:steps AS jsonb), figures = CAST(:figures AS jsonb), "
                "finished_at = now() WHERE job_id = :id AND status = ANY(:active) RETURNING 1",
                id=job_id,
                status=status,
                answer=_storable(answer),
                error=_storable(error),
                steps=_storable(json.dumps(steps or [])),
                figures=_storable(json.dumps(figures or [])),
                active=list(ACTIVE),
            )
        )

    def rate(self, job_id: str, rating: int, comment: str | None) -> None:
        self._run(
            "UPDATE web.turns SET rating = :rating, comment = :comment WHERE job_id = :id",
            id=job_id,
            rating=rating,
            comment=_storable(comment),
        )


_USER = "u.user_id, u.username, u.use_database, u.use_files, u.approve_personal"


def _storable(value: str | None) -> str | None:
    """Postgres cannot hold null characters, neither as they are nor escaped in JSON."""
    return value and value.replace("\\u0000", "").replace("\x00", "")
