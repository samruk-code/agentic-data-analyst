"""What the API and the workers share: the queue, the event stream of each job, and decisions."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from redis import Redis
from rq import Queue
from rq.serializers import JSONSerializer

from app.accounts import ACTIVE, Accounts
from app.config import Settings

QUEUE = "questions"
KEEP_S = 24 * 3600
ALIVE_S = 30
STOPPED = "The analysis was interrupted. Please ask again."
FINAL = "done"


def connect(settings: Settings) -> Redis:
    # No read timeout: waiting for a decision takes minutes, and the default would cut it off.
    return Redis.from_url(settings.redis_url, socket_connect_timeout=5, socket_timeout=None)


def open_queue(redis: Redis, name: str = QUEUE) -> Queue:
    # RQ's default serializer is pickle, which would run code from anyone who can write to Redis.
    return Queue(name, connection=redis, serializer=JSONSerializer)


def events_key(job_id: str) -> str:
    return f"job:{job_id}:events"


class JobChannel:
    """The messages between one job and whoever watches it."""

    def __init__(self, redis: Redis, job_id: str) -> None:
        self._redis = redis
        self._key = f"job:{job_id}"
        self._events = events_key(job_id)

    def publish(self, kind: str, /, **data: Any) -> None:
        event = json.dumps({"type": kind, **data}, ensure_ascii=False, default=str)
        self._redis.xadd(self._events, {"event": event})
        self._redis.expire(self._events, KEEP_S)

    def cancel(self) -> None:
        self._redis.set(f"{self._key}:cancel", 1, ex=KEEP_S)

    @property
    def cancelled(self) -> bool:
        return bool(self._redis.exists(f"{self._key}:cancel"))

    def ask(self, review_id: str, review: dict[str, Any], timeout_s: int) -> bool:
        """Wait for the user's decision. Silence, and cancelling, mean no."""
        self._redis.set(f"{self._key}:open:{review_id}", 1, ex=timeout_s)
        self.publish("review", review_id=review_id, timeout_s=timeout_s, **review)
        answer = self._redis.blpop([f"{self._key}:decision:{review_id}"], timeout=timeout_s)
        approved = answer is not None and answer[1] == b"yes"
        self._redis.delete(f"{self._key}:open:{review_id}")
        self.publish("reviewed", review_id=review_id, approved=approved)
        return approved

    def decide(self, review_id: str, approved: bool) -> bool:
        """Whether the review was still open. Only the first decision counts."""
        if not self._redis.delete(f"{self._key}:open:{review_id}"):
            return False
        key = f"{self._key}:decision:{review_id}"
        self._redis.rpush(key, "yes" if approved else "no")
        self._redis.expire(key, KEEP_S)
        return True

    @property
    def alive(self) -> bool:
        return bool(self._redis.exists(f"{self._key}:alive"))

    @contextmanager
    def keep_alive(self) -> Iterator[None]:
        """Tell the API that a worker is on it. When the worker dies, the sign runs out."""
        stop = threading.Event()
        key = f"{self._key}:alive"
        self._redis.set(key, 1, ex=ALIVE_S)

        def beat() -> None:
            while not stop.wait(ALIVE_S / 3):
                self._redis.set(key, 1, ex=ALIVE_S)

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            self._redis.delete(key)


def settle(accounts: Accounts, redis: Redis, turn: dict[str, Any]) -> dict[str, Any]:
    """The turn as it really is: one whose worker has died is marked as failed."""
    if turn["status"] != "running" or JobChannel(redis, turn["job_id"]).alive:
        return turn
    if accounts.finish(turn["job_id"], "failed", error=STOPPED):
        JobChannel(redis, turn["job_id"]).publish(FINAL, status="failed", error=STOPPED)
    return accounts.turn(turn["job_id"]) or turn


def is_active(turn: dict[str, Any]) -> bool:
    return turn["status"] in ACTIVE
