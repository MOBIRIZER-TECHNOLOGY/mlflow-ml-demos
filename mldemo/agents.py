"""Agent coordination patterns, without an LLM.

    python -m mldemo.agents

Two "agents" (plain functions standing in for LLM-driven workers) work on
the same task in parallel under a supervisor. It shows the safety patterns
from the practice questions, which matter whatever drives the agents:

  - each agent writes only its own result field; a reducer merges them by
    task ID and drops duplicates; only the supervisor sets the final status
  - retries are limited and only for temporary failures; a step limit
    stops endless loops
  - database writes use an optimistic version check: if the record changed
    since it was read, reload it and check the update still applies
  - every action carries an idempotency key, so a retry never applies twice
"""

import threading
from concurrent.futures import ThreadPoolExecutor


class TemporaryError(Exception):
    """A failure worth retrying, such as a timeout."""


class Conflict(Exception):
    """The record changed since it was read."""


class RecordStore:
    """A tiny database row store with versions and idempotency keys."""

    def __init__(self):
        self.rows, self.applied, self.lock = {}, set(), threading.Lock()

    def read(self, key):
        with self.lock:
            return dict(self.rows[key])

    def update(self, key, expected_version, changes, idempotency_key):
        with self.lock:
            if idempotency_key in self.applied:
                return "duplicate ignored"
            row = self.rows[key]
            if row["version"] != expected_version:
                raise Conflict(f"{key} is at version {row['version']}, not {expected_version}")
            row.update(changes, version=row["version"] + 1)
            self.applied.add(idempotency_key)
            return "applied"


def with_retries(fn, attempts=3):
    for i in range(attempts):
        try:
            return fn()
        except TemporaryError:
            if i == attempts - 1:
                raise


def safe_update(store, key, changes, idem, still_applies):
    """Read, check, write; on a conflict reload and re-check (bounded)."""
    for _ in range(5):                                  # step limit
        row = store.read(key)
        if not still_applies(row):
            return "no longer applies"
        try:
            return store.update(key, row["version"], changes, idem)
        except Conflict:
            continue
    return "gave up: too many conflicts"


def billing_agent(task, store, flaky):
    def call_tool():
        if flaky["fail_times"] > 0:                      # e.g. a timeout on the first call
            flaky["fail_times"] -= 1
            raise TemporaryError("billing API timeout")
        return {"refund_due": 20}
    found = with_retries(call_tool)
    status = safe_update(store, task["customer"], {"credit": 20}, f"{task['id']}:refund",
                         still_applies=lambda row: row["credit"] == 0)
    return {"agent": "billing", "task_id": task["id"], "findings": [found], "write": status}


def account_agent(task, store):
    status = safe_update(store, task["customer"], {"flag": "reviewed"}, f"{task['id']}:flag",
                         still_applies=lambda row: row["flag"] is None)
    return {"agent": "account", "task_id": task["id"], "findings": [{"locked": False}], "write": status}


def reduce_results(results):
    """Merge each agent's own field by task ID, removing duplicate findings."""
    merged = {}
    for r in results:
        entry = merged.setdefault(r["task_id"], {"findings": [], "writes": {}})
        for f in r["findings"]:
            if f not in entry["findings"]:
                entry["findings"].append(f)
        entry["writes"][r["agent"]] = r["write"]
    return merged


def supervisor(task, store, flaky=None):
    flaky = flaky if flaky is not None else {"fail_times": 1}
    with ThreadPoolExecutor(2) as pool:                  # independent work in parallel
        futures = [pool.submit(billing_agent, task, store, flaky),
                   pool.submit(account_agent, task, store)]
        results, errors = [], []
        for f in futures:
            try:
                results.append(f.result())
            except Exception as e:                       # noqa: BLE001 - record, don't crash
                errors.append(repr(e))
    merged = reduce_results(results).get(task["id"], {})
    # Only the supervisor decides the final status: missing evidence -> human review.
    status = "done" if not errors and len(merged.get("writes", {})) == 2 else "needs_review"
    return {"task_id": task["id"], "status": status, "errors": errors, **merged}


if __name__ == "__main__":
    store = RecordStore()
    store.rows["cust-1"] = {"version": 1, "credit": 0, "flag": None}
    task = {"id": "T1", "customer": "cust-1"}
    print("first run: ", supervisor(task, store))
    print("retry run: ", supervisor(task, store))         # same task again: nothing applied twice
    print("final row: ", store.read("cust-1"))
