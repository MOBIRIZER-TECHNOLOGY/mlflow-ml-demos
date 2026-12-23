import pytest

from mldemo import agents


def store():
    s = agents.RecordStore()
    s.rows["c"] = {"version": 1, "credit": 0, "flag": None}
    return s


def test_parallel_agents_both_write_once_and_supervisor_closes():
    s = store()
    out = agents.supervisor({"id": "T1", "customer": "c"}, s)   # billing fails once, then retries
    assert out["status"] == "done" and out["errors"] == []
    row = s.read("c")
    assert row == {"version": 3, "credit": 20, "flag": "reviewed"}   # two writes, no lost update


def test_rerun_is_idempotent():
    s = store()
    agents.supervisor({"id": "T1", "customer": "c"}, s)
    again = agents.supervisor({"id": "T1", "customer": "c"}, s)
    assert s.read("c")["credit"] == 20                               # refund not applied twice
    assert set(again["writes"].values()) <= {"duplicate ignored", "no longer applies"}


def test_stale_version_is_rejected():
    s = store()
    with pytest.raises(agents.Conflict):
        s.update("c", expected_version=0, changes={"credit": 5}, idempotency_key="x")


def test_retries_are_limited_and_end_in_review():
    s = store()
    out = agents.supervisor({"id": "T2", "customer": "c"}, s, flaky={"fail_times": 5})
    assert out["status"] == "needs_review" and "TemporaryError" in out["errors"][0]
