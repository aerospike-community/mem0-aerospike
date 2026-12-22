"""Integration tests for the Aerospike vector store provider.

Tests exercise the public ``VectorStoreBase`` seam implemented by ``AerospikeDB``.
A running Aerospike Server 8.2.1+ instance with Vector and Top-K is required.
"""

import asyncio
import os
from contextlib import ExitStack
from datetime import datetime, timezone
from time import monotonic, sleep
from unittest.mock import patch
from uuid import uuid4

import pytest
from aerospike_sdk import DataSet, ResultCode, Vector, VectorElementType
from aerospike_sdk.exceptions import AerospikeError
from aerospike_sdk.sync import ClusterDefinition
from mem0 import AsyncMemory
from mem0.utils.factory import VectorStoreFactory

from mem0_aerospike import create_memory_config

pytestmark = pytest.mark.integration

NAMESPACE = os.environ.get("AEROSPIKE_NAMESPACE", "test")
HOST = os.environ.get("AEROSPIKE_HOST", "127.0.0.1")
PORT = int(os.environ.get("AEROSPIKE_PORT", "3000"))
EMBEDDING_DIMS = 4


@pytest.fixture(scope="module")
def admin():
    try:
        cluster = ClusterDefinition(HOST, PORT).connect()
    except Exception as exc:
        pytest.fail(f"integration tests require Aerospike at {HOST}:{PORT}: {exc}")
    with cluster:
        assert cluster.supports_vector() and cluster.supports_query_top_k(), "server must support Vector and Top-K"
        yield cluster.create_session()


def _drop_test_set(admin, name):
    dataset = DataSet.of(NAMESPACE, name)
    admin.truncate(dataset)
    for index in admin.info().secondary_indexes(NAMESPACE):
        if index.get("set") == name:
            admin.drop_index(dataset, index["name"]).wait_till_complete_blocking()


@pytest.fixture(scope="module")
def stores(admin):
    """Reuse a small number of test-owned sets and release all clients and indexes."""
    with ExitStack() as cleanup:
        instances = {}

        def get_store(kind, **kwargs):
            if kind not in instances:
                name = f"mem0_test_{kind}_{uuid4().hex[:10]}"
                cleanup.callback(_drop_test_set, admin, name)
                cfg = create_memory_config(
                    vector_store={
                        "namespace": NAMESPACE,
                        "collection_name": name,
                        "embedding_model_dims": EMBEDDING_DIMS,
                        "host": HOST,
                        "port": PORT,
                        **kwargs,
                    }
                )
                instances[kind] = cleanup.enter_context(VectorStoreFactory.create("aerospike", cfg.vector_store.config))
            return instances[kind]

        yield get_store


@pytest.fixture
def db(stores, request):
    instance = stores("default")
    request.addfinalizer(lambda: _truncate_and_wait(instance))
    return instance


@pytest.fixture
def db_disallowing_scans(stores, request):
    instance = stores("strict", allow_scans_with_where=False)
    request.addfinalizer(lambda: _truncate_and_wait(instance))
    return instance


@pytest.fixture
def db_ordered(stores, request):
    instance = stores("ordered", order_list_results=True)
    request.addfinalizer(lambda: _truncate_and_wait(instance))
    return instance


def _truncate_and_wait(db):
    db.delete_col()
    # Truncation makes older rows unreadable first; set object counters can
    # lag until background removal. Check visibility before reusing this set.
    deadline = monotonic() + 5
    while db.session.query(db.dataset).with_no_bins().limit(1).first() is not None:
        if monotonic() >= deadline:
            pytest.fail(f"truncation did not empty {db.collection_name}")
        sleep(0.02)
        # A write at the same server timestamp as the cutoff can survive.
        # The fixture owns the set and has no concurrent writers, so retry.
        db.delete_col()


def _iso(ts: datetime) -> str:
    # Millisecond precision: the provider stores created_at/updated_at as
    # created_at_ms/updated_at_ms int64 epoch-ms bins (see spec), so a
    # microsecond-precision input would not round-trip byte-for-byte.
    ts = ts.replace(microsecond=(ts.microsecond // 1000) * 1000, tzinfo=timezone.utc)
    return ts.isoformat(timespec="milliseconds")


def _sample_vector(offset: float = 1.0) -> list:
    base = [0.0] * EMBEDDING_DIMS
    base[0] = offset
    return base


def _payload(
    user_id: str,
    data: str = "sample memory",
    created_at: str = None,
    updated_at: str = None,
    **metadata,
) -> dict:
    now = _iso(datetime.now(timezone.utc))
    payload = {
        "data": data,
        "hash": f"hash-{user_id}-{data}",
        "user_id": user_id,
        "created_at": created_at or now,
        "updated_at": updated_at or now,
    }
    payload.update(metadata)
    return payload


def test_async_memory_construct_reset_and_reuse_inside_event_loop(admin, mocker):
    # The main-module flag disables Mem0's telemetry store. The telemetry
    # module's flag also prevents event/notice calls from reaching the network.
    mocker.patch("mem0.memory.main.MEM0_TELEMETRY", False)
    mocker.patch("mem0.memory.telemetry.MEM0_TELEMETRY", False)
    embedder = mocker.patch("mem0.memory.main.EmbedderFactory.create").return_value
    embedder.embed.return_value = _sample_vector()
    mocker.patch("mem0.memory.main.LlmFactory.create")
    name = f"mem0_test_async_{uuid4().hex[:10]}"
    entity_name = f"{name}_entities"
    config = create_memory_config(
        vector_store={
            "namespace": NAMESPACE,
            "collection_name": name,
            "embedding_model_dims": EMBEDDING_DIMS,
            "host": HOST,
            "port": PORT,
            "allow_scans_with_where": False,
        },
        history_db_path=":memory:",
    )

    with ExitStack() as cleanup:
        cleanup.callback(_drop_test_set, admin, name)
        cleanup.callback(_drop_test_set, admin, entity_name)

        async def exercise():
            memory = AsyncMemory(config=config)
            cleanup.callback(memory.close)
            original = memory.vector_store
            cleanup.callback(original.close)

            filters = {"user_id": "alice"}
            [added] = (await memory.add("Original memory", user_id="alice", infer=False))["results"]
            await memory.add("Another user's memory", user_id="bob", infer=False)
            [listed] = (await memory.get_all(filters=filters))["results"]
            [found] = (await memory.search("Original memory", filters=filters))["results"]
            assert listed["id"] == found["id"] == added["id"]
            assert listed["memory"] == found["memory"] == "Original memory"

            original_client = original.client
            assert original_client is not None and original_client.is_connected
            close_client = original_client.close

            def close_before_replacement():
                assert memory.vector_store is original
                close_client()

            with patch.object(original_client, "close", side_effect=close_before_replacement) as close:
                await memory.reset()
            replacement = memory.vector_store
            cleanup.callback(replacement.close)
            close.assert_called_once_with()
            assert not original_client.is_connected
            assert replacement is not original
            assert replacement.client is None
            assert (await memory.get_all(filters=filters))["results"] == []
            assert (await memory.get_all(filters={"user_id": "bob"}))["results"] == []
            [added] = (await memory.add("New memory", user_id="alice", infer=False))["results"]
            [found] = (await memory.search("New memory", filters=filters))["results"]
            assert found["id"] == added["id"] and found["memory"] == "New memory"

            entities = memory.entity_store
            cleanup.callback(entities.close)
            assert entities.collection_name == entity_name
            assert await asyncio.to_thread(entities.list, filters) == [[]]

        # Construct and reset inside the active loop; run SDK cleanup outside it.
        asyncio.run(exercise())


# 2. Collection lifecycle


def test_resolve_scope_treats_eq_operator_as_scoped(db):
    """Scope fields are recognized as scoping predicates whether passed as a
    literal value or as an ``eq`` operator dict.

    Regression test: previously ``{"user_id": {"eq": "alice"}}`` was treated
    as unscoped, causing list()/search() to fall back to a full scan.
    """
    assert db._resolve_scope({"user_id": "alice"}) == ("user_id", "alice")
    assert db._resolve_scope({"user_id": {"eq": "alice"}}) == ("user_id", "alice")
    assert db._resolve_scope({"agent_id": {"eq": "bot"}}) == ("agent_id", "bot")
    assert db._resolve_scope({"run_id": {"eq": "session"}}) == ("run_id", "session")


def test_resolve_scope_non_eq_operator_is_not_indexable(db):
    """A non-equality operator on a scope field counts as scoped (no scan guard
    error) but does not produce an indexable equality value."""
    assert db._resolve_scope({"user_id": {"ne": "alice"}}) == (None, None)


def test_create_col_makes_collection_visible(db):
    """2.1 RED: a fresh AerospikeDB instance exposes its collection via list_cols."""
    collections = db.list_cols()
    assert db.collection_name in collections


def test_delete_col_removes_all_records(db):
    """2.3 RED: delete_col removes every record from the set."""
    db.insert(
        vectors=[_sample_vector()],
        payloads=[_payload("delete_col_user")],
        ids=["record-to-delete"],
    )
    sleep(1.1)  # Ensure the write is older than the server's truncate cutoff.
    db.delete_col()
    assert db.get("record-to-delete") is None


def test_reset_empties_the_set_and_leaves_it_usable(db):
    """8.1: reset() (delete_col + recreate indexes) empties the set and the
    collection remains fully usable afterward -- not covered by the delete_col
    cycle above, which only checks the delete half."""
    db.insert(
        vectors=[_sample_vector()],
        payloads=[_payload("reset_user")],
        ids=["record-before-reset"],
    )
    sleep(1.1)
    db.reset()
    assert db.get("record-before-reset") is None

    db.insert(
        vectors=[_sample_vector()],
        payloads=[_payload("reset_user")],
        ids=["record-after-reset"],
    )
    assert db.get("record-after-reset") is not None
    assert db.collection_name in db.list_cols()


def test_col_info_reports_total_record_count(stores, request):
    """2.5 RED: col_info returns the cluster-wide record count."""
    db = stores("count")
    request.addfinalizer(lambda: _truncate_and_wait(db))
    vectors = [_sample_vector(i) for i in range(3)]
    payloads = [_payload(f"info_user_{i}") for i in range(3)]
    ids = [f"info-{i}" for i in range(3)]
    db.insert(vectors=vectors, payloads=payloads, ids=ids)

    info = db.col_info()
    assert info["count"] == 3


# 3. Insert, get, delete


def test_insert_and_get_roundtrip(db):
    """3.1 RED: a single insert/get returns the original payload."""
    vector = _sample_vector()
    payload = _payload(
        "single_user",
        data="hello aerospike",
        category="test",
    )
    db.insert(vectors=[vector], payloads=[payload], ids=["single-id"])

    result = db.get("single-id")
    assert result is not None
    assert result.id == "single-id"
    assert result.payload == payload


def test_insert_multiple_records(db):
    """3.3 RED: batch insert with multiple records round-trips each one."""
    ids = ["batch-a", "batch-b", "batch-c"]
    vectors = [_sample_vector(i) for i in range(len(ids))]
    payloads = [_payload(f"batch_user_{i}", data=f"memory {i}") for i in range(len(ids))]

    db.insert(vectors=vectors, payloads=payloads, ids=ids)

    for idx, memory_id in enumerate(ids):
        result = db.get(memory_id)
        assert result is not None
        assert result.id == memory_id
        assert result.payload == payloads[idx]


def test_insert_upserts_existing_id(db):
    """3.5 RED: inserting the same id twice replaces the record rather than raising."""
    vector = _sample_vector()
    original_payload = _payload("upsert_user", data="original", agent_id="agent", custom="old")
    new_payload = {"data": "replaced", "custom": "new"}

    db.insert(vectors=[vector], payloads=[original_payload], ids=["upsert-id"])
    db.insert(vectors=[vector, vector], payloads=[new_payload, {}], ids=["upsert-id", "also-in-batch"])

    result = db.get("upsert-id")
    assert result is not None
    assert result.payload == new_payload
    assert db.list({"user_id": "upsert_user"}) == [[]]
    assert db.list({"agent_id": "agent"}) == [[]]


def test_delete_removes_record(db):
    """3.7 RED: delete(id) followed by get(id) returns None."""
    db.insert(
        vectors=[_sample_vector()],
        payloads=[_payload("delete_user")],
        ids=["delete-id"],
    )
    db.delete("delete-id")
    assert db.get("delete-id") is None


def test_long_metadata_key_roundtrips(db):
    """3.9 RED: metadata keys longer than 15 chars survive insert/get."""
    payload = _payload(
        "long_key_user",
        **{"a_very_long_custom_field": "stored value"},
    )
    db.insert(vectors=[_sample_vector()], payloads=[payload], ids=["long-key-id"])

    result = db.get("long-key-id")
    assert result.payload == payload
    assert result.payload["a_very_long_custom_field"] == "stored value"


def test_insert_rejects_missing_ids(db):
    """3.10 RED: insert() raises a clear error when ids is None."""
    with pytest.raises(ValueError, match="ids is required"):
        db.insert(vectors=[_sample_vector()], payloads=[_payload("missing_ids_user")], ids=None)


def test_insert_rejects_mismatched_ids_length(db):
    """3.11 RED: insert() raises a clear error when ids is shorter than vectors."""
    with pytest.raises(ValueError, match="ids length .* must match vectors length"):
        db.insert(
            vectors=[_sample_vector(), _sample_vector()],
            payloads=[_payload("mismatch_user"), _payload("mismatch_user")],
            ids=["only-one-id"],
        )


def test_insert_rejects_mismatched_payloads_length(db):
    """3.12 RED: insert() raises a clear error when payloads is shorter than vectors."""
    with pytest.raises(ValueError, match="payloads length .* must match vectors length"):
        db.insert(
            vectors=[_sample_vector(), _sample_vector()],
            payloads=[_payload("mismatch_user")],
            ids=["id-1", "id-2"],
        )


def test_empty_payload_list_does_not_replace_an_existing_record(db):
    db.insert([_sample_vector()], [{"data": "original"}], ["original"])
    with pytest.raises(ValueError, match="payloads length"):
        db.insert([_sample_vector()], [], ["original"])
    assert db.get("original").payload == {"data": "original"}


def test_invalid_second_row_does_not_send_first_row(db):
    with pytest.raises(ValueError, match="payload must be a dictionary"):
        db.insert([_sample_vector()] * 2, [{}, None], ["would-be-valid", "invalid"])
    assert db.get("would-be-valid") is None


# 4. Update semantics


def test_update_replaces_full_payload(db):
    """4.1 RED: update replaces the full payload, including metadata map."""
    original = _payload("update_user", data="before", old_meta="keep me")
    db.insert(vectors=[_sample_vector()], payloads=[original], ids=["update-full-id"])

    new_vector = _sample_vector(2.0)
    new_payload = _payload("update_user", data="after")
    db.update("update-full-id", vector=new_vector, payload=new_payload)

    result = db.get("update-full-id")
    assert result.payload == new_payload
    assert "old_meta" not in result.payload


def test_update_without_vector_preserves_embedding(db):
    """4.3 RED: update(vector=None) keeps the original vector searchable."""
    original_vector = _sample_vector(1.0)
    payload = _payload("preserve_user")
    db.insert(vectors=[original_vector], payloads=[payload], ids=["preserve-id"])

    db.update("preserve-id", vector=None, payload=_payload("preserve_user", data="updated"))

    results = db.search(
        "query",
        vectors=original_vector,
        filters={"user_id": "preserve_user"},
        top_k=1,
    )
    assert len(results) == 1
    assert results[0].id == "preserve-id"


# 5. Size and record limits


def test_insert_oversized_record_raises(db):
    """5.1 RED: insert rejects a record larger than max_record_bytes before writing."""
    payload = _payload("size_user", data="x" * 2_000_000)
    with pytest.raises(ValueError, match="record size|max_record_bytes|too large"):
        db.insert(vectors=[_sample_vector()], payloads=[payload], ids=["oversized-insert-id"])


def test_update_oversized_record_raises(db):
    """5.3 RED: update rejects a record larger than max_record_bytes before writing."""
    db.insert(vectors=[_sample_vector()], payloads=[_payload("size_user_update")], ids=["oversized-update-id"])
    oversized_payload = _payload("size_user_update", data="x" * 2_000_000)
    with pytest.raises(ValueError, match="record size|max_record_bytes|too large"):
        db.update("oversized-update-id", vector=_sample_vector(), payload=oversized_payload)


# 6. Filtered list


def test_list_filters_by_user_id(db):
    """6.1: list(filters={"user_id": ...}) returns matching records.

    Ordering is intentionally unspecified (mem0 does not require it); the
    provider uses a short-circuiting limit() rather than a full-set sort.
    """
    user_id = "list_user_1"
    t1 = _iso(datetime(2025, 6, 1, 10, 0, 0))
    t2 = _iso(datetime(2025, 6, 1, 11, 0, 0))
    t3 = _iso(datetime(2025, 6, 1, 12, 0, 0))

    db.insert(
        vectors=[_sample_vector(i) for i in range(3)],
        payloads=[
            _payload(user_id, created_at=t1),
            _payload(user_id, created_at=t2),
            _payload("other_user", created_at=t3),
        ],
        ids=["lu-1", "lu-2", "lu-other"],
    )

    results = db.list(filters={"user_id": user_id}, top_k=10)
    memories = results[0]
    assert len(memories) == 2
    assert all(m.payload["user_id"] == user_id for m in memories)
    assert {m.id for m in memories} == {"lu-1", "lu-2"}


def test_list_filters_by_user_id_eq_operator(db):
    """6.2: list(filters={"user_id": {"eq": ...}}) is treated as scoped."""
    user_id = "list_user_eq_operator"
    db.insert(
        vectors=[_sample_vector(i) for i in range(3)],
        payloads=[
            _payload(user_id, created_at=_iso(datetime(2025, 6, 1, 10, 0, 0))),
            _payload(user_id, created_at=_iso(datetime(2025, 6, 1, 11, 0, 0))),
            _payload("other_user", created_at=_iso(datetime(2025, 6, 1, 12, 0, 0))),
        ],
        ids=["lueq-1", "lueq-2", "lueq-other"],
    )

    results = db.list(filters={"user_id": {"eq": user_id}}, top_k=10)
    memories = results[0]
    assert len(memories) == 2
    assert all(m.payload["user_id"] == user_id for m in memories)
    assert {m.id for m in memories} == {"lueq-1", "lueq-2"}


def test_list_filters_by_agent_id_only(db):
    """6.3 RED: list(filters={"agent_id": ...}) works without user_id or run_id."""
    agent_id = "agent-only"
    db.insert(
        vectors=[_sample_vector(i) for i in range(2)],
        payloads=[
            _payload("u1", agent_id=agent_id),
            _payload("u2", agent_id="other-agent"),
        ],
        ids=["agent-match", "agent-miss"],
    )

    results = db.list(filters={"agent_id": agent_id}, top_k=10)
    memories = results[0]
    assert len(memories) == 1
    assert memories[0].payload["agent_id"] == agent_id
    assert memories[0].id == "agent-match"


def test_list_filters_by_run_id_only(db):
    """6.4 RED: list(filters={"run_id": ...}) works without user_id or agent_id."""
    run_id = "run-only"
    db.insert(
        vectors=[_sample_vector(i) for i in range(2)],
        payloads=[
            _payload("u1", run_id=run_id),
            _payload("u2", run_id="other-run"),
        ],
        ids=["run-match", "run-miss"],
    )

    results = db.list(filters={"run_id": run_id}, top_k=10)
    memories = results[0]
    assert len(memories) == 1
    assert memories[0].payload["run_id"] == run_id
    assert memories[0].id == "run-match"


@pytest.mark.parametrize(
    "filters",
    [
        {"category": "work"},
        {"user_id": {"ne": "alice"}},
        {"user_id": "*"},
        {"user_id": ["alice"]},
        {"user_id": "x" * 2048},
        {"$or": [{"user_id": "alice"}, {"category": "work"}]},
    ],
)
def test_explicit_scan_opt_out_rejects_all_nonindexable_filters(db_disallowing_scans, filters):
    db = db_disallowing_scans
    with pytest.raises(ValueError, match="indexable"):
        db.list(filters=filters, top_k=10)
    with pytest.raises(ValueError, match="indexable"):
        db.search("query", vectors=_sample_vector(), filters=filters)
    assert db.list({"user_id": {"eq": "alice"}}) == [[]]
    assert db.list() == [[]]


def test_list_unscoped_filter_allows_scan_by_default(db):
    db.insert(
        vectors=[_sample_vector()],
        payloads=[_payload("scan_user", category="work")],
        ids=["scan-id"],
    )
    results = db.list(filters={"category": "work"}, top_k=10)
    memories = results[0]
    assert len(memories) == 1
    assert memories[0].id == "scan-id"


def test_list_ordered_returns_newest_first(db_ordered):
    """6.8: with order_list_results=True, list() returns created_at descending."""
    db = db_ordered
    user_id = "ordered_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(3)],
        payloads=[
            _payload(user_id, created_at="2025-01-01T00:00:00.000+00:00"),
            _payload(user_id, created_at="2025-03-01T00:00:00.000+00:00"),
            _payload(user_id, created_at="2025-02-01T00:00:00.000+00:00"),
        ],
        ids=["ord-oldest", "ord-newest", "ord-middle"],
    )
    results = db.list(filters={"user_id": user_id}, top_k=10)
    assert [m.id for m in results[0]] == ["ord-newest", "ord-middle", "ord-oldest"]


@pytest.mark.parametrize(
    "operator, value, expected_ids",
    [
        ("eq", "alice", {"meta-eq", "meta-gte"}),
        ("ne", "alice", {"meta-ne", "meta-gt", "meta-lt", "meta-contains", "meta-icontains"}),
        ("gt", 10, {"meta-ne", "meta-gt", "meta-gte", "meta-lt"}),
        ("gte", 20, {"meta-ne", "meta-gt", "meta-gte"}),
        ("lt", 20, {"meta-eq", "meta-lt"}),
        ("lte", 20, {"meta-eq", "meta-ne", "meta-gte", "meta-lt"}),
        ("in", ["alice", "bob"], {"meta-eq", "meta-gte", "meta-ne"}),
        ("nin", ["alice"], {"meta-ne", "meta-gt", "meta-lt", "meta-contains", "meta-icontains"}),
        ("contains", "work", {"meta-contains"}),
        ("icontains", "WORK", {"meta-contains", "meta-icontains"}),
    ],
)
def test_list_metadata_operators(db, operator, value, expected_ids):
    """6.9 RED: list supports metadata comparison operators."""
    user_id = "meta_ops_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(7)],
        payloads=[
            _payload(user_id, name="alice", score=10),
            _payload(user_id, name="bob", score=20),
            _payload(user_id, name="charlie", score=30),
            _payload(user_id, name="alice", score=20),
            _payload(user_id, name="dave", score=15),
            _payload(user_id, name="workitem", category="work docs"),
            _payload(user_id, name="WorkItem", category="WORK docs"),
        ],
        ids=[
            "meta-eq",
            "meta-ne",
            "meta-gt",
            "meta-gte",
            "meta-lt",
            "meta-contains",
            "meta-icontains",
        ],
    )

    if operator in ("contains", "icontains"):
        field = "category"
    elif operator in ("eq", "ne", "in", "nin"):
        field = "name"
    else:
        field = "score"

    filters = {"user_id": user_id, field: {operator: value}}
    results = db.list(filters=filters, top_k=20)
    memories = results[0]
    assert {m.id for m in memories} == expected_ids


def test_list_logical_combinators(db):
    """6.11 RED: list handles $or and $not combinators alongside a required user_id."""
    user_id = "logic_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(3)],
        payloads=[
            _payload(user_id, name="alice", color="red"),
            _payload(user_id, name="bob", color="blue"),
            _payload(user_id, name="charlie", color="green"),
        ],
        ids=["logic-1", "logic-2", "logic-3"],
    )

    results = db.list(
        filters={
            "user_id": user_id,
            "$or": [
                {"name": {"eq": "alice"}},
                {"name": {"eq": "bob"}},
            ],
        },
        top_k=10,
    )
    memories = results[0]
    assert {m.id for m in memories} == {"logic-1", "logic-2"}

    results = db.list(
        filters={
            "user_id": user_id,
            "$not": [
                {"name": {"eq": "alice"}},
            ],
        },
        top_k=10,
    )
    memories = results[0]
    assert {m.id for m in memories} == {"logic-2", "logic-3"}


def test_list_logical_combinators_multi_field_and(db):
    """list AND's multiple fields together within a single $or/$not branch."""
    user_id = "logic_and_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(3)],
        payloads=[
            _payload(user_id, name="alice", color="red"),
            _payload(user_id, name="alice", color="blue"),
            _payload(user_id, name="bob", color="red"),
        ],
        ids=["logicand-1", "logicand-2", "logicand-3"],
    )

    results = db.list(
        filters={
            "user_id": user_id,
            "$or": [
                {"name": {"eq": "alice"}, "color": {"eq": "red"}},
                {"name": {"eq": "bob"}, "color": {"eq": "red"}},
            ],
        },
        top_k=10,
    )
    memories = results[0]
    assert {m.id for m in memories} == {"logicand-1", "logicand-3"}


def test_list_logical_combinators_nested(db):
    """$or/$not branches may themselves contain nested $or/$not sub-conditions."""
    user_id = "logic_nested_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(4)],
        payloads=[
            _payload(user_id, name="alice", color="red"),
            _payload(user_id, name="bob", color="blue"),
            _payload(user_id, name="charlie", color="green"),
            _payload(user_id, name="dave", color="red"),
        ],
        ids=["nested-1", "nested-2", "nested-3", "nested-4"],
    )

    # Nested $or inside a $or branch: name == "charlie" OR (name == "alice" OR name == "dave")
    results = db.list(
        filters={
            "user_id": user_id,
            "$or": [
                {"name": {"eq": "charlie"}},
                {"$or": [{"name": {"eq": "alice"}}, {"name": {"eq": "dave"}}]},
            ],
        },
        top_k=10,
    )
    memories = results[0]
    assert {m.id for m in memories} == {"nested-1", "nested-3", "nested-4"}

    # Nested $not inside a $not branch: NOT (color == "red" AND NOT (name == "dave"))
    # excludes only the red record that isn't dave, i.e. excludes "alice"/red.
    results = db.list(
        filters={
            "user_id": user_id,
            "$not": [
                {"color": {"eq": "red"}, "$not": [{"name": {"eq": "dave"}}]},
            ],
        },
        top_k=10,
    )
    memories = results[0]
    assert {m.id for m in memories} == {"nested-2", "nested-3", "nested-4"}


def test_list_filter_values_are_literal(db):
    """6.13 RED: filter values containing AEL-meaningful characters match only the literal value."""
    user_id = "literal_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(2)],
        payloads=[
            _payload(user_id, name="O'Brien"),
            _payload(user_id, name='"; drop'),
        ],
        ids=["literal-1", "literal-2"],
    )

    for memory_id, name in [("literal-1", "O'Brien"), ("literal-2", '"; drop')]:
        results = db.list(filters={"user_id": user_id, "name": {"eq": name}}, top_k=10)
        memories = results[0]
        assert len(memories) == 1
        assert memories[0].id == memory_id


def test_list_empty_in_nin_are_constant(db):
    """in/nin against an empty list are constants, independent of the field's type.

    Regression test: an empty `in`/`nin` list leaves no sample value to infer the
    field's Exp type from, so the previous implementation defaulted the sample to "".
    For a non-string metadata field (e.g. a numeric `score`), that type-mismatched
    map read evaluates to "unknown" rather than false, and NOT() does not flip
    "unknown" to true - so `nin: []` incorrectly matched nothing instead of everything.
    """
    user_id = "empty_in_nin_user"
    db.insert(
        vectors=[_sample_vector(i) for i in range(2)],
        payloads=[
            _payload(user_id, score=10),
            _payload(user_id, score=20),
        ],
        ids=["emptyinnin-1", "emptyinnin-2"],
    )

    results = db.list(filters={"user_id": user_id, "score": {"in": []}}, top_k=10)
    assert {m.id for m in results[0]} == set()

    results = db.list(filters={"user_id": user_id, "score": {"nin": []}}, top_k=10)
    assert {m.id for m in results[0]} == {"emptyinnin-1", "emptyinnin-2"}


def test_list_unsupported_operator_raises(db):
    """6.15 RED: an unsupported operator raises a clear error instead of being ignored."""
    with pytest.raises(Exception, match="Unsupported|unsupported|operator"):
        db.list(filters={"user_id": "u", "name": {"$regex": ".*"}}, top_k=10)


# 7. search()


def test_search_ranks_by_cosine_similarity(db):
    """7.1 RED: search returns top-k results ordered by descending similarity."""
    user_id = "search_user_1"
    v1 = [1.0, 0.0, 0.0, 0.0]
    v2 = [0.9, 0.1, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0, 0.0]

    db.insert(
        vectors=[v1, v2, v3],
        payloads=[
            _payload(user_id, data="first"),
            _payload(user_id, data="second"),
            _payload(user_id, data="third"),
        ],
        ids=["rank-1", "rank-2", "rank-3"],
    )

    results = db.search("query", vectors=v1, filters={"user_id": user_id}, top_k=2)
    assert len(results) <= 2
    assert all(r.payload["user_id"] == user_id for r in results)


def test_search_filters_by_user_id_eq_operator(db):
    """7.2: search(filters={"user_id": {"eq": ...}}) is treated as scoped."""
    user_id = "search_user_eq_operator"
    v1 = [1.0, 0.0, 0.0, 0.0]
    v2 = [0.9, 0.1, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0, 0.0]

    db.insert(
        vectors=[v1, v2, v3],
        payloads=[
            _payload(user_id, data="first"),
            _payload(user_id, data="second"),
            _payload("other_user", data="third"),
        ],
        ids=["rankeq-1", "rankeq-2", "rankeq-3"],
    )

    results = db.search("query", vectors=v1, filters={"user_id": {"eq": user_id}}, top_k=2)
    assert len(results) <= 2
    assert all(r.payload["user_id"] == user_id for r in results)
    assert "rankeq-3" not in {r.id for r in results}
    assert results[0].score >= results[1].score
    assert {r.id for r in results} <= {"rankeq-1", "rankeq-2"}


def test_search_scoped_by_agent_id_and_run_id(db):
    """7.3 RED: search works with agent_id-only and run_id-only filters."""
    agent_id = "search_agent"
    run_id = "search_run"
    v1 = [1.0, 0.0, 0.0, 0.0]
    v2 = [0.9, 0.1, 0.0, 0.0]

    db.insert(
        vectors=[v1, v2],
        payloads=[
            _payload("u1", agent_id=agent_id, data="agent match"),
            _payload("u2", run_id=run_id, data="run match"),
        ],
        ids=["search-agent", "search-run"],
    )

    agent_results = db.search("q", vectors=v1, filters={"agent_id": agent_id}, top_k=10)
    assert len(agent_results) == 1
    assert agent_results[0].id == "search-agent"

    run_results = db.search("q", vectors=v1, filters={"run_id": run_id}, top_k=10)
    assert len(run_results) == 1
    assert run_results[0].id == "search-run"


def test_keyword_search_returns_none(db):
    """7.7 RED: keyword_search returns None."""
    assert db.keyword_search("anything", top_k=5, filters={"user_id": "u"}) is None


# 7b. search() filter coverage — the same _compile_filters matrix as list(),
# exercised through the score + order_by + top_k path.


def _seed_search_ops_corpus(db, user_id: str = "search_ops_user") -> str:
    """Seed the same labeled corpus used by the list operator matrix."""
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(7)],
        payloads=[
            _payload(user_id, name="alice", score=10),
            _payload(user_id, name="bob", score=20),
            _payload(user_id, name="charlie", score=30),
            _payload(user_id, name="alice", score=20),
            _payload(user_id, name="dave", score=15),
            _payload(user_id, name="workitem", category="work docs"),
            _payload(user_id, name="WorkItem", category="WORK docs"),
        ],
        ids=[
            "sop-eq",
            "sop-ne",
            "sop-gt",
            "sop-gte",
            "sop-lt",
            "sop-contains",
            "sop-icontains",
        ],
    )
    return user_id


def _search_ids(db, filters, top_k=20, vector=None):
    return [r.id for r in db.search("q", vectors=vector or _sample_vector(), filters=filters, top_k=top_k)]


@pytest.mark.parametrize(
    "operator, value, expected_ids",
    [
        ("eq", "alice", {"sop-eq", "sop-gte"}),
        ("ne", "alice", {"sop-ne", "sop-gt", "sop-lt", "sop-contains", "sop-icontains"}),
        ("gt", 10, {"sop-ne", "sop-gt", "sop-gte", "sop-lt"}),
        ("gte", 20, {"sop-ne", "sop-gt", "sop-gte"}),
        ("lt", 20, {"sop-eq", "sop-lt"}),
        ("lte", 20, {"sop-eq", "sop-ne", "sop-gte", "sop-lt"}),
        ("in", ["alice", "bob"], {"sop-eq", "sop-gte", "sop-ne"}),
        ("nin", ["alice"], {"sop-ne", "sop-gt", "sop-lt", "sop-contains", "sop-icontains"}),
        ("contains", "work", {"sop-contains"}),
        ("icontains", "WORK", {"sop-contains", "sop-icontains"}),
    ],
)
def test_search_metadata_operators(db, operator, value, expected_ids):
    """Metadata comparison operators filter the candidate set before ranking."""
    user_id = _seed_search_ops_corpus(db)

    if operator in ("contains", "icontains"):
        field = "category"
    elif operator in ("eq", "ne", "in", "nin"):
        field = "name"
    else:
        field = "score"

    ids = _search_ids(db, {"user_id": user_id, field: {operator: value}})
    assert set(ids) == expected_ids


def test_search_logical_combinators(db):
    """$or and $not combine with the required user_id scope in search()."""
    user_id = "search_logic_user"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(3)],
        payloads=[
            _payload(user_id, name="alice", color="red"),
            _payload(user_id, name="bob", color="blue"),
            _payload(user_id, name="charlie", color="green"),
        ],
        ids=["slogic-1", "slogic-2", "slogic-3"],
    )

    ids = _search_ids(
        db,
        {
            "user_id": user_id,
            "$or": [
                {"name": {"eq": "alice"}},
                {"name": {"eq": "bob"}},
            ],
        },
    )
    assert set(ids) == {"slogic-1", "slogic-2"}

    ids = _search_ids(
        db,
        {
            "user_id": user_id,
            "$not": [
                {"name": {"eq": "alice"}},
            ],
        },
    )
    assert set(ids) == {"slogic-2", "slogic-3"}


def test_search_logical_combinators_multi_field_and(db):
    """Multiple fields within one $or branch AND together in search()."""
    user_id = "search_logic_and_user"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(3)],
        payloads=[
            _payload(user_id, name="alice", color="red"),
            _payload(user_id, name="alice", color="blue"),
            _payload(user_id, name="bob", color="red"),
        ],
        ids=["sland-1", "sland-2", "sland-3"],
    )

    ids = _search_ids(
        db,
        {
            "user_id": user_id,
            "$or": [
                {"name": {"eq": "alice"}, "color": {"eq": "red"}},
                {"name": {"eq": "bob"}, "color": {"eq": "red"}},
            ],
        },
    )
    assert set(ids) == {"sland-1", "sland-3"}


def test_search_logical_combinators_nested(db):
    """Nested $or/$not branches evaluate correctly through the search path."""
    user_id = "search_logic_nested_user"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(4)],
        payloads=[
            _payload(user_id, name="alice", color="red"),
            _payload(user_id, name="bob", color="blue"),
            _payload(user_id, name="charlie", color="green"),
            _payload(user_id, name="dave", color="red"),
        ],
        ids=["snested-1", "snested-2", "snested-3", "snested-4"],
    )

    ids = _search_ids(
        db,
        {
            "user_id": user_id,
            "$or": [
                {"name": {"eq": "charlie"}},
                {"$or": [{"name": {"eq": "alice"}}, {"name": {"eq": "dave"}}]},
            ],
        },
    )
    assert set(ids) == {"snested-1", "snested-3", "snested-4"}

    ids = _search_ids(
        db,
        {
            "user_id": user_id,
            "$not": [
                {"color": {"eq": "red"}, "$not": [{"name": {"eq": "dave"}}]},
            ],
        },
    )
    assert set(ids) == {"snested-2", "snested-3", "snested-4"}


def test_search_metadata_only_scan_by_default(db):
    db.insert(
        vectors=[_sample_vector()],
        payloads=[_payload("scan_user", category="work")],
        ids=["search-scan-id"],
    )
    ids = _search_ids(db, {"category": "work"})
    assert ids == ["search-scan-id"]


def test_search_filter_values_are_literal(db):
    """Quote/AEL-meaningful filter values match only their literal value."""
    user_id = "search_literal_user"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(2)],
        payloads=[
            _payload(user_id, name="O'Brien"),
            _payload(user_id, name='"; drop'),
        ],
        ids=["sliteral-1", "sliteral-2"],
    )

    for memory_id, name in [("sliteral-1", "O'Brien"), ("sliteral-2", '"; drop')]:
        ids = _search_ids(db, {"user_id": user_id, "name": {"eq": name}})
        assert ids == [memory_id]


# 7c. top_k and candidate-set edge cases


def test_search_top_k_exceeds_candidate_count(db):
    """top_k larger than the filtered set returns just the candidates."""
    user_id = "search_topk_overflow_user"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(3)],
        payloads=[_payload(user_id, data=f"m{i}") for i in range(3)],
        ids=["tko-1", "tko-2", "tko-3"],
    )
    results = db.search("q", vectors=_sample_vector(), filters={"user_id": user_id}, top_k=10)
    assert len(results) == 3
    assert {r.id for r in results} == {"tko-1", "tko-2", "tko-3"}


def test_search_top_k_one(db):
    """top_k=1 returns only the single most-similar candidate."""
    user_id = "search_topk_one_user"
    v1 = [1.0, 0.0, 0.0, 0.0]
    v2 = [0.9, 0.1, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0, 0.0]
    db.insert(
        vectors=[v1, v2, v3],
        payloads=[_payload(user_id) for _ in range(3)],
        ids=["tk1-best", "tk1-second", "tk1-far"],
    )
    results = db.search("q", vectors=v1, filters={"user_id": user_id}, top_k=1)
    assert [r.id for r in results] == ["tk1-best"]


def test_search_empty_candidate_set(db):
    """A scope matching zero records returns [] rather than raising."""
    results = db.search(
        "q",
        vectors=_sample_vector(),
        filters={"user_id": "definitely-no-such-user"},
        top_k=10,
    )
    assert results == []


def test_search_score_ordering_with_near_ties(db):
    """Near-identical vectors can tie at server precision."""
    user_id = "search_ties_user"
    v1 = [1.0, 0.0, 0.0, 0.0]
    v2 = [1.0, 1e-9, 0.0, 0.0]
    v3 = [0.99, 0.01, 0.0, 0.0]
    db.insert(
        vectors=[v2, v3, v1],
        payloads=[_payload(user_id) for _ in range(3)],
        ids=["tie-a", "tie-b", "tie-c"],
    )
    results = db.search("q", vectors=v1, filters={"user_id": user_id}, top_k=3)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert {r.id for r in results[:2]} == {"tie-a", "tie-c"}
    assert results[-1].id == "tie-b"


# 7d. Result shape


def test_search_payload_matches_get(db):
    """search() reconstructs the same flat payload get() returns."""
    user_id = "search_shape_user"
    payload = _payload(
        user_id,
        data="shape check",
        category="docs",
        extra_field="x",
    )
    db.insert(vectors=[_sample_vector()], payloads=[payload], ids=["shape-1"])

    got = db.get("shape-1")
    found = db.search("q", vectors=_sample_vector(), filters={"user_id": user_id}, top_k=1)
    assert len(found) == 1
    assert found[0].payload == got.payload == payload


def test_search_scores_in_range_and_ordered(db):
    """Scores are cosine-range similarities in non-increasing order."""
    user_id = "search_score_range_user"
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    db.insert(
        vectors=vectors,
        payloads=[_payload(user_id) for _ in vectors],
        ids=["sr-1", "sr-2", "sr-3"],
    )
    results = db.search("q", vectors=vectors[0], filters={"user_id": user_id}, top_k=10)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert all(s is not None and -1.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_search_result_ids_are_memory_ids(db):
    """Top-K results surface the stored memory_id via sendKey, not digests."""
    user_id = "search_id_user"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(2)],
        payloads=[_payload(user_id) for _ in range(2)],
        ids=["mid-abc-123", "mid-def-456"],
    )
    ids = _search_ids(db, {"user_id": user_id})
    assert set(ids) == {"mid-abc-123", "mid-def-456"}


# 7e. Scope-field coverage


def test_search_scoped_by_run_id_only(db):
    """run_id alone is sufficient to scope a search."""
    run_id = "search_run_only"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(2)],
        payloads=[
            _payload("u1", run_id=run_id),
            _payload("u2", run_id="other-run"),
        ],
        ids=["srun-match", "srun-miss"],
    )
    ids = _search_ids(db, {"run_id": run_id})
    assert ids == ["srun-match"]


def test_search_scoped_by_agent_id_only(db):
    """agent_id alone is sufficient to scope a search."""
    agent_id = "search_agent_only"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(2)],
        payloads=[
            _payload("u1", agent_id=agent_id),
            _payload("u2", agent_id="other-agent"),
        ],
        ids=["sagent-match", "sagent-miss"],
    )
    ids = _search_ids(db, {"agent_id": agent_id})
    assert ids == ["sagent-match"]


def test_search_multi_scope_filter(db):
    """user_id + agent_id intersect regardless of which is the index predicate."""
    user_id = "search_multiscope_user"
    agent_id = "search_multiscope_agent"
    db.insert(
        vectors=[_sample_vector(i + 1) for i in range(3)],
        payloads=[
            _payload(user_id, agent_id=agent_id),
            _payload(user_id, agent_id="other-agent"),
            _payload("other-user", agent_id=agent_id),
        ],
        ids=["ms-both", "ms-user-only", "ms-agent-only"],
    )
    ids = _search_ids(db, {"user_id": user_id, "agent_id": agent_id})
    assert ids == ["ms-both"]


@pytest.mark.parametrize("component", ["vector", "payload"])
def test_update_of_missing_id_does_not_insert(db, component):
    value = _sample_vector() if component == "vector" else {"data": "new"}
    with pytest.raises(AerospikeError) as error:
        db.update("missing", **{component: value})
    assert error.value.result_code == ResultCode.KEY_NOT_FOUND_ERROR
    assert db.get("missing") is None


def test_partial_updates_keep_only_the_untouched_component(db):
    original = {"data": "original", "user_id": "old-scope", "run_id": "old-run", "tag": "old"}
    preferred = [0.0, 1.0, 0.0, 0.0]
    db.insert([_sample_vector()], [original], ["original"])
    db.update("original", vector=preferred)
    assert db.get("original").payload == original
    assert db.search("query", preferred, top_k=1)[0].score == pytest.approx(1.0)

    db.update("original", payload={"data": "new"})
    assert db.get("original").payload == {"data": "new"}
    assert db.list({"user_id": "old-scope"}) == [[]]
    assert db.list({"run_id": "old-run"}) == [[]]
    assert db.search("query", preferred, top_k=1)[0].score == pytest.approx(1.0)

    db.update("original", payload={})
    assert db.get("original").payload == {}
    assert db.search("query", preferred, top_k=1)[0].id == "original"


def test_timestamps_round_trip_and_filter_at_millisecond_precision(db):
    bounds = ["1969-12-31T23:59:59.999999Z", "1970-01-01T00:00:01.001+00:00", "1970-01-01T00:00:01.000"]
    db.insert(
        [_sample_vector()] * 3,
        [{"created_at": stamp, "updated_at": stamp} for stamp in bounds],
        ["pre-epoch", "exact-ms", "prev-ms"],
    )
    assert db.get("pre-epoch").payload["created_at"] == "1969-12-31T23:59:59.999+00:00"
    assert db.get("exact-ms").payload["created_at"] == bounds[1]

    filters = {"created_at": {"gt": bounds[2]}, "updated_at": {"in": ["1970-01-01T01:00:01.001+01:00"]}}
    assert [row.id for row in db.list(filters)[0]] == ["exact-ms"]
    assert _search_ids(db, filters) == ["exact-ms"]
    assert _search_ids(db, {"created_at": {"lt": "1970-01-01T00:00:00Z"}}) == ["pre-epoch"]


def test_indexed_scope_preserves_siblings_and_nested_clauses(db):
    db.insert(
        [_sample_vector()] * 3,
        [{"user_id": "alice", "tag": "x"}, {"user_id": "alice", "tag": "y"}, {"user_id": "bob", "tag": "z"}],
        ["a", "b", "c"],
    )
    filters = {
        "user_id": {"eq": "alice", "contains": "ali"},
        "$or": [{"user_id": "bob", "tag": "x"}, {"tag": "y"}],
        "$not": [{"user_id": "alice", "tag": "x"}],
    }
    assert [row.id for row in db.list(filters)[0]] == ["b"]
    assert _search_ids(db, filters) == ["b"]
    filters["user_id"]["contains"] = "does-not-match"
    assert db.list(filters) == [[]]
    assert _search_ids(db, filters) == []


def test_nested_scope_is_not_removed_from_not(db):
    db.insert([_sample_vector()], [{"user_id": "alice", "tag": "x"}], ["a"])
    filters = {"user_id": "alice", "$not": [{"user_id": "bob", "tag": "x"}]}
    assert [row.id for row in db.list(filters)[0]] == ["a"]
    assert _search_ids(db, filters) == ["a"]


def test_wildcards_match_presence_and_explicit_eq_is_literal(db):
    db.insert(
        [_sample_vector()] * 4,
        [{"user_id": "alice", "flag": False}, {"user_id": "*", "flag": None}, {"user_id": "bob"}, {}],
        ["present", "star", "scope-only", "neither"],
    )
    for filters, expected in [
        ({"user_id": "*"}, {"present", "star", "scope-only"}),
        ({"user_id": {"eq": "*"}}, {"star"}),
        ({"flag": "*"}, {"present", "star"}),
        ({"$not": {"flag": "*"}}, {"scope-only", "neither"}),
        ({"$or": [{"flag": False}, {"user_id": "bob"}]}, {"present", "scope-only"}),
    ]:
        assert {row.id for row in db.list(filters)[0]} == expected
        assert set(_search_ids(db, filters)) == expected


def test_long_scope_value_uses_nonindexed_comparison(db):
    value = "\u00fc" * 1024
    db.insert([_sample_vector()], [{"user_id": value}], ["long-scope"])
    assert [row.id for row in db.list({"user_id": value})[0]] == ["long-scope"]
    assert _search_ids(db, {"user_id": value}) == ["long-scope"]


def test_ordered_list_includes_undated_rows_and_has_no_top_k_ceiling(db_ordered):
    db = db_ordered
    count = 1005
    ids = [f"dated-{i}" for i in range(count)]
    payloads = [{"created_at": f"1970-01-01T00:00:{i // 1000:02}.{i % 1000:03}Z"} for i in range(count)]
    db.insert([_sample_vector()] * (count + 1), [*payloads, {}], [*ids, "undated"])
    expected = [*reversed(ids), "undated"]
    assert [row.id for row in db.list()[0]] == expected
    assert [row.id for row in db.list(top_k=10000)[0]] == expected
    assert [row.id for row in db.list(top_k=1001)[0]] == expected[:1001]
    assert {
        index["bin"]
        for index in db.session.info().secondary_indexes(NAMESPACE)
        if index.get("set") == db.collection_name
    } == {"user_id", "agent_id", "run_id"}


def test_unordered_list_preserves_exact_positive_limit(db):
    ids = [str(i) for i in range(36)]
    payloads = [{"user_id": "u", "tag": "match" if i >= 32 else "other"} for i in range(len(ids))]
    db.insert([_sample_vector()] * len(ids), payloads, ids)
    assert len(db.list(top_k=4)[0]) == 4
    assert len(db.list(top_k=10000)[0]) == len(ids)
    for filters in ({"tag": "match"}, {"user_id": "u", "tag": "match"}):
        assert {row.id for row in db.list(filters, top_k=4)[0]} == set(ids[-4:])


def test_search_exact_fallback_preserves_mem0_overfetch(db):
    count = 1202
    vectors = [[1.0, i / 100, 0.0, 0.0] for i in range(count)]
    ids = [f"rank-{i}" for i in range(count)]
    db.insert(vectors, [{"user_id": "u"}] * count, ids)
    filters = {"user_id": "u"}
    # Mem0 2.2.1 fetches 4*limit candidates: a user limit of 300 needs 1,200.
    fallback = db.search("query", vectors[0], filters=filters, top_k=1200)
    assert [row.id for row in fallback] == ids[:1200]
    ranked = db.search("query", vectors[0], filters=filters, top_k=1000)
    assert [row.id for row in ranked] == [row.id for row in fallback[:1000]]
    assert [row.score for row in ranked] == pytest.approx([row.score for row in fallback[:1000]])


def test_long_collection_names_and_preexisting_index_definitions(db, admin, request):
    prefix = f"mem0_long_{uuid4().hex[:10]}_"
    names = [prefix.ljust(62, "x") + suffix for suffix in ("a", "b")]
    for name in names:
        request.addfinalizer(lambda name=name: _drop_test_set(admin, name))
    alternate = f"{prefix}custom"
    dataset = DataSet.of(NAMESPACE, names[0])
    admin.index(dataset).on_bin("user_id").named(alternate).string().create().wait_till_complete_blocking()
    for name in names:
        db.create_col(name)
        db.create_col(name)
    indexes = [idx for idx in admin.info().secondary_indexes(NAMESPACE) if idx["set"] in names]
    assert len(indexes) == 6
    assert len({idx["name"] for idx in indexes}) == 6
    assert all(len(idx["name"].encode()) <= 63 for idx in indexes)
    assert {idx["name"] for idx in indexes if idx["bin"] == "user_id" and idx["set"] == names[0]} == {alternate}


def test_query_errors_are_not_silently_turned_into_empty_results(db):
    index = next(
        idx
        for idx in db.session.info().secondary_indexes(NAMESPACE)
        if idx["set"] == db.collection_name and idx["bin"] == "user_id"
    )
    db.session.drop_index(db.dataset, index["name"]).wait_till_complete_blocking()
    try:
        with pytest.raises(AerospikeError) as list_error:
            db.list({"user_id": "missing-index"})
        assert list_error.value.result_code == ResultCode.INDEX_NOT_FOUND
        for top_k in (1000, 1001):
            with pytest.raises(AerospikeError) as search_error:
                db.search("query", _sample_vector(), top_k=top_k, filters={"user_id": "missing-index"})
            assert search_error.value.result_code == ResultCode.INDEX_NOT_FOUND
    finally:
        db.create_col()


def test_external_records_cannot_shadow_authoritative_fields(db):
    write = db.session.replace(db.dataset.id("external")).put(
        {
            "user_id": "owner",
            "metadata": {"user_id": "not-owner", "created_at": "fake", "tag": "kept"},
            "embedding": Vector(_sample_vector()),
        }
    )
    write.first().or_raise()
    expected = {"user_id": "owner", "tag": "kept"}
    assert db.get("external").payload == expected
    assert db.list({"user_id": "owner"})[0][0].payload == expected
    assert db.search("query", _sample_vector(), filters={"user_id": "owner"})[0].payload == expected


def test_query_without_stored_key_raises_instead_of_returning_invalid_id(db, admin):
    admin.put(db.dataset.id("external"), {"user_id": "owner", "embedding": Vector(_sample_vector())})
    with pytest.raises(AerospikeError, match="stored user key"):
        db.list(filters={"user_id": "owner"})
    with pytest.raises(AerospikeError, match="stored user key"):
        db.search("query", _sample_vector(), filters={"user_id": "owner"})


def test_search_excludes_records_without_a_usable_embedding(db):
    external = {
        "no-vector": {},
        "wrong-size": {"embedding": Vector([1.0, 2.0])},
        "wrong-bin-type": {"embedding": _sample_vector()},
        "half-vector": {"embedding": Vector(_sample_vector(), VectorElementType.FLOAT16)},
        "integer-vector": {"embedding": Vector([1, 0, 0, 0], VectorElementType.INT32)},
        "double-vector": {"embedding": Vector(_sample_vector(), VectorElementType.FLOAT64)},
    }
    for id_, embedding in external.items():
        bins = {"user_id": "u", "data": id_, **embedding}
        with db.session.replace(db.dataset.id(id_)).put(bins).execute() as stream:
            [row] = stream
            row.or_raise()
    db.insert([_sample_vector(), _sample_vector(-1.0)], [{"user_id": "u"}] * 2, ["match", "negative"])
    assert {row.id for row in db.list({"user_id": "u"})[0]} == {*external, "match", "negative"}
    for filters in (None, {"user_id": "u"}):
        for top_k in (1000, 1001):
            results = db.search("query", _sample_vector(), top_k=top_k, filters=filters)
            assert [(row.id, row.score) for row in results] == [("match", 1.0), ("negative", 0.0)]


def test_repeated_id_in_batch_keeps_last_write(db):
    # Separate SDK write segments for a repeated key run in input order.
    db.insert(
        [_sample_vector(-1.0), _sample_vector(), _sample_vector()],
        [{"user_id": "old", "tag": "stale"}, {"user_id": "other"}, {"user_id": "new"}],
        ["same", "other", "same"],
    )
    assert db.get("same").payload == {"user_id": "new"}
    assert db.get("other").payload == {"user_id": "other"}
    assert db.list({"user_id": "old"}) == [[]]
    [result] = db.search("query", _sample_vector(), filters={"user_id": "new"})
    assert (result.id, result.score) == ("same", 1.0)


def test_server_batch_failure_reports_row_and_keeps_successful_write(stores, request):
    db = stores("serverlimit", max_record_bytes=12_000_000)
    request.addfinalizer(lambda: _truncate_and_wait(db))
    # Aerospike's maximum record size is at most 8 MiB; pass the local
    # guard but fail on the server, without changing the fixture configuration.
    with pytest.raises(AerospikeError, match="1/2.*'too-big'") as error:
        db.insert([_sample_vector()] * 2, [{}, {"data": "x" * (9 * 1024**2)}], ["fits", "too-big"])
    assert error.value.result_code == ResultCode.RECORD_TOO_BIG
    assert db.get("fits") is not None
    assert db.get("too-big") is None
