"""Validation and failure-path tests that don't require an Aerospike server."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock

import pytest
from aerospike_sdk import DataSet, RecordResult, ResultCode
from aerospike_sdk.exceptions import AerospikeError
from aerospike_sdk.sync.record_stream import RecordStream

from mem0_aerospike.configs.vector_stores.aerospike import AerospikeConfig
from mem0_aerospike.vector_stores import aerospike
from mem0_aerospike.vector_stores.aerospike import AerospikeDB

VECTOR = [1.0, 0.0, 0.0, 0.0]
INVALID_SETS = [None, "", " ", " null ", "null", "a" * 64, "line\nbreak", "\u00e9", "dot.dot"]


@pytest.fixture
def cluster(mocker):
    instance = MagicMock()
    instance.create_session.return_value.info.return_value.secondary_indexes_per_node.return_value = {"node": []}
    mocker.patch.object(aerospike, "ClusterDefinition").return_value.connect.return_value = instance
    return instance


@pytest.fixture
def db(cluster):
    with AerospikeDB("test", "unit_test", 4) as instance:
        yield instance


@pytest.mark.parametrize("name", INVALID_SETS)
def test_invalid_collection_fails_before_connection(cluster, name):
    with pytest.raises(ValueError, match="collection_name"):
        AerospikeConfig(collection_name=name)
    with pytest.raises(ValueError, match="collection_name"):
        AerospikeDB("test", name, 4)
    aerospike.ClusterDefinition.assert_not_called()


@pytest.mark.parametrize("name", [None, "", " ", "NULL", "a" * 32, "caf\u00e9", "with.dot"])
def test_invalid_namespace_fails_before_connection(cluster, name):
    with pytest.raises(ValueError, match="namespace"):
        AerospikeConfig(namespace=name)
    with pytest.raises(ValueError, match="namespace"):
        AerospikeDB(name, "unit_test", 4)
    aerospike.ClusterDefinition.assert_not_called()


def test_namespace_accepts_documented_characters_and_max_length():
    name = "App_2-$".ljust(31, "a")
    assert AerospikeConfig(namespace=name).namespace == name


@pytest.mark.parametrize("name", INVALID_SETS)
def test_invalid_collection_is_never_truncated(db, name):
    db.dataset = DataSet.of("test", name)
    with pytest.raises(ValueError, match="collection_name"):
        db.delete_col()
    aerospike.ClusterDefinition.assert_not_called()


def test_first_use_closes_unsupported_cluster(db, cluster):
    cluster.supports_query_top_k.return_value = False
    with pytest.raises(RuntimeError, match="server 8.2.1"):
        db.col_info()
    cluster.create_session.assert_not_called()
    cluster.close.assert_called_once()


def test_first_use_closes_connection_on_index_failure_and_can_retry(db, cluster):
    failing = MagicMock()
    status = failing.create_session.return_value.info.return_value.secondary_indexes_per_node
    status.side_effect = AerospikeError("cannot list indexes")
    connect = aerospike.ClusterDefinition.return_value.connect
    connect.side_effect = [failing, cluster]

    with pytest.raises(AerospikeError, match="cannot list indexes"):
        db.col_info()
    failing.close.assert_called_once()
    assert db._cluster is None and db._session is None

    assert db.session is cluster.create_session.return_value
    assert connect.call_count == 2
    cluster.close.assert_not_called()
    db.close()
    cluster.close.assert_called_once()


def test_concurrent_first_use_waits_for_indexes_and_shares_connection(db, cluster):
    aerospike.ClusterDefinition.assert_not_called()
    session = cluster.create_session.return_value
    task = session.index.return_value.on_bin.return_value.named.return_value.string.return_value.create.return_value
    waiting, release, second_started = Event(), Event(), Event()

    def wait_for_build():
        waiting.set()
        assert release.wait(5)

    def second_operation():
        second_started.set()
        return db.session

    task.wait_till_complete_blocking.side_effect = wait_for_build
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(lambda: db.session)
        try:
            assert waiting.wait(5)
            assert db._cluster is None and db._session is None
            second = workers.submit(second_operation)
            assert second_started.wait(5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.05)
        finally:
            release.set()
        assert first.result(timeout=5) is second.result(timeout=5) is session

    aerospike.ClusterDefinition.return_value.connect.assert_called_once()
    cluster.create_session.assert_called_once()
    assert task.wait_till_complete_blocking.call_count == 3


def test_create_col_on_unused_store_builds_indexes_once(db, cluster):
    db.create_col()

    aerospike.ClusterDefinition.return_value.connect.assert_called_once()
    assert cluster.create_session.return_value.index.call_count == 3


@pytest.mark.parametrize("create_raced", [False, True], ids=["already-building", "index-found"])
def test_create_col_waits_for_existing_index_on_all_nodes(db, mocker, create_raced):
    def index(bin_name, state="RW"):
        return {
            "name": f"custom_{bin_name}",
            "namespace": "test",
            "set": "unit_test",
            "bin": bin_name,
            "type": "string",
            "index_type": "default",
            "state": state,
        }

    other = [index("user_id"), index("agent_id")]
    ready = [*other, index("run_id")]
    building = {"node1": ready, "node2": [*other, index("run_id", "WO")]}
    snapshots = [building, {"node1": ready, "node2": ready}]
    create = db.session.index.return_value.on_bin.return_value.named.return_value.string.return_value.create
    create.reset_mock()
    if create_raced:
        snapshots.insert(0, {"node1": other, "node2": other})
        create.side_effect = AerospikeError("already exists", result_code=ResultCode.INDEX_FOUND)

    status = db.session.info.return_value.secondary_indexes_per_node
    status.reset_mock()
    status.side_effect = snapshots
    delay = mocker.patch.object(aerospike, "sleep")

    db.create_col()

    delay.assert_called_once()
    assert status.call_count == len(snapshots)
    assert create.call_count == int(create_raced)


def test_close_is_idempotent_and_prevents_reconnect(db, cluster):
    assert db.client is None
    aerospike.ClusterDefinition.assert_not_called()
    db.col_info()
    assert db.client is cluster
    db.close()
    assert db.client is None
    db.close()
    cluster.close.assert_called_once()
    with pytest.raises(RuntimeError, match="store is closed"):
        db.col_info()
    aerospike.ClusterDefinition.return_value.connect.assert_called_once()


def test_unused_context_does_not_connect_or_reopen(cluster):
    with AerospikeDB("test", "unit_test", 4) as db:
        aerospike.ClusterDefinition.assert_not_called()
    db.close()
    with pytest.raises(RuntimeError, match="store is closed"):
        db.create_col()
    aerospike.ClusterDefinition.assert_not_called()
    cluster.close.assert_not_called()


def test_batch_failure_reports_each_failed_key_and_uncertain_outcome(db):
    first = RecordResult(key=db.dataset.id("first"), record=None, result_code=ResultCode.RECORD_TOO_BIG, in_doubt=False)
    second = RecordResult(key=db.dataset.id("second"), record=None, result_code=ResultCode.TIMEOUT, in_doubt=True)
    write = MagicMock()
    write.replace.return_value = write.put.return_value = write.never_expire.return_value = write
    write.execute.return_value = RecordStream(iter([first, second]))
    db.session.replace.return_value = write

    with pytest.raises(AerospikeError, match="2/2.*'first'.*'second'") as error:
        db.insert([VECTOR, VECTOR], ids=["first", "second"])

    assert error.value.result_code == ResultCode.RECORD_TOO_BIG
    assert error.value.in_doubt is True


def test_update_propagates_an_error_row(db):
    write = MagicMock()
    write.put.return_value = write.never_expire.return_value = write
    write.execute.return_value = RecordStream(
        iter([RecordResult(key=db.dataset.id("id"), record=None, result_code=ResultCode.TIMEOUT)])
    )
    db.session.update.return_value = write
    with pytest.raises(AerospikeError) as error:
        db.update("id", vector=VECTOR)
    assert error.value.result_code == ResultCode.TIMEOUT


@pytest.mark.parametrize("vector", [[], [1], [float("nan")] * 4, [1e39] * 4, ["1"] * 4, None])
def test_invalid_insert_vector_does_not_write(db, vector):
    with pytest.raises(ValueError, match="vector"):
        db.insert([vector], ids=["id"])
    aerospike.ClusterDefinition.assert_not_called()


def test_invalid_update_and_search_vectors_fail_before_dispatch(db):
    with pytest.raises(ValueError, match="dimensions"):
        db.update("id", vector=[1])
    with pytest.raises(ValueError, match="dimensions"):
        db.search("q", [1])
    aerospike.ClusterDefinition.assert_not_called()


def test_zero_has_empty_result_and_negative_limit_is_invalid(db):
    assert db.list(top_k=0) == [[]]
    assert db.search("q", VECTOR, top_k=0) == []
    with pytest.raises(ValueError, match="top_k"):
        db.list(top_k=-1)
    with pytest.raises(ValueError, match="top_k"):
        db.search("q", VECTOR, top_k=-1)
    aerospike.ClusterDefinition.assert_not_called()
