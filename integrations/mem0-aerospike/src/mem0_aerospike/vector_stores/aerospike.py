import json
import logging
from hashlib import sha256
from heapq import nlargest
from math import isfinite
from operator import itemgetter
from threading import Lock
from time import monotonic, sleep

from aerospike_sdk import (
    Behavior,
    BinDataType,
    DataSet,
    ErrorStrategy,
    Exp,
    Filter,
    Host,
    Order,
    ResultCode,
    Vector,
    VectorDistanceMetric,
    VectorElementType,
)
from aerospike_sdk.exceptions import AerospikeError
from aerospike_sdk.policy import Settings
from aerospike_sdk.sync import Cluster, ClusterDefinition, Session
from mem0.vector_stores.base import VectorStoreBase

from mem0_aerospike.configs.vector_stores.aerospike import AerospikeConfig, validate_set_name
from mem0_aerospike.filters import (
    CORE_STRING_FIELDS,
    EMBEDDING_BIN,
    METADATA_BIN,
    PAYLOAD_BINS,
    SCOPE_FIELDS,
    TIMESTAMP_FIELDS,
    _epoch_ms_to_iso,
    _iso_to_epoch_ms,
    compile_filters,
)
from mem0_aerospike.models import MemoryResult

logger = logging.getLogger(__name__)

MAX_TOP_K = 1000
MAX_INDEX_NAME_BYTES = 63
INDEX_STRING_LIMIT = 2048  # Equality predicates must be strictly shorter.
_CORE_FIELDS = {*CORE_STRING_FIELDS, *TIMESTAMP_FIELDS}
_SCORE_BIN = "score"


def _index_name(collection, field):
    name = f"{collection}_{field}_idx"
    if len(name) <= MAX_INDEX_NAME_BYTES:
        return name
    suffix = f"_{sha256(name.encode()).hexdigest()[:16]}_{field}_idx"
    return collection[: MAX_INDEX_NAME_BYTES - len(suffix)] + suffix


def _check_limit(top_k, *, allow_none=False):
    if allow_none and top_k is None:
        return
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")


def _created_at_order_key(pair):
    created = pair[1].get("created_at_ms")
    return (created is not None, created)


class AerospikeDB(VectorStoreBase):
    """Aerospike-backed vector store that connects on the first SDK operation."""

    def __init__(
        self,
        namespace: str,
        collection_name: str,
        embedding_model_dims: int,
        host: str = "localhost",
        port: int = 3000,
        hosts: list[tuple[str, int]] | None = None,
        allow_scans_with_where: bool = True,
        max_record_bytes: int = 943718,
        order_list_results: bool = False,
    ):
        config = AerospikeConfig(
            namespace=namespace,
            collection_name=collection_name,
            embedding_model_dims=embedding_model_dims,
            host=host,
            port=port,
            hosts=hosts,
            allow_scans_with_where=allow_scans_with_where,
            max_record_bytes=max_record_bytes,
            order_list_results=order_list_results,
        )
        self.namespace = config.namespace
        self.collection_name = config.collection_name
        self.embedding_model_dims = config.embedding_model_dims
        self.host, self.port, self.hosts = config.host, config.port, config.hosts
        self.allow_scans_with_where = config.allow_scans_with_where
        self.max_record_bytes = config.max_record_bytes
        self.order_list_results = config.order_list_results
        self.dataset = DataSet.of(self.namespace, self.collection_name)

        # Mem0 constructs stores synchronously even inside AsyncMemory; it
        # dispatches their blocking operations to worker threads.
        self._connection_lock = Lock()
        self._cluster: Cluster | None = None
        self._session: Session | None = None
        self._closed = False

    @property
    def client(self) -> Cluster | None:
        """Expose the existing cluster for Mem0 reset without connecting."""
        return self._cluster

    @property
    def session(self) -> Session:
        """Return the SDK session, connecting and preparing scope indexes on first access."""
        return self._ensure_session()

    def _ensure_session(self, *, ensure_indexes_for: str | None = None) -> Session:
        with self._connection_lock:
            if self._closed:
                raise RuntimeError("Aerospike store is closed")
            if self._session is None:
                self._cluster, self._session = self._connect(ensure_indexes_for)
            elif ensure_indexes_for is not None:
                self._ensure_scope_indexes(self._session, ensure_indexes_for)
            return self._session

    def _connect(self, ensure_indexes_for: str | None) -> tuple[Cluster, Session]:
        seeds = self.hosts or [(self.host, self.port)]
        logger.debug("Connecting to Aerospike seeds %s", seeds)
        cluster = ClusterDefinition(hosts=[Host(host, port) for host, port in seeds]).connect()
        try:
            if not (cluster.supports_vector() and cluster.supports_query_top_k()):
                raise RuntimeError("Aerospike requires vector bins and Top-K on all nodes (server 8.2.1 or newer)")
            # Queries need the stored user key, not just the Aerospike digest.
            behavior = Behavior.DEFAULT.derive_with_changes("mem0-aerospike", writes=Settings(send_key=True))
            session = cluster.create_session(behavior)
            self._ensure_scope_indexes(session, self.collection_name)
            if ensure_indexes_for is not None and ensure_indexes_for != self.collection_name:
                self._ensure_scope_indexes(session, ensure_indexes_for)
        except BaseException:
            try:
                cluster.close()
            except Exception:
                logger.exception("Failed to close Aerospike cluster after initialization error")
            raise
        return cluster, session

    def close(self) -> None:
        """Permanently close this store without opening an unused connection."""
        with self._connection_lock:
            self._closed = True
            if self._cluster is not None:
                self._cluster.close()
                self._cluster = None
                self._session = None

    def __enter__(self) -> "AerospikeDB":
        return self

    def __exit__(self, *exc):
        self.close()

    # -- Collection lifecycle --------------------------------------------------

    def create_col(self, name=None, vector_size=None, distance=None):
        """Ensure this set's three scalar string scope indexes exist.

        ``vector_size`` and ``distance`` are compatibility arguments; there is
        no vector index. Search uses the configured dimensions and cosine similarity.
        """
        collection = validate_set_name(self.collection_name if name is None else name)
        self._ensure_session(ensure_indexes_for=collection)

    def _ensure_scope_indexes(self, session: Session, collection: str) -> None:
        dataset = DataSet.of(self.namespace, collection)
        info = session.info()
        indexes = info.secondary_indexes_per_node(self.namespace)

        def matches(index, field):
            return (
                index.get("namespace") == self.namespace
                and index.get("set") == collection
                and index.get("bin") == field
                and index.get("type") == "string"
                and index.get("index_type") == "default"
                and index.get("context") in (None, "", "null")
            )

        def exists(indexes, field):
            return any(matches(index, field) for node_indexes in indexes.values() for index in node_indexes)

        for field in SCOPE_FIELDS:
            if not exists(indexes, field):
                index_name = _index_name(collection, field)
                try:
                    task = session.index(dataset).on_bin(field).named(index_name).string().create()
                except AerospikeError as exc:
                    if exc.result_code != ResultCode.INDEX_FOUND:
                        raise
                    # Somebody else may have created it since the initial read.
                    indexes = info.secondary_indexes_per_node(self.namespace)
                    if not exists(indexes, field):
                        raise
                else:
                    task.wait_till_complete_blocking()
                    continue

            # An existing index has no build task we can wait on. Poll readiness
            # per node: a cluster-wide deduplicated list can hide a WO index.
            deadline = monotonic() + 60
            while not indexes or not all(
                any(matches(index, field) and index.get("state") == "RW" for index in node_indexes)
                for node_indexes in indexes.values()
            ):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise AerospikeError(
                        f"Timed out waiting for {self.namespace}.{collection} scope index on {field!r}",
                        result_code=ResultCode.TIMEOUT,
                    )
                sleep(min(0.25, remaining))
                indexes = info.secondary_indexes_per_node(self.namespace)

    def list_cols(self):
        """Return the names of all sets (collections) in the namespace."""
        return [s.name for s in self.session.info().sets(self.namespace)]

    def delete_col(self):
        """Truncate this set, never the enclosing namespace."""
        validate_set_name(self.dataset.set_name)
        if self.dataset != DataSet.of(self.namespace, self.collection_name):
            raise ValueError("refusing to truncate a dataset other than this store's collection")
        self.session.truncate(self.dataset)

    def reset(self):
        """Empty the collection and ensure its scope indexes exist."""
        self.delete_col()
        self.create_col()

    def col_info(self):
        """Return ``{"name", "count"}`` for this collection."""
        detail = self.session.info().set(self.namespace, self.collection_name)
        return {"name": self.collection_name, "count": detail.objects if detail is not None else 0}

    # -- Payload and vector encoding --------------------------------------------

    def _payload_to_bins(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dictionary")
        bins, metadata = {}, {}
        for key, value in payload.items():
            if not isinstance(key, str):
                raise ValueError("payload keys must be strings")
            if key in TIMESTAMP_FIELDS:
                if value is not None:
                    try:
                        bins[f"{key}_ms"] = _iso_to_epoch_ms(value)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError(f"payload field {key!r} requires an ISO-8601 timestamp") from exc
            elif key in CORE_STRING_FIELDS:
                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError(f"payload field {key!r} requires a string")
                    bins[key] = value
            else:
                metadata[key] = value
        bins[METADATA_BIN] = metadata
        return bins

    def _bins_to_payload(self, bins):
        payload = {key: value for key, value in (bins.get(METADATA_BIN) or {}).items() if key not in _CORE_FIELDS}
        for key in CORE_STRING_FIELDS:
            if bins.get(key) is not None:
                payload[key] = bins[key]
        for key in TIMESTAMP_FIELDS:
            ms = bins.get(f"{key}_ms")
            if ms is not None:
                payload[key] = _epoch_ms_to_iso(ms)
        return payload

    def _encode_vector(self, vector):
        if not hasattr(vector, "__len__") or isinstance(vector, (str, bytes, dict)):
            raise ValueError("vector must be a sequence of numbers")
        if len(vector) != self.embedding_model_dims:
            raise ValueError(f"vector has {len(vector)} dimensions; expected {self.embedding_model_dims}")
        try:
            return Vector(vector, VectorElementType.FLOAT32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("vector must contain finite float32 numbers") from exc

    def _check_size(self, payload):
        size = len(json.dumps(payload, default=str).encode("utf-8")) + self.embedding_model_dims * 4
        if size > self.max_record_bytes:
            raise ValueError(f"record size {size} bytes exceeds max_record_bytes ({self.max_record_bytes})")

    def _id_key(self, vector_id):
        if isinstance(vector_id, bool) or not isinstance(vector_id, (str, bytes, int)) or vector_id in ("", b""):
            raise ValueError("id must be a nonempty string or bytes, or an integer")
        return self.dataset.id(vector_id)

    # -- Insert, get, update, delete --------------------------------------------

    def insert(self, vectors, payloads=None, ids=None):
        """Replace existing records in a batch. Failed batches may partially apply."""
        if ids is None:
            raise ValueError("ids is required for insert")
        if len(ids) != len(vectors):
            raise ValueError(f"ids length ({len(ids)}) must match vectors length ({len(vectors)})")
        if payloads is None:
            payloads = [{} for _ in vectors]
        if len(payloads) != len(vectors):
            raise ValueError(f"payloads length ({len(payloads)}) must match vectors length ({len(vectors)})")

        chain = None
        for vector, payload, vector_id in zip(vectors, payloads, ids):
            key = self._id_key(vector_id)
            bins = self._payload_to_bins(payload)
            bins[EMBEDDING_BIN] = self._encode_vector(vector)
            self._check_size(payload)
            chain = (self.session if chain is None else chain).replace(key).put(bins).never_expire()
        if chain is None:
            return
        with chain.execute(on_error=ErrorStrategy.IN_STREAM) as stream:
            results = list(stream)
        failures = [row for row in results if not row.is_ok]
        if failures:
            details = "; ".join(
                f"{row.key.value!r}: {row.server_message or row.exception or row.result_code}" for row in failures
            )
            raise AerospikeError(
                f"batch insert failed for {len(failures)}/{len(ids)} keys: {details}",
                result_code=failures[0].result_code,
                in_doubt=len(results) != len(ids) or any(row.in_doubt for row in failures),
            )
        if len(results) != len(ids):
            raise AerospikeError("batch insert returned a different number of results than keys", in_doubt=True)

    def get(self, vector_id):
        """Fetch one record by id; return None if not found."""
        key = self._id_key(vector_id)
        try:
            record = self.session.get(key)
        except AerospikeError as exc:
            if exc.result_code == ResultCode.KEY_NOT_FOUND_ERROR:
                return None
            raise
        return MemoryResult(id=vector_id, payload=self._bins_to_payload(record.bins))

    def delete(self, vector_id):
        """Delete the record with the given id (already absent is success)."""
        key = self._id_key(vector_id)
        with self.session.delete(key).execute() as stream:
            for row in stream:
                row.or_raise()

    def update(self, vector_id, vector=None, payload=None):
        """Update an existing record, replacing only components supplied by the caller."""
        if vector is None and payload is None:
            return
        bins = {} if payload is None else self._payload_to_bins(payload)
        if vector is not None:
            bins[EMBEDDING_BIN] = self._encode_vector(vector)
        self._check_size({} if payload is None else payload)
        write = self.session.update(self._id_key(vector_id)).put(bins)
        if payload is not None:
            for bin_name in PAYLOAD_BINS:
                if bin_name not in bins:
                    write.remove_bin(bin_name)
        with write.never_expire().execute() as stream:
            row = next(iter(stream), None)
            if row is None:
                raise AerospikeError("update returned no result", in_doubt=True)
            row.or_raise()

    # -- Filtered access -------------------------------------------------------

    def _resolve_scope(self, filters):
        for field in SCOPE_FIELDS:
            condition = (filters or {}).get(field)
            if isinstance(condition, dict):
                value = condition.get("eq")
            else:
                value = None if condition == "*" else condition
            if isinstance(value, str) and 0 < len(value.encode("utf-8")) < INDEX_STRING_LIMIT:
                return field, value
        if filters and not self.allow_scans_with_where:
            raise ValueError(
                "Filtered queries require an indexable user_id, agent_id, or run_id equality "
                "or allow_scans_with_where=True."
            )
        return None, None

    def _query(self, filters):
        expr = compile_filters(filters)
        field, value = self._resolve_scope(filters)
        query = self.session.query(self.dataset)
        if field is not None:
            query = query.filter(Filter.equal(field, value))
        if expr is not None:
            # Keep the entire expression: only the top-level equality is implied
            # by the index filter, not sibling operators or nested scope clauses.
            query = query.where(expr)
        return query

    @staticmethod
    def _query_record(row):
        record = row.record_or_raise()
        if record.key is None or record.key.value in (None, "", b""):
            raise AerospikeError("Aerospike query returned a record without its stored user key; write with send_key")
        return record.key.value, record.bins

    @staticmethod
    def _project_payload(builder):
        for name in PAYLOAD_BINS:
            builder = builder.bin(name).get()
        return builder

    def list(self, filters: dict = None, top_k: int = None):
        """Return ``[results]``, optionally ordered by created_at with missing dates last."""
        _check_limit(top_k, allow_none=True)
        if top_k == 0:
            return [[]]
        # A projection of only bins drops rows that have none of those bins.
        # Keep those records without returning their embedding to the client.
        query = self._query(filters).bin("present").select_from(Exp.bool_val(True))
        query = self._project_payload(query)
        if not self.order_list_results and top_k is not None:
            query = query.limit(top_k)
        with query.execute() as stream:
            records = map(self._query_record, stream)
            if self.order_list_results:
                # Server Top-K requires a value in the sort bin and caps K at
                # 1000. Order the matching stream instead, including undated rows.
                if top_k is None:
                    records = sorted(records, key=_created_at_order_key, reverse=True)
                else:
                    records = nlargest(top_k, records, key=_created_at_order_key)
            return [[MemoryResult(id=key, payload=self._bins_to_payload(bins)) for key, bins in records]]

    def search(self, query, vectors, top_k: int = 5, filters: dict = None):
        """Rank matching vectors by exact cosine similarity, clipping negative scores to zero."""
        _check_limit(top_k)
        if top_k == 0:
            return []
        vector = self._encode_vector(vectors)
        builder = self._query(filters)
        score_expr = Exp.vector_distance(VectorDistanceMetric.COSINE_SIMILARITY, vector, Exp.vector_bin(EMBEDDING_BIN))
        builder = self._project_payload(builder.bin(_SCORE_BIN).select_from(score_expr))
        server_top_k = top_k <= MAX_TOP_K
        if server_top_k:
            builder = builder.order_by(_SCORE_BIN, BinDataType.DOUBLE, Order.DESC).top_k(top_k)

        def scored_record(row):
            key, bins = self._query_record(row)
            score = bins.get(_SCORE_BIN)
            if score is None or not isfinite(score):
                raise AerospikeError("Aerospike vector query returned a missing or nonfinite similarity")
            return score, key, bins

        with builder.execute() as stream:
            ranked = map(scored_record, stream)
            if not server_top_k:
                # Aerospike still computes the exact score; keep only K scored
                # rows client-side to support Mem0's overfetch beyond 1000.
                ranked = nlargest(top_k, ranked, key=itemgetter(0))
            return [
                MemoryResult(id=key, payload=self._bins_to_payload(bins), score=max(0.0, score))
                for score, key, bins in ranked
            ]
