# mem0-aerospike

An Aerospike vector-store provider for [mem0ai](https://github.com/mem0ai/mem0),
packaged as a standalone external plugin. Installing this package alongside
`mem0ai` makes `provider="aerospike"` work in `MemoryConfig` **without any
changes to mem0ai itself**.

## How it works

Mem0 has no public vector-store registration API. Its config validator
imports `mem0.configs.vector_stores.<provider>`, and its store factory uses a
class path from `VectorStoreFactory.provider_to_class`.

On `import mem0_aerospike`, the package:

1. Checks that neither the module aliases nor the provider registry entries
   are owned by another integration.
2. Aliases its existing config and store modules under the Mem0 paths and
   registers `"aerospike"` in both Mem0 registries.

Registration is idempotent; it does not modify installed Mem0 source files.

## Install

```bash
pip install .            # or: pip install mem0-aerospike once published
```

Requires Python 3.11+, `mem0ai>=2.0.0,<3.0.0`, and the released
`aerospike-sdk>=1.1.0,<2.0.0`. Installation resolves both dependencies.
Tested with Mem0 2.2.1, Aerospike SDK 1.1.0, and Aerospike Enterprise
8.2.1.0. Every server node must support both vector bins and Top-K queries
(Aerospike Server 8.2.1+). The provider checks both capabilities before
creating indexes. This version exposes plaintext, unauthenticated connections
only; use them in a trusted development environment.

If upgrading from the preview SDK, upgrade the server first. Preview-written
data and mixed-version clusters were not verified for this release.

## Usage

The helper performs registration for you. These examples use
OpenAI for embeddings and the LLM, so set `OPENAI_API_KEY` before running them.

```python
from mem0_aerospike import create_memory_config
from mem0 import Memory

config = create_memory_config(
    vector_store={
        "namespace": "test",
        "collection_name": "mem0",
        "embedding_model_dims": 1536,
        "host": "localhost",
        "port": 3000,
    },
    llm={"provider": "openai", "config": {"model": "gpt-4o"}},
    embedder={"provider": "openai", "config": {"model": "text-embedding-3-small"}},
)
m = Memory(config=config)
```

The Aerospike store works with both `Memory` and `AsyncMemory`. Creating the
store validates its configuration but does not connect to Aerospike. The first
store operation that needs Aerospike (or direct access to `store.session`)
connects, checks server capabilities, and waits for the scope indexes. Connection
and index errors therefore surface on first use, not on construction.

Direct `MemoryConfig` construction also works, but **import order matters**:
`mem0_aerospike` must be imported before the config is validated.

```python
import mem0_aerospike  # noqa: F401  -- registers the provider
from mem0 import Memory
from mem0.configs.base import MemoryConfig

m = Memory(config=MemoryConfig(vector_store={"provider": "aerospike", "config": {"collection_name": "mem0"}}))
```

## Configuration

`AerospikeConfig` fields (all validated by Pydantic v2, `extra="forbid"`):

| Field | Default | Description |
|-------|---------|-------------|
| `namespace` | `"test"` | Aerospike namespace: 1-31 ASCII letters, digits, `_`, `-`, or `$`; not `null`. |
| `collection_name` | `"mem0"` | Set name: 1-63 ASCII letters, digits, `_`, `-`, or `$`; not `null`. Use at most 54 characters when Mem0 creates a companion `<collection_name>_entities` set. |
| `embedding_model_dims` | `1536` | Required size of inserted, updated, and queried vectors |
| `host` | `"localhost"` | Seed host |
| `port` | `3000` | Seed port |
| `hosts` | `None` | Seed `(host, port)` pairs; overrides `host`/`port` when nonempty |
| `allow_scans_with_where` | `True` | Allow a set scan for filtered queries without a usable scope index. Explicit `False` rejects those queries. |
| `max_record_bytes` | `943718` | Approximate client-side record-size guardrail (~0.9 MiB); the server also enforces its own limit |
| `order_list_results` | `False` | Sort by newest `created_at` first, with undated rows last; applies with and without a limit |

### Query and write behavior

- A top-level literal or `eq` on `user_id`, `agent_id`, or `run_id` can use a
  secondary index when the value is a nonempty string under 2,048 UTF-8 bytes.
  Other predicates still apply. Bare `{"field": "*"}` means the field is
  present; `{"field": {"eq": "*"}}` matches a literal asterisk. The provider
  supports `$or`, `$not`, and scalar comparisons, with like-typed operands for
  `in`/`nin`.
- `created_at` and `updated_at` accept ISO-8601 timestamps, treating naive
  values as UTC. Writes and filter operands are floored to integer milliseconds
  (including before the epoch); read-back uses UTC millisecond precision.
- Search uses exact cosine scoring of all matching candidates, **not ANN**.
  An indexed scope reduces the candidate set. Queries of up to 1,000 hits
  rank on the server. Above that SDK ceiling, the server still computes the
  scores and the provider streams them to keep the exact best *K* locally.
  Negative scores are reported as zero. There is no native keyword search.
- Ordered lists stream the matching rows and rank them locally, without a
  timestamp index or the Top-K ceiling. Unlimited ordered lists hold the
  results in memory to sort them. A limit of `0` returns no rows.
- Re-inserting an ID replaces the entire record, including any old scope
  fields. Repeated IDs in a batch are applied in input order. `update` never
  creates a record: a vector-only update keeps the payload; a supplied payload
  replaces all old payload fields and preserves the vector unless a new one
  is supplied. Writes do not expire. Batch inserts are not transactions; on
  error, some rows may already have succeeded.
- External imports must preserve the user key (`send_key=True` when writing).
  Queries fail if a returned row has no usable ID. Search excludes records
  with missing embeddings, non-vector embedding bins, or vectors of the
  wrong dimensions or an element type other than `FLOAT32`. Query errors
  still propagate.
- `delete_col()` and `reset()` truncate only the configured set. Quiesce
  writers when truncating; the server applies a cutoff and its set counts may
  lag background cleanup. For direct store use, use `with AerospikeDB(...)`
  or call `close()` to release the client. Closing an unused store does not
  connect, and a closed store cannot reconnect. Direct store operations are
  synchronous; use a worker thread for direct SDK operations or for closing a
  connected store from an async caller.

## Tests

```bash
pip install -e '.[dev]'
pytest                  # unit tests only; no server connection

# Use a dedicated 8.2.1+ test server. If you don't already have one:
docker run -d --name mem0-aerospike-test \
  --ulimit nofile=65536:65536 -p 127.0.0.1:3000:3000 \
  aerospike/aerospike-server-enterprise:8.2.1.0

AEROSPIKE_HOST=127.0.0.1 AEROSPIKE_PORT=3000 AEROSPIKE_NAMESPACE=test \
  pytest -m integration
```

The live suite checks both server capabilities and fails if the server is
unavailable. It creates and cleans up its own sets and indexes in the
configured namespace.

## License

Apache-2.0. See `LICENSE` and `NOTICE` (Mem0 attribution).
