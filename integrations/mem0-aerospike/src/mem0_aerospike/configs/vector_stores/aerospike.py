import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

_NAMESPACE_NAME = re.compile(r"[a-zA-Z0-9_$-]{1,31}")
_SET_NAME = re.compile(r"[a-zA-Z0-9_$-]{1,63}")


def validate_set_name(name: str) -> str:
    """Require a named set safe to use in Aerospike index and truncate commands."""
    if not isinstance(name, str) or not _SET_NAME.fullmatch(name) or name.lower() == "null":
        raise ValueError("collection_name must be 1-63 ASCII letters, digits, '_', '-' or '$', and not 'null'")
    return name


class AerospikeConfig(BaseModel):
    """Configuration for the Aerospike vector store provider."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    namespace: str = Field("test", description="Aerospike namespace for the vector store")
    collection_name: str = Field("mem0", description="Aerospike set name for the collection")
    embedding_model_dims: int = Field(1536, gt=0, description="Dimensions of the embedding vectors")
    host: str = Field("localhost", description="Aerospike seed host")
    port: int = Field(3000, description="Aerospike seed port")
    hosts: list[tuple[str, int]] | None = Field(
        None,
        description="Aerospike seed nodes as (host, port) pairs for multi-node clusters; overrides host/port when set",
    )
    allow_scans_with_where: bool = Field(
        True,
        description=(
            "Allow filtered list/search queries that do not scope by user_id/agent_id/run_id to fall back to a scan"
        ),
    )
    max_record_bytes: int = Field(
        943718,
        gt=0,
        description="Approximate client-side record size limit in bytes (default ~0.9 MiB)",
    )
    order_list_results: bool = Field(
        False,
        description="Order list() results by created_at descending, with missing timestamps last",
    )

    @field_validator("namespace")
    @classmethod
    def _validate_namespace(cls, value: str) -> str:
        if not _NAMESPACE_NAME.fullmatch(value) or value.lower() == "null":
            raise ValueError("namespace must be 1-31 ASCII letters, digits, '_', '-' or '$', and not 'null'")
        return value

    @field_validator("collection_name")
    @classmethod
    def _validate_collection_name(cls, value: str) -> str:
        return validate_set_name(value)
