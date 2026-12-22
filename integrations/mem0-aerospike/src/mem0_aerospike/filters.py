from datetime import datetime, timedelta, timezone
from math import isfinite

from aerospike_sdk import Exp, ExpType, MapReturnType, StringWriteFlags

# Fixed bins for Mem0's core fields. Everything else goes in one metadata map.
CORE_STRING_FIELDS = ("data", "hash", "user_id", "agent_id", "run_id", "text_lemmatized", "attributed_to")
TIMESTAMP_FIELDS = ("created_at", "updated_at")
SCOPE_FIELDS = ("user_id", "agent_id", "run_id")
EMBEDDING_BIN = "embedding"
METADATA_BIN = "metadata"
PAYLOAD_BINS = (*CORE_STRING_FIELDS, *(f"{field}_ms" for field in TIMESTAMP_FIELDS), METADATA_BIN)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_COMPARISONS = {"eq": Exp.eq, "ne": Exp.ne, "gt": Exp.gt, "gte": Exp.ge, "lt": Exp.lt, "lte": Exp.le}
_OPERATORS = {*_COMPARISONS, "in", "nin", "contains", "icontains"}


def _iso_to_epoch_ms(value: str) -> int:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = dt - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000


def _epoch_ms_to_iso(ms: int) -> str:
    return (_EPOCH + timedelta(milliseconds=ms)).isoformat(timespec="milliseconds")


def _exp_type_for(value):
    if isinstance(value, bool):
        return ExpType.BOOL
    if isinstance(value, int) and -(2**63) <= value < 2**63:
        return ExpType.INT
    if isinstance(value, float) and isfinite(value):
        return ExpType.FLOAT
    if isinstance(value, str):
        return ExpType.STRING
    raise ValueError(f"Unsupported filter value type or range: {value!r}")


def _field_expr(key, value_type):
    if key in CORE_STRING_FIELDS:
        return Exp.string_bin(key)
    if key in TIMESTAMP_FIELDS:
        return Exp.int_bin(f"{key}_ms")
    return Exp.map_get_by_key(MapReturnType.VALUE, value_type, Exp.string_val(key), Exp.map_bin(METADATA_BIN), [])


def _field_exists(key):
    if key in CORE_STRING_FIELDS:
        return Exp.bin_exists(key)
    if key in TIMESTAMP_FIELDS:
        return Exp.bin_exists(f"{key}_ms")
    count = Exp.map_get_by_key(MapReturnType.COUNT, ExpType.INT, Exp.string_val(key), Exp.map_bin(METADATA_BIN), [])
    return Exp.and_([Exp.bin_exists(METADATA_BIN), Exp.gt(count, Exp.int_val(0))])


def _filter_operand(key, value):
    if key in TIMESTAMP_FIELDS:
        try:
            return _iso_to_epoch_ms(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid ISO-8601 timestamp for filter field {key!r}: {value!r}") from exc
    if key in CORE_STRING_FIELDS and not isinstance(value, str):
        raise ValueError(f"filter field {key!r} requires a string operand")
    return value


def _compile_operator(key, op, value):
    if op not in _OPERATORS:
        raise ValueError(f"Unsupported filter operator {op!r} for field {key!r}; expected one of {sorted(_OPERATORS)}")
    if op in ("in", "nin"):
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"filter operator {op!r} for field {key!r} requires a list or tuple")
        if not value:
            return Exp.bool_val(op == "nin")
        operands = [_filter_operand(key, item) for item in value]
        value_type = _exp_type_for(operands[0])
        if any(_exp_type_for(item) != value_type for item in operands[1:]):
            raise ValueError(f"filter operator {op!r} for field {key!r} requires operands of the same type")
        expr = Exp.in_list(_field_expr(key, value_type), Exp.val(operands))
        return Exp.not_(expr) if op == "nin" else expr
    if op in ("contains", "icontains"):
        if key in TIMESTAMP_FIELDS or not isinstance(value, str):
            raise ValueError(f"filter operator {op!r} requires a string field and operand, got field {key!r}")
        field = _field_expr(key, ExpType.STRING)
        if op == "icontains":
            field = Exp.string_lower(int(StringWriteFlags.DEFAULT), field)
            value = value.lower()
        return Exp.string_contains(Exp.string_val(value), field)
    value = _filter_operand(key, value)
    return _COMPARISONS[op](_field_expr(key, _exp_type_for(value)), Exp.val(value))


def _and(clauses):
    return clauses[0] if len(clauses) == 1 else Exp.and_(clauses)


def compile_filters(filters):
    """Compile Mem0 clauses to bound SDK expressions; never interpolate values into AEL."""
    if filters is None:
        return None
    if not isinstance(filters, dict):
        raise ValueError("filters must be a dictionary")
    if not filters:
        return None

    clauses = []
    for key, value in filters.items():
        if not isinstance(key, str) or not key:
            raise ValueError("filter fields must be nonempty strings")
        if key in ("$or", "$not"):
            conditions = value if isinstance(value, (list, tuple)) else [value]
            if not conditions or any(not isinstance(branch, dict) or not branch for branch in conditions):
                raise ValueError(f"{key} requires one or more nonempty filter dictionaries")
            branches = [compile_filters(branch) for branch in conditions]
            combined = branches[0] if len(branches) == 1 else Exp.or_(branches)
            clauses.append(Exp.not_(combined) if key == "$not" else combined)
        elif key.startswith("$"):
            raise ValueError(f"Unsupported logical filter {key!r}")
        elif isinstance(value, dict):
            if not value:
                raise ValueError(f"filter field {key!r} requires at least one operator")
            clauses.append(_and([_compile_operator(key, op, operand) for op, operand in value.items()]))
        elif isinstance(value, (list, tuple)):
            clauses.append(_compile_operator(key, "in", value))
        elif isinstance(value, str) and value == "*":
            # PGVector-style wildcard: existence, not equality with a literal '*'.
            clauses.append(_field_exists(key))
        else:
            clauses.append(_compile_operator(key, "eq", value))
    return _and(clauses)
