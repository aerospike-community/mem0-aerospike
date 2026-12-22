"""Runtime registration of the Aerospike vector-store provider with mem0ai.

Mem0 has no public vector-store plugin API. Its config validator constructs
the config module's import path, and its factory uses a class-path registry.
Alias the existing package modules without executing them a second time.
"""

import re
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

PROVIDER = "aerospike"
CONFIG_MODULE_NAME = "mem0.configs.vector_stores.aerospike"
STORE_MODULE_NAME = "mem0.vector_stores.aerospike"
CONFIG_CLASS_NAME = "AerospikeConfig"
STORE_CLASS_PATH = "mem0.vector_stores.aerospike.AerospikeDB"


def _check_registration(registry: dict, expected: str, registry_name: str):
    if PROVIDER in registry and registry[PROVIDER] != expected:
        raise ImportError(
            f"mem0-aerospike cannot register provider {PROVIDER!r}: {registry_name} already maps it "
            f"to {registry[PROVIDER]!r} (expected {expected!r}). Another package may have claimed this provider name."
        )


def _config_registry() -> dict:
    """Return the mutable provider->config-class dict behind `VectorStoreConfig._provider_configs`.

    In pydantic v2 the underscore-prefixed class attribute becomes a
    `ModelPrivateAttr`; each instance deep-copies its `default`, so mutating
    the default dict registers the provider for all future instances. On
    versions where it is a plain class attribute, mutate it directly.
    """
    from mem0.vector_stores.configs import VectorStoreConfig

    attr = VectorStoreConfig.__private_attributes__.get("_provider_configs")
    if attr is not None and isinstance(getattr(attr, "default", None), dict):
        return attr.default
    attr = getattr(VectorStoreConfig, "_provider_configs", None)
    if isinstance(attr, dict):
        return attr
    raise ImportError(
        "mem0-aerospike cannot find a mutable VectorStoreConfig._provider_configs registry "
        "on this mem0ai version; mem0ai internals may have changed."
    )


# mem0ai versions this package has been tested against. The registration shim
# depends on mem0ai internals (`VectorStoreConfig._provider_configs`,
# `VectorStoreFactory.provider_to_class`, and the hardcoded
# `mem0.configs.vector_stores.<provider>` / `mem0.vector_stores.<provider>`
# module paths), so out-of-range versions raise instead of failing silently.
MEM0AI_MIN = (2, 0, 0)
MEM0AI_MAX_EXCLUSIVE = (3, 0, 0)
SUPPORTED_MEM0AI_RANGE = ">=2.0.0,<3.0.0"


def _parse_version(value: str) -> tuple:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", value)
    if not match:
        raise ImportError(
            f"mem0-aerospike could not parse the installed mem0ai version {value!r}; "
            f"supported range is {SUPPORTED_MEM0AI_RANGE}."
        )
    return tuple(int(part) for part in match.groups())


def check_mem0ai_version() -> str:
    """Return the installed mem0ai version, or raise ImportError if unsupported."""
    try:
        installed = version("mem0ai")
    except PackageNotFoundError as e:
        raise ImportError("mem0-aerospike requires the 'mem0ai' package. Install it with: pip install mem0ai") from e

    parsed = _parse_version(installed)
    if not (MEM0AI_MIN <= parsed < MEM0AI_MAX_EXCLUSIVE):
        raise ImportError(
            f"mem0-aerospike supports mem0ai {SUPPORTED_MEM0AI_RANGE} but found {installed}. "
            "mem0ai internals may have changed; refusing to register the Aerospike provider."
        )
    return installed


def register_aerospike():
    """Alias and register the provider only after all host slots pass preflight."""
    check_mem0ai_version()

    from mem0.utils.factory import VectorStoreFactory

    config_registry = _config_registry()
    factory_registry = VectorStoreFactory.provider_to_class
    _check_registration(config_registry, CONFIG_CLASS_NAME, "VectorStoreConfig._provider_configs")
    _check_registration(factory_registry, STORE_CLASS_PATH, "VectorStoreFactory.provider_to_class")

    aliases = []
    for alias in (CONFIG_MODULE_NAME, STORE_MODULE_NAME):
        module = import_module(alias.replace("mem0.", "mem0_aerospike.", 1))
        parent_name, _, name = alias.rpartition(".")
        parent = import_module(parent_name)
        if sys.modules.get(alias, module) is not module or vars(parent).get(name, module) is not module:
            raise ImportError(f"mem0-aerospike cannot register: {alias!r} already refers to another module")
        aliases.append((alias, module, parent, name))

    for alias, module, parent, name in aliases:
        sys.modules[alias] = module
        setattr(parent, name, module)
    config_registry[PROVIDER] = CONFIG_CLASS_NAME
    factory_registry[PROVIDER] = STORE_CLASS_PATH
