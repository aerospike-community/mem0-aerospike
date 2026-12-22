"""Registration tests: import mem0_aerospike aliases canonical provider modules and
mutates mem0ai registries so provider="aerospike" resolves."""

import sys
from importlib import import_module
from types import ModuleType

import pytest
from mem0.utils.factory import VectorStoreFactory
from mem0.vector_stores.base import VectorStoreBase
from mem0.vector_stores.configs import VectorStoreConfig

import mem0_aerospike
from mem0_aerospike import patch
from mem0_aerospike.configs.vector_stores import aerospike as canonical_config
from mem0_aerospike.vector_stores import aerospike as canonical_store


def test_module_aliases_share_canonical_identity():
    assert import_module(patch.CONFIG_MODULE_NAME) is canonical_config
    assert import_module(patch.STORE_MODULE_NAME) is canonical_store
    assert canonical_store.AerospikeDB.keyword_search is VectorStoreBase.keyword_search


def test_provider_config_registry_contains_aerospike():
    registry = patch._config_registry()
    assert registry["aerospike"] == "AerospikeConfig"


def test_factory_registry_contains_aerospike():
    assert VectorStoreFactory.provider_to_class["aerospike"] == "mem0.vector_stores.aerospike.AerospikeDB"


def test_registration_is_idempotent():
    before = dict(patch._config_registry())
    factory_before = dict(VectorStoreFactory.provider_to_class)
    mem0_aerospike.register_aerospike()
    mem0_aerospike.register_aerospike()
    assert patch._config_registry() == before
    assert VectorStoreFactory.provider_to_class == factory_before


def test_config_validation_resolves_aerospike_config():
    cfg = VectorStoreConfig(
        provider="aerospike",
        config={"namespace": "test", "collection_name": "mem0", "embedding_model_dims": 1536},
    )
    from mem0.configs.vector_stores.aerospike import AerospikeConfig

    assert isinstance(cfg.config, AerospikeConfig)


def test_import_path_resolves_via_mem0_namespace():
    # The exact __import__ path mem0ai uses internally.
    module = __import__("mem0.configs.vector_stores.aerospike", fromlist=["AerospikeConfig"])
    assert hasattr(module, "AerospikeConfig")
    store_module = __import__("mem0.vector_stores.aerospike", fromlist=["AerospikeDB"])
    assert hasattr(store_module, "AerospikeDB")


def test_conflict_detection_config_registry():
    registry = patch._config_registry()
    original = registry["aerospike"]
    try:
        registry["aerospike"] = "SomeOtherConfig"
        with pytest.raises(ImportError, match="already maps it"):
            mem0_aerospike.register_aerospike()
    finally:
        registry["aerospike"] = original


def test_conflict_detection_factory_registry():
    original = VectorStoreFactory.provider_to_class["aerospike"]
    try:
        VectorStoreFactory.provider_to_class["aerospike"] = "some.other.Class"
        with pytest.raises(ImportError, match="already maps it"):
            mem0_aerospike.register_aerospike()
    finally:
        VectorStoreFactory.provider_to_class["aerospike"] = original


@pytest.mark.parametrize("conflict", ["factory", "module", "parent"])
def test_registration_conflict_leaves_all_other_slots_unchanged(monkeypatch, conflict):
    config_registry = patch._config_registry()
    factory_registry = VectorStoreFactory.provider_to_class
    monkeypatch.delitem(config_registry, patch.PROVIDER)
    monkeypatch.delitem(factory_registry, patch.PROVIDER)
    parents = [import_module(name.rpartition(".")[0]) for name in (patch.CONFIG_MODULE_NAME, patch.STORE_MODULE_NAME)]
    for parent, alias in zip(parents, (patch.CONFIG_MODULE_NAME, patch.STORE_MODULE_NAME)):
        monkeypatch.delattr(parent, patch.PROVIDER)
        monkeypatch.delitem(sys.modules, alias)

    foreign = ModuleType("other_aerospike")
    if conflict == "factory":
        monkeypatch.setitem(factory_registry, patch.PROVIDER, "other.Class")
    elif conflict == "module":
        monkeypatch.setitem(sys.modules, patch.STORE_MODULE_NAME, foreign)
    else:
        monkeypatch.setattr(parents[-1], patch.PROVIDER, foreign, raising=False)

    with pytest.raises(ImportError, match="already"):
        mem0_aerospike.register_aerospike()

    assert patch.PROVIDER not in config_registry
    assert factory_registry.get(patch.PROVIDER) == ("other.Class" if conflict == "factory" else None)
    assert patch.CONFIG_MODULE_NAME not in sys.modules
    assert sys.modules.get(patch.STORE_MODULE_NAME) is (foreign if conflict == "module" else None)
    assert not hasattr(parents[0], patch.PROVIDER)
    assert getattr(parents[1], patch.PROVIDER, None) is (foreign if conflict == "parent" else None)
