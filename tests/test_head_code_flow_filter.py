from scripts.head_code_flow import source_keys


def _keys(n):
    """Keys as scripts/head_retrieval.py saves them: two sources whose names share a prefix, plus the shared arrays."""
    return (["uuids", "real"] + [f"retrouvé_{i}" for i in range(n)] + [f"retrouvé_auto_{i}" for i in range(n)]
            + [f"cible_{i}" for i in range(n)])


def test_a_source_counts_only_its_own_numbered_keys():
    keys = _keys(60)
    assert len(source_keys(keys, "retrouvé")) == 60
    assert len(source_keys(keys, "retrouvé_auto")) == 60
    assert len(source_keys(keys, "cible")) == 60
    assert not any(k.startswith("retrouvé_auto") for k in source_keys(keys, "retrouvé"))


def test_names_that_are_not_source_n_are_ignored():
    keys = ["retrouvé_1", "retrouvé_x", "retrouvé_1_bis", "retrouvé_", "xretrouvé_2", "généré.1_3"]
    assert source_keys(keys, "retrouvé") == ["retrouvé_1"]
    assert source_keys(keys, "généré.1") == ["généré.1_3"]       # the name is escaped, not read as a pattern
    assert source_keys(keys, "absent") == []
