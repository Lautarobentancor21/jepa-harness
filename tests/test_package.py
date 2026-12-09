"""Package-level structural checks."""


def test_package_imports():
    import jepa_harness

    assert jepa_harness.__version__ == "0.1.0"
