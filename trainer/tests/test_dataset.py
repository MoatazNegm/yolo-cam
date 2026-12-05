import pytest

from app.dataset import validate_dataset
from conftest import make_dataset


def test_good_dataset(tmp_path):
    r = validate_dataset(make_dataset(tmp_path / "d"))
    assert r["ok"], r["errors"]
    assert r["names"] == ["bottle", "cup"]
    c = r["counts"]
    assert c["train_images"] == 4 and c["train_background"] == 1 and c["per_class"]["cup"] == {"train": 3, "val": 3}


@pytest.mark.parametrize("bad,needle", [
    ("no_val_class", "validation instances"), ("coords", "outside 0..1"), ("degenerate", "degenerate"),
    ("class_id", "not in names"), ("no_yaml", "data.yaml missing"), ("no_images", "no images")])
def test_bad_datasets(tmp_path, bad, needle):
    r = validate_dataset(make_dataset(tmp_path / "d", bad=bad))
    assert not r["ok"] and any(needle in e for e in r["errors"]), r["errors"]
