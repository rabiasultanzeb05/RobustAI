import pytest
from PIL import Image
from torchvision import transforms

from robustai.data.dataset import load_labelled_dataset
from robustai.data.imagenet_labels import resolve_label
from robustai.data.validation import sanitize_filename, validate_image_file

CATS = [f"class_{i}" for i in range(1000)]
TF = transforms.Compose([transforms.Resize(32), transforms.CenterCrop(32), transforms.ToTensor()])


def make_img(path, size=(64, 64)):
    Image.new("RGB", size, (120, 50, 200)).save(path)


def make_folder(tmp_path, n=4):
    rows = ["filename,label"]
    for i in range(n):
        make_img(tmp_path / f"img{i}.png")
        rows.append(f"img{i}.png,{i}")
    (tmp_path / "labels.csv").write_text("\n".join(rows), encoding="utf-8")
    return tmp_path


def test_sanitize_filename():
    assert sanitize_filename("../../evil name!.png") == "evil_name_.png"


def test_validate_accepts_good_image(tmp_path):
    make_img(tmp_path / "a.png")
    validate_image_file(tmp_path / "a.png")


def test_validate_rejects_bad_extension(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    with pytest.raises(ValueError):
        validate_image_file(tmp_path / "a.txt")


def test_validate_rejects_corrupt_image(tmp_path):
    (tmp_path / "a.jpg").write_text("not an image")
    with pytest.raises(ValueError):
        validate_image_file(tmp_path / "a.jpg")


def test_validate_rejects_tiny_image(tmp_path):
    make_img(tmp_path / "a.png", (8, 8))
    with pytest.raises(ValueError):
        validate_image_file(tmp_path / "a.png")


def test_resolve_label_variants():
    assert resolve_label("5", CATS) == 5
    assert resolve_label("class_7", CATS) == 7
    assert resolve_label("n01440764", CATS) == 0


def test_resolve_label_errors():
    for bad in ["5000", "nonsense"]:
        with pytest.raises(ValueError):
            resolve_label(bad, CATS)


def test_dataset_loads_correctly(tmp_path):
    ds = load_labelled_dataset(make_folder(tmp_path), TF, CATS)
    assert ds.images.shape == (4, 3, 32, 32)
    assert ds.labels.tolist() == [0, 1, 2, 3]
    assert 0.0 <= float(ds.images.min()) and float(ds.images.max()) <= 1.0


def test_dataset_fingerprint_and_subsample_deterministic(tmp_path):
    folder = make_folder(tmp_path)
    a = load_labelled_dataset(folder, TF, CATS, max_samples=2, seed=1)
    b = load_labelled_dataset(folder, TF, CATS, max_samples=2, seed=1)
    assert len(a.labels) == 2 and a.fingerprint == b.fingerprint


def test_dataset_missing_csv(tmp_path):
    with pytest.raises(ValueError):
        load_labelled_dataset(tmp_path, TF, CATS)


def test_dataset_rejects_path_traversal(tmp_path):
    make_img(tmp_path / "a.png")
    (tmp_path / "labels.csv").write_text("filename,label\n../a.png,1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_labelled_dataset(tmp_path, TF, CATS)