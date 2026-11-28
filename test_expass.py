import cv2
import numpy as np

import facedetection as fd


def test_import_does_not_start_the_menu():
    # Importing used to call welcome() and wait for input.
    assert callable(fd.welcome)


def test_face_images_skips_non_image_files():
    files = fd.face_images()
    assert "readme.md" not in files
    assert all(f.lower().endswith(fd.IMAGE_EXTENSIONS) for f in files)


def test_training_with_no_images_returns_false(tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "face_dir", str(tmp_path))
    assert fd.training() is False


def test_training_and_prediction_on_saved_images(tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "face_dir", str(tmp_path))
    rng = np.random.default_rng(0)
    patterns = {1: rng.integers(0, 255, (60, 60), dtype=np.uint8),
                2: rng.integers(0, 255, (60, 60), dtype=np.uint8)}
    for label, base in patterns.items():
        for i in range(3):
            noisy = np.clip(base + rng.integers(-5, 5, base.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(tmp_path / f"{label}_person{label}_{i + 1}.jpg"), noisy)
    (tmp_path / "readme.md").write_text("not an image")

    assert fd.training() is True
    guessed, _ = fd.recognizer.predict(patterns[2])
    assert guessed == 2
