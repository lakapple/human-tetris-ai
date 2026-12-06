import json
from pathlib import Path

import numpy as np
import tensorflowjs as tfjs
from PIL import Image

MODEL_DIR = Path("./models/iteration_1")
TEST_DIR = Path("./test_set")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_teachable_machine_model(model_dir: Path):
    model_json = model_dir / "model.json"
    metadata_path = model_dir / "metadata.json"

    model = tfjs.converters.load_keras_model(str(model_json))

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    labels = metadata["labels"]
    return model, labels


def preprocess_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)
        arr = (arr / 127.5) - 1.0
        return np.expand_dims(arr, axis=0)


def evaluate_test_set():
    model, labels = load_teachable_machine_model(MODEL_DIR)

    total = 0
    correct = 0
    per_class = {label: {"correct": 0, "total": 0} for label in labels}

    for class_dir in sorted(TEST_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        true_label = class_dir.name
        if true_label not in per_class:
            per_class[true_label] = {"correct": 0, "total": 0}

        for file_path in sorted(class_dir.iterdir()):
            if (
                not file_path.is_file()
                or file_path.suffix.lower() not in IMAGE_EXTENSIONS
            ):
                continue

            x = preprocess_image(file_path)
            probs = model.predict(x, verbose=0)[0]
            best_idx = int(np.argmax(probs))
            predicted_label = labels[best_idx]

            is_match = predicted_label == true_label
            total += 1
            per_class[true_label]["total"] += 1

            if is_match:
                correct += 1
                per_class[true_label]["correct"] += 1

    overall_acc = (correct / total * 100.0) if total > 0 else 0.0
    print(f"Overall Accuracy: {correct}/{total} ({overall_acc:.2f}%)")

    for label, stats in per_class.items():
        if stats["total"] > 0:
            acc_str = f"{stats['correct'] / stats['total'] * 100.0:.2f}%"
        else:
            acc_str = "N/A"
        print(f"  {label}: {stats['correct']}/{stats['total']} ({acc_str})")


if __name__ == "__main__":
    evaluate_test_set()
