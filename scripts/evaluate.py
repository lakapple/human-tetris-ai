import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from google.protobuf import json_format
from PIL import Image

MODEL_DIR = Path("./models/iteration_1")
POSENET_DIR = Path("./models/posenet_mobilenet_075_stride16")
TEST_DIR = Path("./test_set")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_weights_manifest(base_dir: Path, weights_manifest: list[dict]) -> dict[str, np.ndarray]:
    """Load TFJS weightsManifest binary shards into a dict of {weight_name: ndarray}."""
    dtype_map = {
        "float32": np.float32,
        "int32": np.int32,
        "bool": np.bool_,
    }
    weights: dict[str, np.ndarray] = {}
    for group in weights_manifest:
        raw = b"".join((base_dir / rel_path).read_bytes() for rel_path in group["paths"])
        offset = 0
        for spec in group["weights"]:
            dtype = np.dtype(dtype_map[spec["dtype"]])
            shape = spec["shape"]
            num_elems = int(np.prod(shape)) if shape else 1
            nbytes = num_elems * dtype.itemsize
            arr = np.frombuffer(raw, dtype=dtype, count=num_elems, offset=offset).reshape(shape)
            weights[spec["name"]] = arr.copy()
            offset += nbytes
    return weights


def load_posenet_graph(posenet_dir: Path):
    """Load TFJS PoseNet GraphModel into a TensorFlow concrete function."""
    model_json = json.loads((posenet_dir / "model-stride16.json").read_text(encoding="utf-8"))
    weights = load_weights_manifest(posenet_dir, model_json["weightsManifest"])

    graph_def = tf.compat.v1.GraphDef()
    json_format.ParseDict(model_json["modelTopology"], graph_def, ignore_unknown_fields=True)

    for node in graph_def.node:
        if node.op == "Const" and node.name in weights:
            arr = weights[node.name]
            tensor_proto = tf.make_tensor_proto(arr, dtype=arr.dtype, shape=arr.shape)
            node.attr["value"].tensor.CopyFrom(tensor_proto)

    def _import_graph():
        tf.compat.v1.import_graph_def(graph_def, name="")

    wrapped = tf.compat.v1.wrap_function(_import_graph, [])
    return wrapped.prune(
        feeds=wrapped.graph.get_tensor_by_name("sub_2:0"),
        fetches=[
            wrapped.graph.get_tensor_by_name("MobilenetV1/heatmap_2/BiasAdd:0"),
            wrapped.graph.get_tensor_by_name("MobilenetV1/offset_2/BiasAdd:0"),
        ],
    )


def load_pose_classifier(model_dir: Path):
    """Load Teachable Machine Pose classifier head weights and metadata."""
    model_json = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    weights = load_weights_manifest(model_dir, model_json["weightsManifest"])

    labels = metadata["labels"]
    input_res = int(metadata["modelSettings"]["posenet"]["inputResolution"])
    return weights, labels, input_res


def pad_and_resize_image(image_path: Path, target_size: int) -> tf.Tensor:
    """Match @tensorflow-models/posenet padAndResizeTo + MobileNetV1 [-1, 1] normalization."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)

    height, width = arr.shape[:2]
    target_aspect = 1.0
    aspect = height / width

    if aspect < target_aspect:
        pad_t = int(round(0.5 * (target_aspect * width - height)))
        pad_b = pad_t
        pad_l = pad_r = 0
    else:
        pad_l = int(round(0.5 * ((1.0 / target_aspect) * height - width)))
        pad_r = pad_l
        pad_t = pad_b = 0

    tensor = tf.constant(arr, dtype=tf.float32)
    padded = tf.pad(tensor, [[pad_t, pad_b], [pad_l, pad_r], [0, 0]])
    resized = tf.image.resize(padded[tf.newaxis, ...], [target_size, target_size], method="bilinear")
    return (resized / 127.5) - 1.0


def predict_pose_class(posenet_fn, weights: dict[str, np.ndarray], x_img: tf.Tensor) -> np.ndarray:
    """Run PoseNet -> [sigmoid(heatmap), offsets] -> Teachable Machine dense head."""
    heatmap_logits, offsets = posenet_fn(x_img)
    heatmap_scores = tf.sigmoid(heatmap_logits)
    features = tf.concat([heatmap_scores, offsets], axis=-1)
    flat = features.numpy().reshape(1, -1)

    w1 = weights["dense_Dense1/kernel"]
    b1 = weights["dense_Dense1/bias"]
    w2 = weights["dense_Dense2/kernel"]

    hidden = np.maximum(0.0, flat @ w1 + b1)
    logits = hidden @ w2
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return probs[0]


def evaluate_test_set():
    posenet_fn = load_posenet_graph(POSENET_DIR)
    weights, labels, input_res = load_pose_classifier(MODEL_DIR)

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

            x_img = pad_and_resize_image(file_path, input_res)
            probs = predict_pose_class(posenet_fn, weights, x_img)
            best_idx = int(np.argmax(probs))
            predicted_label = labels[best_idx]

            total += 1
            per_class[true_label]["total"] += 1

            if predicted_label == true_label:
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
