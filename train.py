import argparse
import json
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

IMAGE_SIZE = (64, 64)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple image classifier for AgroCare AI.")
    parser.add_argument(
        "--train-dir",
        type=str,
        default="Train/Train",
        help="Path to training folder with class subfolders.",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="Validation/Validation",
        help="Path to validation folder with class subfolders.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="best",
        choices=["best", "fast", "cnn"],
        help="Training preset: 'cnn' for highest accuracy, 'best' for SVM, 'fast' for quick training.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=160,
        help="Square image size to resize to (pixels).",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=256,
        help="Number of PCA components for the 'best' preset.",
    )
    parser.add_argument(
        "--svc-c",
        type=float,
        default=10.0,
        help="SVC C value for the 'best' preset.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Epochs for CNN training.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for CNN training.",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Unfreeze top layers for extra CNN accuracy.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=300,
        help="Maximum training iterations for SGD.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=0,
        help="Limit images per class (0 = no limit).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model.pkl",
        help="Output path for the trained model pickle.",
    )
    return parser.parse_args()


def load_dataset(
    root: Path, image_size: Tuple[int, int], per_class_limit: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class folders found inside: {root}")

    X: List[np.ndarray] = []
    y: List[str] = []
    for class_dir in class_dirs:
        label = class_dir.name
        kept = 0
        for image_path in class_dir.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            if per_class_limit and kept >= per_class_limit:
                break
            try:
                image = Image.open(image_path).convert("RGB")
                image = image.resize(image_size)
                array = np.asarray(image, dtype=np.float32) / 255.0
            except Exception:
                # Skip unreadable/corrupt images.
                continue
            X.append(array.flatten())
            y.append(label)
            kept += 1

    if not X:
        raise ValueError(f"No images found in {root}.")

    return np.vstack(X), np.array(y), [p.name for p in class_dirs]


def train_cnn(
    train_root: Path,
    val_root: Path,
    image_size: Tuple[int, int],
    output_path: Path,
    epochs: int,
    batch_size: int,
    fine_tune: bool,
) -> None:
    keras_home = Path(__file__).resolve().parent / ".keras"
    keras_home.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(keras_home)

    import tensorflow as tf

    print("Using CNN preset (MobileNetV2 transfer learning).")
    print(f"Image size: {image_size[0]}x{image_size[1]}")

    class_dirs = sorted([p for p in train_root.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class folders found inside: {train_root}")
    class_names = [p.name for p in class_dirs]
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes: {class_names}")

    def build_dataset(root: Path, shuffle: bool) -> tf.data.Dataset:
        file_paths = []
        labels = []
        label_lookup = {name: idx for idx, name in enumerate(class_names)}
        for class_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
            for image_path in class_dir.rglob("*"):
                if image_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                file_paths.append(str(image_path))
                labels.append(label_lookup[class_dir.name])

        if not file_paths:
            raise ValueError(f"No images found in {root}")

        ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(file_paths), reshuffle_each_iteration=True)

        def load_image(path, label):
            image_bytes = tf.io.read_file(path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize(image, image_size)
            image = tf.cast(image, tf.float32)
            label = tf.one_hot(label, depth=num_classes)
            return image, label

        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size)
        return ds

    train_ds = build_dataset(train_root, shuffle=True)
    val_ds = build_dataset(val_root, shuffle=False) if val_root.exists() else None

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    if val_ds is not None:
        val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ]
    )

    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(*image_size, 3),
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )
    except Exception as exc:
        print(f"Warning: failed to load ImageNet weights ({exc}). Using random init.")
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(*image_size, 3),
            include_top=False,
            weights=None,
            pooling="avg",
        )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.2, min_lr=1e-6),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    if fine_tune:
        print("Fine-tuning top layers...")
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-4),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        ft_epochs = max(3, epochs // 3)
        model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, callbacks=callbacks)

    if val_ds is not None:
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        print(f"Validation accuracy: {val_acc:.3f}")

    model.save(output_path)
    meta = {"classes": class_names, "image_size": list(image_size), "kind": "onnx"}
    meta_path = output_path.with_name("model_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    onnx_path = output_path.with_suffix(".onnx")
    try:
        import tf2onnx  # noqa: F401

        infer_inputs = tf.keras.Input(shape=(*image_size, 3), name="image")
        infer_x = tf.keras.applications.mobilenet_v2.preprocess_input(infer_inputs)
        infer_x = model.get_layer("mobilenetv2_1.00_160")(infer_x, training=False)
        infer_x = model.get_layer("dropout")(infer_x, training=False)
        infer_outputs = model.get_layer("dense")(infer_x)
        infer_model = tf.keras.Model(infer_inputs, infer_outputs, name="agrocare_infer")
        _ = infer_model(tf.zeros((1, image_size[0], image_size[1], 3), dtype=tf.float32))
        infer_model.export(onnx_path, format="onnx")
        print(f"Saved ONNX model to: {onnx_path.resolve()}")
    except Exception as exc:
        print(f"Warning: failed to export ONNX model ({exc}).")

    print(f"Saved model to: {output_path.resolve()}")
    print(f"Saved meta to: {meta_path.resolve()}")


def main() -> None:
    args = parse_args()
    image_size = (args.image_size, args.image_size)

    train_root = Path(args.train_dir)
    val_root = Path(args.val_dir)

    if args.preset == "cnn":
        train_cnn(
            train_root=train_root,
            val_root=val_root,
            image_size=image_size,
            output_path=Path(args.output),
            epochs=args.epochs,
            batch_size=args.batch_size,
            fine_tune=args.fine_tune,
        )
        return

    print(f"Loading training data from: {train_root.resolve()}")
    X_train, y_train, classes = load_dataset(
        train_root, image_size=image_size, per_class_limit=args.per_class
    )
    print(f"Loaded {len(y_train)} images across {len(classes)} classes.")

    if args.preset == "best":
        print("Using BEST preset (PCA + RBF SVM). This can take a few minutes.")
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "pca",
                    PCA(
                        n_components=args.pca_components,
                        random_state=42,
                        svd_solver="randomized",
                    ),
                ),
                ("clf", SVC(kernel="rbf", C=args.svc_c, gamma="scale")),
            ]
        )
    else:
        print("Using FAST preset (SGD).")
        # SGD converges quickly on high-dimensional image features.
        model = SGDClassifier(
            loss="log_loss",
            max_iter=args.max_iter,
            tol=1e-3,
            random_state=42,
        )
    model.fit(X_train, y_train)

    if val_root.exists():
        print(f"Loading validation data from: {val_root.resolve()}")
        X_val, y_val, _ = load_dataset(
            val_root, image_size=image_size, per_class_limit=args.per_class
        )
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        print(f"Validation accuracy: {acc:.3f}")
        print(classification_report(y_val, preds, zero_division=0))
    else:
        print("Validation folder not found. Skipping validation metrics.")

    output_path = Path(args.output)
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        classes_out = list(model.named_steps["clf"].classes_)
    else:
        classes_out = list(model.classes_)

    payload = {
        "model": model,
        "classes": classes_out,
        "image_size": list(image_size),
    }
    with open(output_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved model to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
