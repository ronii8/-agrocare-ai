import argparse
import json
import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an image classifier from a folder of class subdirectories.")
    parser.add_argument("--train-dir", type=str, default="Train/Train", help="Training folder with one subfolder per class.")
    parser.add_argument("--val-dir", type=str, default="Validation/Validation", help="Validation folder with matching class subfolders.")
    parser.add_argument("--preset", type=str, default="best", choices=["best", "fast", "cnn"], help="cnn = MobileNetV2, best = PCA+SVM, fast = SGD.")
    parser.add_argument("--image-size", type=int, default=160, help="Square image size in pixels.")
    parser.add_argument("--pca-components", type=int, default=256, help="PCA components for best preset. Auto-clipped if too high.")
    parser.add_argument("--svc-c", type=float, default=10.0, help="SVC C value for best preset.")
    parser.add_argument("--epochs", type=int, default=12, help="CNN epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="CNN batch size.")
    parser.add_argument("--fine-tune", action="store_true", help="Unfreeze top CNN layers for extra accuracy.")
    parser.add_argument("--max-iter", type=int, default=300, help="Max iterations for SGD.")
    parser.add_argument("--per-class", type=int, default=0, help="Limit images per class, 0 = no limit.")
    parser.add_argument("--expected-classes", type=int, default=0, help="Expected class count. Default = auto-detect. Set to 27 or another value to enforce a fixed count.")
    parser.add_argument("--output", type=str, default="model.pkl", help="Output path. Use .keras for cnn, .pkl for best/fast.")
    return parser.parse_args()


def get_class_names(root: Path, expected_classes: Optional[int] = None) -> List[str]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    class_names = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if not class_names:
        raise ValueError(f"No class folders found inside: {root}")
    if expected_classes and len(class_names) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} class folders, but found {len(class_names)} in {root}.\n"
            f"Found classes: {class_names}"
        )
    return class_names


def is_readable_image(image_path: Path) -> bool:
    try:
        with Image.open(image_path) as image:
            image.verify()
        return True
    except Exception:
        return False


def get_image_paths(class_dir: Path, per_class_limit: int) -> List[Path]:
    image_paths: List[Path] = []
    for image_path in sorted(class_dir.rglob("*")):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        if not is_readable_image(image_path):
            continue
        image_paths.append(image_path)
        if per_class_limit and len(image_paths) >= per_class_limit:
            break
    return image_paths


def load_dataset(
    root: Path,
    image_size: Tuple[int, int],
    per_class_limit: int,
    class_names: Optional[List[str]] = None,
    expected_classes: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if class_names is None:
        class_names = get_class_names(root, expected_classes)

    X: List[np.ndarray] = []
    y: List[str] = []
    for label in class_names:
        class_dir = root / label
        if not class_dir.exists():
            raise ValueError(f"Missing class folder: {class_dir}")
        loaded = 0
        for image_path in get_image_paths(class_dir, per_class_limit):
            try:
                with Image.open(image_path) as image:
                    array = np.asarray(image.convert("RGB").resize(image_size), dtype=np.float32) / 255.0
            except Exception:
                continue
            X.append(array.flatten())
            y.append(label)
            loaded += 1
        if loaded == 0:
            raise ValueError(f"No readable images found in class folder: {class_dir}")
        print(f"{label}: {loaded} images loaded")

    if not X:
        raise ValueError(f"No images found in {root}.")
    return np.vstack(X), np.array(y), class_names


def train_cnn(
    train_root: Path,
    val_root: Path,
    image_size: Tuple[int, int],
    output_path: Path,
    epochs: int,
    batch_size: int,
    fine_tune: bool,
    per_class_limit: int,
    expected_classes: Optional[int],
) -> None:
    keras_home = Path(__file__).resolve().parent / ".keras"
    keras_home.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(keras_home)

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for --preset cnn. Install it in your local training environment before running this preset."
        ) from exc

    class_names = get_class_names(train_root, expected_classes)
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes: {class_names}")

    def build_dataset(root: Path, shuffle: bool) -> tf.data.Dataset:
        file_paths, labels = [], []
        label_lookup = {name: idx for idx, name in enumerate(class_names)}
        for class_name in class_names:
            class_dir = root / class_name
            if not class_dir.exists():
                raise ValueError(f"Missing class folder: {class_dir}")
            class_image_paths = get_image_paths(class_dir, per_class_limit)
            if not class_image_paths:
                raise ValueError(f"No images found in class folder: {class_dir}")
            print(f"{class_name}: {len(class_image_paths)} images loaded")
            for image_path in class_image_paths:
                file_paths.append(str(image_path))
                labels.append(label_lookup[class_name])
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

        return ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)

    train_ds = build_dataset(train_root, shuffle=True).cache().prefetch(tf.data.AUTOTUNE)
    val_ds = build_dataset(val_root, shuffle=False).cache().prefetch(tf.data.AUTOTUNE) if val_root.exists() else None

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])

    try:
        base_model = tf.keras.applications.MobileNetV2(input_shape=(*image_size, 3), include_top=False, weights="imagenet", pooling="avg")
    except Exception as exc:
        print(f"Warning: failed to load ImageNet weights ({exc}). Using random init.")
        base_model = tf.keras.applications.MobileNetV2(input_shape=(*image_size, 3), include_top=False, weights=None, pooling="avg")
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)  # 27-class output
    model = tf.keras.Model(inputs, outputs)

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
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
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=max(3, epochs // 3), callbacks=callbacks)

    if val_ds is not None:
        _, val_acc = model.evaluate(val_ds, verbose=0)
        print(f"Validation accuracy: {val_acc:.3f}")

    if output_path.suffix.lower() not in {".keras", ".h5"}:
        output_path = output_path.with_suffix(".keras")
    model.save(output_path)
    meta = {"classes": class_names, "num_classes": num_classes, "image_size": list(image_size), "kind": "keras"}
    meta_path = output_path.with_name("model_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Saved model to: {output_path.resolve()}")
    print(f"Saved meta to: {meta_path.resolve()}")


def main() -> None:
    args = parse_args()
    image_size = (args.image_size, args.image_size)
    train_root = Path(args.train_dir)
    val_root = Path(args.val_dir)
    expected_classes = None if args.expected_classes == 0 else args.expected_classes

    if args.preset == "cnn":
        train_cnn(
            train_root,
            val_root,
            image_size,
            Path(args.output),
            args.epochs,
            args.batch_size,
            args.fine_tune,
            args.per_class,
            expected_classes,
        )
        return

    print(f"Loading training data from: {train_root.resolve()}")
    X_train, y_train, classes = load_dataset(train_root, image_size, args.per_class, expected_classes=expected_classes)
    print(f"Loaded {len(y_train)} images across {len(classes)} classes.")

    if args.preset == "best":
        safe_pca = min(args.pca_components, X_train.shape[0] - 1, X_train.shape[1])
        if safe_pca < 1:
            raise ValueError(
                "Not enough training samples for PCA. Increase the dataset size or use --preset fast."
            )
        print(f"Using BEST preset (PCA={safe_pca} + RBF SVM).")
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=safe_pca, random_state=42, svd_solver="randomized")),
            ("clf", SVC(kernel="rbf", C=args.svc_c, gamma="scale")),
        ])
    else:
        print("Using FAST preset (SGD).")
        model = SGDClassifier(loss="log_loss", max_iter=args.max_iter, tol=1e-3, random_state=42)

    model.fit(X_train, y_train)

    if val_root.exists():
        print(f"Loading validation data from: {val_root.resolve()}")
        X_val, y_val, _ = load_dataset(val_root, image_size, args.per_class, class_names=classes, expected_classes=None)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        print(f"Validation accuracy: {acc:.3f}")
        print(classification_report(y_val, preds, zero_division=0))
    else:
        print("Validation folder not found. Skipping validation metrics.")

    output_path = Path(args.output)
    if output_path.suffix.lower() != ".pkl":
        output_path = output_path.with_suffix(".pkl")
    classes_out = list(model.named_steps["clf"].classes_) if hasattr(model, "named_steps") and "clf" in model.named_steps else list(model.classes_)
    payload = {"model": model, "classes": classes_out, "num_classes": len(classes_out), "image_size": list(image_size)}
    with open(output_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved model to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
