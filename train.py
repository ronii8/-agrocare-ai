import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

IMAGE_SIZE = (64, 64)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images(folder: Path):
    return sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in VALID_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )


def load_image_dataset(base_dir: Path, image_size=IMAGE_SIZE, max_images_per_class: int = 80, verbose: bool = True):
    if not base_dir.exists():
        raise FileNotFoundError(f"Dataset path not found: {base_dir}")

    categories = sorted([path.name for path in base_dir.iterdir() if path.is_dir()])
    if not categories:
        raise ValueError(f"No class folders found in {base_dir}")

    X = []
    y = []
    counts = {}
    skipped_total = 0

    for category in categories:
        folder = base_dir / category
        images = list_images(folder)
        if max_images_per_class and max_images_per_class > 0:
            images = images[:max_images_per_class]

        loaded = 0
        skipped = 0
        for image_path in images:
            try:
                image = Image.open(image_path).convert("RGB")
                image = image.resize(image_size)
                array = np.asarray(image, dtype=np.float32) / 255.0
                X.append(array.flatten())
                y.append(category)
                loaded += 1
            except Exception:
                skipped += 1
                continue

        counts[category] = loaded
        skipped_total += skipped
        if verbose:
            print(f"{category}: {loaded} loaded, {skipped} skipped")

    if not X:
        raise ValueError("No images were loaded. Check the dataset structure and file types.")

    if verbose and skipped_total:
        print(f"Total skipped images: {skipped_total}")

    return np.array(X), np.array(y), categories, counts


def train_model(
    dataset_path: Path,
    output_path: Path,
    image_size=IMAGE_SIZE,
    max_images_per_class: int = 80,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 160,
    n_jobs: int = 1,
):
    if not (0.05 <= test_size <= 0.5):
        raise ValueError("test_size must be between 0.05 and 0.5")
    if n_estimators <= 0:
        raise ValueError("n_estimators must be a positive integer")

    X, y, categories, counts = load_image_dataset(
        dataset_path,
        image_size=image_size,
        max_images_per_class=max_images_per_class,
    )

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )

    classifier = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)

    artifact = {
        "model": classifier,
        "classes": label_encoder.classes_.tolist(),
        "image_size": list(image_size),
    }

    with open(output_path, "wb") as f:
        pickle.dump(artifact, f)

    print("Training complete.")
    print(f"Classes: {len(categories)}")
    print(f"Images loaded: {sum(counts.values())}")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")
    print(f"Saved model to: {output_path}")


def build_parser():
    parser = argparse.ArgumentParser(description="Train a RandomForest model for AgroCare AI.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="plantvillage dataset/grayscale",
        help="Path to dataset folder containing class subfolders.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model.pkl",
        help="Output path for the trained model artifact.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=80,
        help="Max images per class to load (use 0 for all).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=160,
        help="Number of trees in the RandomForest.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of CPU jobs to use. Use 1 if multiprocessing is blocked.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=list(IMAGE_SIZE),
        metavar=("WIDTH", "HEIGHT"),
        help="Resize images to this size before training.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    output_path = Path(args.output)
    image_size = (int(args.image_size[0]), int(args.image_size[1]))

    train_model(
        dataset_path=dataset_path,
        output_path=output_path,
        image_size=image_size,
        max_images_per_class=args.max_images,
        test_size=args.test_size,
        random_state=args.seed,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
