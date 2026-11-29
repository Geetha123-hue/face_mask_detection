import argparse
from pathlib import Path

import tensorflow as tf

CLASS_NAMES = ("partial_mask", "with_mask", "without_mask")
IMAGE_SIZE = (160, 160)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_dataset(dataset_dir: Path) -> None:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    for class_name in CLASS_NAMES:
        class_dir = dataset_dir / class_name
        image_count = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ) if class_dir.is_dir() else 0
        if image_count < 2:
            raise ValueError(
                f"Expected at least two images in {class_dir}; found {image_count}."
            )


def normalized_dataset(dataset: tf.data.Dataset) -> tf.data.Dataset:
    return dataset.map(
        lambda images, labels: (tf.cast(images, tf.float32) / 255.0, labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)


def fine_tune(
    dataset_dir: Path,
    source_model: Path,
    output_model: Path,
    epochs: int,
    batch_size: int,
) -> None:
    validate_dataset(dataset_dir)
    if not source_model.is_file():
        raise FileNotFoundError(f"Classifier model does not exist: {source_model}")
    if output_model.resolve() == source_model.resolve():
        raise ValueError("Choose an output path different from the source model.")

    training = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        class_names=list(CLASS_NAMES),
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        validation_split=0.2,
        subset="training",
        seed=42,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        class_names=list(CLASS_NAMES),
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        validation_split=0.2,
        subset="validation",
        seed=42,
    )
    training = normalized_dataset(training)
    validation = normalized_dataset(validation)

    classifier = tf.keras.models.load_model(source_model, compile=False)
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 1)),
        ],
        name="training_augmentation",
    )
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    outputs = classifier(augmentation(inputs))
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
    ]
    model.fit(
        training,
        validation_data=validation,
        epochs=epochs,
        callbacks=callbacks,
    )
    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_model)
    print(f"Fine-tuned classifier saved to {output_model}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune MaskWatch's three-class mask classifier."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("ml/dataset"),
        help="Directory containing partial_mask, with_mask, and without_mask folders.",
    )
    parser.add_argument(
        "--source-model",
        type=Path,
        default=Path("ml/saved_model/mask_classifier.keras"),
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("ml/saved_model/mask_classifier_finetuned.keras"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers.")
    fine_tune(
        args.dataset,
        args.source_model,
        args.output_model,
        args.epochs,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
