import os
import argparse
import numpy as np
from tensorflow import keras

from model import build_classifier
from utils import (
    load_mnist_from_github,
    plot_training_history,
    enable_gpu_memory_growth,
    create_training_dataset,
)


class BestMetricsTracker(keras.callbacks.Callback):
    """Tracks the best validation loss and its epoch."""
    def __init__(self, monitor='val_loss', mode='min'):
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.best_value = None
        self.best_epoch = None
        self.best_logs = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        if self.best_value is None:
            improved = True
        elif self.mode == 'max':
            improved = current > self.best_value
        else:
            improved = current < self.best_value
        if improved:
            self.best_value = current
            self.best_epoch = epoch + 1
            self.best_logs = {k: v for k, v in logs.items()}


def main():
    parser = argparse.ArgumentParser(description='Train ViT on Fashion-MNIST')
    parser.add_argument('--mode', type=str, default='standard', choices=['standard', 'improved'], help='Model mode: standard, improved')
    args = parser.parse_args()

    print("-" * 50)
    print(f"Fashion-MNIST Training Script - Mode: {args.mode}")
    print("-" * 50)

    enable_gpu_memory_growth()

    # ---- Load data ----
    (X_train, y_train), (X_test, y_test) = load_mnist_from_github()
    X_train = (X_train / 255.0).astype(np.float32)
    X_test = (X_test / 255.0).astype(np.float32)
    X_train = np.expand_dims(X_train, axis=-1)
    X_test = np.expand_dims(X_test, axis=-1)

    print(f"Original training samples: {X_train.shape[0]:,}")
    print(f"Test samples: {X_test.shape[0]:,}")
    print(f"Image size: {X_train.shape[1]}x{X_train.shape[2]}")
    print("-" * 50)

    # ---- Manual split: hold out a validation set (NO augmentation) ----
    rng = np.random.default_rng(seed=42)
    n = len(X_train)
    indices = rng.permutation(n)
    val_size = int(0.1 * n)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    X_tr, y_tr = X_train[train_idx], y_train[train_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]



    # Create training dataset with augmentation
    train_dataset = create_training_dataset(X_tr, y_tr, batch_size=64, seed=42)

    # ---- Build model ----
    model_type = 'vit' if args.mode == 'standard' else 'sl_vit'
    model = build_classifier(
        model_type=model_type,
        img_size=28,
        patch_size=4,
        in_channels=1,
        num_classes=10,
        embed_dim=192,
        depth=6,
        num_heads=8,
        mlp_ratio=2.0,
        dropout=0.05,
        drop_path_rate=0.05
    )

    # ---- Compile ----
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=1e-4),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    model.summary()

    # ---- Directories ----
    os.makedirs('model', exist_ok=True)
    os.makedirs('images', exist_ok=True)

    save_path = f'model/vit_{args.mode}_model.keras'

    # ---- Callbacks ----
    tracker = BestMetricsTracker(monitor='val_loss', mode='min')

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0),
        keras.callbacks.ModelCheckpoint(filepath=save_path, monitor='val_loss', mode='min', save_best_only=True, verbose=0),
        tracker
    ]

    # ---- Train ----
    print("\nStarting training...")
    history = model.fit(train_dataset, validation_data=(X_val, y_val), epochs=80, callbacks=callbacks, verbose=1)

    print("-" * 50)
    print("Training completed")

    if tracker.best_logs is not None:
        print("-" * 50)
        print(f"Best Epoch: {tracker.best_epoch}")
        print(f"   val_loss:       {tracker.best_logs.get('val_loss', 0):.4f}")
        print(f"   val_accuracy:   {tracker.best_logs.get('val_accuracy', 0) * 100:.2f}%")
        print(f"   train_loss:     {tracker.best_logs.get('loss', 0):.4f}")
        print(f"   train_accuracy: {tracker.best_logs.get('accuracy', 0) * 100:.2f}%")
        print("-" * 50)

    print(f"Best model saved to: {save_path}")

    plot_training_history(history, save_path=f'images/vit_{args.mode}_training_history.png')


if __name__ == "__main__":
    main()