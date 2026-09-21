import numpy as np
from tensorflow import keras

from utils import load_mnist_from_github, show_sample_predictions
from model import (
    VisionTransformer, PatchEmbedding, ShiftedPatchEmbedding,
    MultiHeadSelfAttention, LocalitySelfAttention,
    TransformerBlock, DropPath,
)
import argparse


def main():
    parser = argparse.ArgumentParser(description='Evaluate ViT on Fashion-MNIST')
    parser.add_argument('--mode', type=str, default='standard', choices=['standard', 'improved'], help='Model mode: standard, improved')
    args = parser.parse_args()

    print("-" * 50)
    print(f"Fashion-MNIST Evaluation Script - Mode: {args.mode}")
    print("-" * 50)

    custom_objects = {
        'VisionTransformer': VisionTransformer,
        'PatchEmbedding': PatchEmbedding,
        'ShiftedPatchEmbedding': ShiftedPatchEmbedding,
        'MultiHeadSelfAttention': MultiHeadSelfAttention,
        'LocalitySelfAttention': LocalitySelfAttention,
        'TransformerBlock': TransformerBlock,
        'DropPath': DropPath,
    }

    # Load saved model (same path as before)
    model_path = f'model/vit_{args.mode}_model.keras'
    model = keras.models.load_model(model_path, custom_objects=custom_objects)
    print(f"Model loaded from '{model_path}'")

    # Load test data
    _, (X_test, y_test) = load_mnist_from_github()
    X_test = (X_test / 255.0).astype(np.float32)
    X_test = np.expand_dims(X_test, axis=-1)

    print(f"Test samples: {X_test.shape[0]:,}")
    print("-" * 50)

    # Evaluate
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    print("-" * 50)
    print("Final Results on 10,000 Test Images:")
    print(f"   Accuracy: {test_accuracy * 100:.2f}%")
    print(f"   Loss: {test_loss:.4f}")
    print(f"   Correct predictions: {int(test_accuracy * len(X_test)):,} out of {len(X_test):,}")
    print("-" * 50)

    # Show predictions
    show_sample_predictions(model, X_test, y_test, num_samples=10, save_path=f'images/vit_{args.mode}_predictions.png')


if __name__ == "__main__":
    main()