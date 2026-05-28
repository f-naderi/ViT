# evaluate.py
import tensorflow as tf
from tensorflow import keras
from utils import load_mnist_from_github, show_sample_predictions
import numpy as np
import argparse

from model import VisionTransformer, PatchEmbedding, MultiHeadSelfAttention, TransformerBlock
from model import ShiftedPatchEmbedding, LocalitySelfAttention

def main():
    # Command-line argument parser
    parser = argparse.ArgumentParser(description='Evaluate ViT on Fashion-MNIST')
    parser.add_argument(
        '--mode', 
        type=str, 
        default='standard',
        choices=['standard', 'improved'],
        help='Model mode: standard, improved'
    )
    
    args = parser.parse_args()



    
    print("=" * 50)
    print(f"Fashion-MNIST Evaluation Script - Mode: {args.mode}")
    print("=" * 50)

    custom_objects = {
        'VisionTransformer': VisionTransformer,
        'PatchEmbedding': PatchEmbedding,
        'ShiftedPatchEmbedding': ShiftedPatchEmbedding,
        'MultiHeadSelfAttention': MultiHeadSelfAttention,
        'LocalitySelfAttention': LocalitySelfAttention,
        'TransformerBlock': TransformerBlock,
    }
    # Load saved model
    model = keras.models.load_model(f'model/vit_{args.mode}_model.keras', custom_objects=custom_objects)
    
    print(f"Model loaded from 'vit_{args.mode}_model.keras'")
    
    # Load test data
    _, (X_test, y_test) = load_mnist_from_github()
    X_test = X_test / 255.0
    print(f"Test samples: {X_test.shape[0]:,}")
    print("-" * 50)
    X_test = np.expand_dims(X_test, axis=-1)
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print("=" * 50)
    print("Final Results on 10,000 Test Images:")
    print(f"   Accuracy: {test_accuracy*100:.2f}%")
    print(f"   Loss: {test_loss:.4f}")
    print(f"   Correct predictions: {int(test_accuracy * len(X_test)):,} out of {len(X_test):,}")
    print("=" * 50)
    
    # Show predictions
    show_sample_predictions(model, X_test[:10], y_test[:10], save_path=f'images/vit_{args.mode}_predictions.png')




if __name__ == "__main__":
    main()