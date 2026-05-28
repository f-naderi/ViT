# train.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
from model import create_vit_standard, create_vit_improved
from utils import load_mnist_from_github, plot_training_history, enable_gpu_memory_growth
import argparse

def main():
    # Command-line argument parser
    parser = argparse.ArgumentParser(description='Train ViT on Fashion-MNIST')
    parser.add_argument(
        '--mode', 
        type=str, 
        default='standard',
        choices=['standard', 'improved'],
        help='Model mode: standard, improved'
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print(f"Fashion-MNIST Training Script - Mode: {args.mode}")
    print("=" * 50)
    
    enable_gpu_memory_growth()
    
    # Load data
    (X_train, y_train), (X_test, y_test) = load_mnist_from_github()
    X_train = X_train / 255.0
    X_test = X_test / 255.0
    X_train = np.expand_dims(X_train, axis=-1)
    X_test = np.expand_dims(X_test, axis=-1)
    
    print(f"Training samples: {X_train.shape[0]:,}")
    print(f"Test samples: {X_test.shape[0]:,}")
    print(f"Image size: {X_train.shape[1]}x{X_train.shape[2]}")
    print("-" * 50)
    
    # Create model
    if args.mode=='standard':
        model = create_vit_standard()
    else:
        model = create_vit_improved()



    dummy_input = np.zeros((1, 28, 28, 1), dtype='float32')
    _ = model(dummy_input, training=False)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    model.summary()
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        epochs=10,
        validation_split=0.2,
        batch_size=32,
        verbose=1
    )
    
    print("-" * 50)
    print("Training completed!")
    print(f"Final training accuracy: {history.history['accuracy'][-1]*100:.2f}%")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
    
    # Save model
    model.save(f'model/vit_{args.mode}_model.keras')
    print(f"\nModel saved as vit_{args.mode}_model.keras")
    
    # Plot history
    plot_training_history(history, save_path=f'images/vit_{args.mode}_training_history.png')
    
    

if __name__ == "__main__":
    main()

