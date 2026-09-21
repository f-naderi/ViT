import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np 
import os
import requests
import gzip
import struct


# Directory where the Fashion-MNIST files are cached
DATA_DIR = './fashion_mnist_data'

# Base URL of the Fashion-MNIST repository on GitHub
BASE_URL = "https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion"


def load_mnist_from_github(cache_dir=DATA_DIR):

    # Make sure the cache directory exists
    os.makedirs(cache_dir, exist_ok=True)
    
    # Names of the four dataset files
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }
    
    raw_data = {}
    for name, filename in files.items():
        filepath = os.path.join(cache_dir, filename)
        
        # Download only if the file does not exist
        if not os.path.exists(filepath):
            print(f"Downloading {filename} from GitHub...")
            url = f"{BASE_URL}/{filename}"
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            with open(filepath, 'wb') as f:
                f.write(response.content)
            print(f"Saved to {filepath}")
        else:
            print(f"Found {filename} on disk. Loading...")
        
        # Read file from disk
        with gzip.open(filepath, 'rb') as f:
            raw_data[name] = f.read()

    
    def parse_images(raw):
        # Read the IDX header (magic number, count, rows, cols)
        magic, num, rows, cols = struct.unpack('>IIII', raw[:16])
        # Convert the raw byte buffer to a (N, rows, cols) uint8 array
        return np.frombuffer(raw[16:], dtype=np.uint8).reshape(num, rows, cols)

    def parse_labels(raw):
        # Read the IDX header (magic number, count)
        magic, num = struct.unpack('>II', raw[:8])
        # Convert the raw byte buffer to a (N,) uint8 array
        return np.frombuffer(raw[8:], dtype=np.uint8)

    # Parse training and test splits
    X_train = parse_images(raw_data['train_images'])
    y_train = parse_labels(raw_data['train_labels'])
    X_test = parse_images(raw_data['test_images'])
    y_test = parse_labels(raw_data['test_labels'])
    
    return (X_train, y_train), (X_test, y_test)


def plot_training_history(history, save_path=None):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy curves
    ax1.plot(history.history['accuracy'], label='Training', linewidth=2, marker='o')
    ax1.plot(history.history['val_accuracy'], label='Validation', linewidth=2, marker='s')
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Loss curves
    ax2.plot(history.history['loss'], label='Training', linewidth=2, marker='o')
    ax2.plot(history.history['val_loss'], label='Validation', linewidth=2, marker='s')
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
        plt.close()
    else:
        plt.show()



def show_sample_predictions(model, X_test, y_test, num_samples=10, save_path=None):

    # Reproducible random selection of sample indices
    rng=np.random.default_rng(seed=42)
    indices = rng.choice(len(X_test), num_samples, replace=False)

    # Predict class probabilities for the selected samples
    probabilities = model.predict(X_test[indices], verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    
    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i+1)
        plt.imshow(X_test[idx], cmap='gray')
        
        # Green if correct, red if incorrect
        color = 'green' if predictions[i] == y_test[idx] else 'red'
        plt.title(f"True: {y_test[idx]}\nPred: {predictions[i]}", color=color, fontsize=12, fontweight='bold')
        plt.axis('off')
    
    plt.suptitle("Sample Predictions", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Predictions saved to: {save_path}")
        plt.close()
    else:
        plt.show()


def enable_gpu_memory_growth():
    """
    Enable GPU memory growth so that TensorFlow does not allocate all GPU memory at once.
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU(s) available: {len(gpus)}")
    else:
        print("No GPU found. Running on CPU.")
    print("-" * 50)


# Data Augmentation
def create_training_dataset(X_train, y_train, batch_size=64, seed=42):

    # Create the augmentation pipeline
    augmenter = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(factor=0.02, seed=seed),
    ], name="augmentation")


    # Convert NumPy arrays to TensorFlow dataset
    dataset = tf.data.Dataset.from_tensor_slices((X_train.astype(np.float32), y_train))

    # Shuffle training data
    dataset = dataset.shuffle(buffer_size=len(X_train), seed=seed, reshuffle_each_iteration=True)

    # Create batches
    dataset = dataset.batch(batch_size)

    # Apply augmentation dynamically
    dataset = dataset.map(
        lambda x, y: (augmenter(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Prefetch batches for better GPU utilization
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset