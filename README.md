```markdown
# Vision Transformer

A deep learning project on small dataset using a Vision Transformer built with TensorFlow and Keras.

## Features

- Shifted Patch Tokenization (SPT)
- Locality Self-Attention (LSA)
- GPU support via WSL2

## Project Structure

ViT/
├── model/                    # Saved model checkpoints (.keras)
├── images/                   # Output figures (training curves, predictions)
├── fashion_mnist_data/       # Fashion-MNIST dataset
├── model.py                  # ViT and SL-ViT architectures
├── utils.py                  # Data loading, visualization, augmentation helpers
├── train.py                  # Training script with CLI arguments
├── evaluate.py               # Evaluation on the test set 
├── vit.ipynb                 # Interactive Jupyter notebook
└── requirements.txt          # Python dependencies


## Installation

```bash
git clone https://github.com/f-naderi/ViT.git
cd ViT
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Train the model

```bash
# Train standard ViT
python3 train.py --mode standard 

# Train improved ViT (SPT + LSA)
python3 train.py --mode improved 

```

### Evaluate 

```bash
python3 evaluate.py --mode standard

python3 evaluate.py --mode improved
```


## Requirements

* Python 3.10+
* TensorFlow 
* Matplotlib
* NumPy
* Requests
* IPython
* Jupyter Notebook

## References

* Dosovitskiy, A., et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
* Lee, S. H., et al. (2021). Vision Transformer for Small-Size Datasets. arXiv:2112.13492.
* Xiao, H., et al. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747.


```
