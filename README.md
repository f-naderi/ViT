```markdown
# Vision Transformer

A deep learning project on small dataset using a Vision Transformer built with TensorFlow and Keras.

## Features

- Shifted Patch Tokenization (SPT)
- Locality Self-Attention (LSA)
- GPU support via WSL2

## Project Structure

ViT/
├── model.py            # Model architecture (ViT)
├── utils.py            # visualization helpers, data loading
├── train.py            # Training script with CLI arguments
├── evaluate.py         # Evaluation 
├── vit.ipynb           # Interactive Jupyter notebook
└── requirements.txt    # Python dependencies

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
* Jupyter Notebook

## References

* Dosovitskiy, A., et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
* Lee, S. H., et al. (2021). Vision Transformer for Small-Size Datasets. arXiv:2112.13492.
* Xiao, H., et al. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

```
