# Transformer Model from Scratch (PyTorch)

This project implements the **Transformer architecture** from scratch using **PyTorch**, following the original paper _“Attention Is All You Need”_ (Vaswani et al., 2017).  
It provides an educational, modular implementation for understanding the core building blocks of modern transformer models such as BERT, GPT, and T5.

---

## 📘 Features

- Full **Encoder-Decoder** architecture built manually using `torch.nn` modules  
- Implements:
  - Multi-Head Attention  
  - Positional Encoding  
  - Layer Normalization & Residual Connections  
  - Feed-Forward Networks  
- Support for **distributed data parallel (DDP)** training  
- Integration with **TorchText** datasets and **Altair** for visualization  
- Includes lightweight dummy optimizers/schedulers for experimentation

---

## 🧩 File Structure

```
transformers.ipynb      # Jupyter Notebook implementing the Transformer from scratch
```

---

## ⚙️ Requirements

To run the notebook, install the following dependencies:

```bash
pip install torch torchtext spacy altair GPUtil pandas
```

Optionally install GPU support if available:
```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 Usage

1. Open the notebook:
   ```bash
   jupyter notebook transformers.ipynb
   ```
2. Run all cells sequentially.
3. The notebook will:
   - Build the full Transformer architecture  
   - Train or run examples on small datasets (e.g., translation or token-level tasks)  
   - Visualize attention weights and training behavior

---

## 📊 Visualization

The notebook includes **Altair**-based visualizations to monitor:
- Training loss and learning rate schedules  
- Attention maps between encoder and decoder layers  

---

## 🧠 Learning Goals

This implementation is ideal for:
- Understanding each component of the Transformer model
- Experimenting with variations of architecture or hyperparameters
- Building intuition before using high-level frameworks like Hugging Face

---

## 🧾 References

- Vaswani et al. (2017), _Attention Is All You Need_
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [TorchText Datasets](https://pytorch.org/text/stable/)

---

## 🖋️ Author

Developed as an educational example demonstrating the inner workings of Transformer models using PyTorch.

---

## 🪪 License

This project is released under the **MIT License**.
