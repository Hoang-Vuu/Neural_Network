# Tiny Transformer for Python Programming Q&A

## Project Overview

This project trains and evaluates the Tiny-2.1 Transformer language model on a custom Python Programming Question & Answer dataset. The project includes:

- Running the original Tiny-2.1 PyTorch implementation on a local PC.
- Creating and training a custom Python Programming Q&A dataset.
- Porting the training pipeline to TensorFlow/Keras on Google Colab GPU.
- Comparing CPU and GPU training performance.
- Investigating the effects of Transformer architecture scaling through controlled experiments.

The goal was to study memorization, generalization, training efficiency, and the impact of architectural design choices on a small language model.

---

# Dataset & Model Card

## Dataset Description

Topic:

Python Programming Q&A

Dataset Size:

100 custom question-answer pairs

Example Entries:

Q: What is Python?  
A: Python is a high level programming language.

Q: What is a list?  
A: A list is a mutable sequence.

Q: What is a class?  
A: A class is a blueprint for objects.

The dataset covers:

- Python basics
- Variables and data types
- Functions
- Control flow
- Object-oriented programming
- Modules and packages
- File handling
- Exceptions
- Python libraries
- Machine learning terminology

All data uses ASCII-only characters to match Tiny-2.1's character-level tokenizer requirements.

---

## Local PyTorch Model

Configuration:

```text
D = 64
L = 3
H = 4
HID = 128
```

Parameters:

```text
113,152
```

Training Time:

```text
5 minutes
```

Output Files:

```text
python_model.pt
python_model.bin
```

---

## Colab Keras Model

Configuration:

```text
D = 96
L = 4
H = 4
HID = 256
```

Parameters:

```text
366,432
```

Model Size:

```text
1.52 MB
```

Output Files:

```text
keras_tiny.keras
keras_tiny.weights.h5
```

---

## Strengths

- Correctly answers many training questions.
- Learns domain-specific Python knowledge.
- Trains quickly on both CPU and GPU.
- Demonstrates successful memorization of custom data.

## Limitations

- Struggles with paraphrased questions.
- Limited generalization ability.
- Performs poorly on unseen topics.
- Can generate nonsensical outputs outside the training distribution.

---

# Repository Structure

```text
project/
│
├── my_data.py
├── train_hw.py
├── chat.py
├── week6_homework.ipynb
│
├── python_model.pt
├── python_model.bin
│
├── keras_tiny.keras
├── keras_tiny.weights.h5
│
└── README.md
```

---

# How To Run

## Part 1: Original Tiny-2.1 Baseline

Clone the repository:

```bash
git clone https://github.com/WollyMonjac/Tiny-2.1.git
cd Tiny-2.1/training
```

Run benchmark:

```bash
py train2.py bench
```

Train baseline model:

```bash
py train2.py train 3 local_3m.pt
```

Evaluate baseline:

```bash
py train2.py eval local_3m.pt 15
```

Export model:

```bash
py train2.py export local_3m.pt local_3m.bin
```

---

## Part 2: Train Custom Dataset

Train the Python Programming dataset:

```bash
py train_hw.py 5 python_model.pt
```

The script will:

- Load custom dataset from my_data.py
- Train Tiny-2.1
- Save checkpoint
- Export binary model
- Run test questions

---

## Run Interactive Chat

```bash
py chat.py
```

Example:

```text
You: What is Python?
Bot: Python is a high level programming language.
```

---

## Part 3: Google Colab Keras Version

Open:

```text
week6_homework.ipynb
```

Steps:

1. Enable T4 GPU runtime
2. Upload my_data.py
3. Run all notebook cells
4. Save trained Keras model

Outputs:

```text
keras_tiny.keras
keras_tiny.weights.h5
```

---

# Results & Analysis

## Memorization vs Generalization

### Seen Question

```text
Q: What is Python?
A: Python is a high level programming language.
```

### Seen Question

```text
Q: What is a class?
A: A class is a blueprint for objects.
```

### Unseen Paraphrase

```text
Q: Explain Python
A: Py lidist es an pris an eing learor.
```

### Out-of-Distribution Question

```text
Q: What is Java?
A: Nre leabiole al alue valuealalue.
```

Observation:

The model successfully memorized training examples but struggled with unseen paraphrases and questions outside the training distribution.

---

# CPU vs GPU Comparison

| Platform | Parameters | Final Loss | Steps/sec | Seconds/Step |
|-----------|-----------:|-----------:|-----------:|-----------:|
| PC CPU (PyTorch) | 113,152 | 0.000 | 27.17 | 0.0368 |
| Colab T4 GPU (Keras) | 366,432 | 0.093 | 41.40 | 0.0242 |

Observation:

The Colab GPU achieved approximately 1.5x higher throughput than the local CPU. GPU acceleration reduced training time and enabled larger architecture experiments.

---

# Architecture Experiment 1: Depth

Configuration:

```text
D = 96
H = 4
HID = 256
```

| Layers (L) | Parameters | Final Loss | Steps/sec |
|-----------:|-----------:|-----------:|-----------:|
| 1 | 107,808 | 0.0851 | 122.68 |
| 4 | 366,432 | 0.0869 | 45.98 |
| 6 | 538,848 | 0.0851 | 30.33 |

Observation:

Increasing depth significantly increased parameter count and reduced training speed. However, final loss remained nearly unchanged. For this dataset, deeper models did not provide a meaningful advantage.

Answer:

Smaller models learned faster during early training and achieved similar final performance.

---

# Architecture Experiment 2: Width & MLP Capacity

Configuration:

```text
L = 4
H = 4
```

| Configuration | Parameters | Model Size | Final Loss | Steps/sec |
|---------------|-----------:|-----------:|-----------:|-----------:|
| D=64 HID=128 | 211,776 | 0.83 MB | 0.0860 | 37.44 |
| D=96 HID=256 | 538,848 | 2.06 MB | 0.0865 | 30.53 |
| D=128 HID=384 | 685,184 | 2.61 MB | 0.0862 | 35.20 |

Observation:

Parameter count increased significantly as model width increased. However, final loss remained very similar across all configurations.

Answer:

The wider MLP did not noticeably reduce memorization errors because the dataset was small enough for even the smaller model to memorize successfully.

---

# Architecture Experiment 3: Attention Heads

Configuration:

```text
D = 96
L = 4
HID = 256
```

| Heads | Final Loss | Steps/sec |
|-------:|-----------:|-----------:|
| H=1 | 0.0854 | 40.07 |
| H=4 | 0.0835 | 34.75 |
| H=8 | 0.0880 | 30.05 |

Observation:

H=4 achieved the best final loss while maintaining reasonable training speed.

Answer:

Splitting attention into a moderate number of heads helped slightly. However, increasing from 4 heads to 8 heads did not improve performance and reduced training speed.

---

# Best Configuration

The best overall configuration was:

```text
D = 96
L = 4
H = 4
HID = 256
```

Reasons:

- Lowest overall loss
- Good balance between speed and model size
- Better efficiency than larger configurations
- No significant benefit from additional layers or attention heads

---

# Conclusions

This project demonstrated that Tiny-2.1 can effectively memorize a small custom dataset but has limited ability to generalize to unseen paraphrases.

GPU acceleration using TensorFlow/Keras substantially improved training efficiency and enabled larger architecture experiments.

The most important finding was that larger models did not necessarily outperform smaller models on a small dataset. Increasing depth, width or attention heads often increased computational cost without providing significant improvements in learning performance.

For this Python Programming Q&A task, moderate-sized Transformer configurations provided the best tradeoff between accuracy, speed and model size.

---

# AI Assistant Reflection

I used Microsoft Copilot to assist with debugging, dataset creation, TensorFlow/Keras implementation, experiment design and result interpretation.

The AI assistant significantly accelerated development by helping convert Transformer components such as RMSNorm, Multi-Head Attention and training loops from PyTorch to Keras. It also helped automate experiment analysis and report writing.

One limitation was that some generated code examples required manual verification and modification before they worked correctly with Tiny-2.1. In several cases, I had to test the implementation myself and correct configuration mismatches or model-loading issues.

Overall, the AI assistant improved productivity, but careful testing and validation were still necessary to ensure correctness.