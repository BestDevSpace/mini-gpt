# Mini-GPT: Minimal LLM from Scratch

A clean, educational implementation of a Large Language Model using PyTorch. Train on any text data and generate text with a simple interface.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train a Model

```bash
# Basic training
python train.py --data_file your_data.txt --model_name my_model

# Advanced training
python train.py --data_file data.txt --model_name large_model \
    --d_model 512 --num_layers 8 --num_epochs 30 --batch_size 2
```

### 3. Generate Text

```bash
# Interactive chat
python generate.py --model_path models/my_model.pth --interactive

# Single generation
python generate.py --model_path models/my_model.pth --prompt "Hello world"
```

### 4. Fine-tune Existing Model

```bash
# Fine-tune on new data
python finetune.py --pretrained_model models/my_model.pth --data_file new_data.txt --output_name specialized_model

# Fine-tune with frozen layers
python finetune.py --pretrained_model models/my_model.pth --data_file new_data.txt --freeze_layers 4 --learning_rate 1e-5
```

## 📁 Supported Data Formats

### Text Files (.txt)

```
Your training text goes here. The model will learn to generate
text similar to this content. More data = better results.
```

### JSON Files (.json)

```json
[
  {"content": "First document content..."},
  {"content": "Second document content..."}
]
```

## ⚙️ Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data_file` | **Required** | Path to training data file |
| `--model_name` | trained_model | Name for saved model |
| `--num_epochs` | 20 | Training epochs (more = better quality) |
| `--batch_size` | 4 | Batch size (adjust based on GPU memory) |
| `--learning_rate` | 3e-4 | Learning rate |
| `--d_model` | 256 | Model dimension (larger = more capacity) |
| `--num_layers` | 6 | Transformer layers (more = deeper model) |
| `--num_heads` | 8 | Attention heads |
| `--max_length` | 256 | Maximum sequence length |

## 🎯 Training Examples

### Small Model (Fast Training)

```bash
python train.py --data_file data.txt --model_name small_model \
    --d_model 128 --num_layers 4 --num_epochs 10 --batch_size 8
```

### Large Model (Better Quality)

```bash
python train.py --data_file data.txt --model_name large_model \
    --d_model 512 --num_layers 12 --num_epochs 50 --batch_size 2
```

### Custom Configuration

```bash
python train.py --data_file data.txt --model_name custom_model \
    --d_model 256 --num_layers 8 --num_heads 8 --d_ff 1024 \
    --num_epochs 25 --batch_size 4 --learning_rate 1e-4
```

## 🎮 Generation Examples

### Interactive Mode

```bash
python generate.py --model_path models/my_model.pth --interactive
```

### Single Generation

```bash
python generate.py --model_path models/my_model.pth \
    --prompt "The future of AI is" \
    --max_length 200 --temperature 0.8
```

### Creative Generation

```bash
python generate.py --model_path models/my_model.pth \
    --prompt "Once upon a time" \
    --temperature 1.2 --top_k 50
```

## 📊 Model Configurations

### Recommended Settings by Use Case

| Use Case | d_model | num_layers | num_epochs | Batch Size |
|----------|---------|------------|------------|------------|
| **Quick Test** | 128 | 4 | 10 | 8 |
| **General Purpose** | 256 | 6 | 20 | 4 |
| **High Quality** | 512 | 8 | 30 | 2 |
| **Research/Production** | 1024 | 12 | 50 | 1 |

## 🏗️ Architecture

- **Character-level tokenization** (256 ASCII characters)
- **Transformer decoder** with multi-head attention
- **Position embeddings** for sequence understanding
- **Layer normalization** and residual connections
- **Causal masking** for autoregressive generation

## 💡 Training Tips

### Data Preparation

- **Clean text**: Remove unnecessary formatting
- **Sufficient data**: At least 10K-100K characters
- **Consistent style**: Similar writing patterns work best

### Training Strategy

- **Start small**: Test with small model first
- **Monitor loss**: Should decrease steadily
- **Adjust learning rate**: Lower if loss oscillates
- **Use validation**: Split data for evaluation

### Generation Quality

- **Temperature**: 0.7-0.8 for coherent text, 1.0+ for creativity
- **Top-k**: 20-50 for focused generation
- **Prompt quality**: Clear, specific prompts work best

## 📁 Project Structure

```
mini-gpt/
├── model.py          # Transformer architecture
├── tokenizer.py      # Character-level tokenizer
├── train.py          # Training script
├── generate.py       # Generation script
├── example_usage.py  # Usage examples
├── requirements.txt  # Dependencies
└── README.md         # This file
```

## 🔧 Troubleshooting

### Common Issues

**Out of Memory Error**

```bash
# Reduce batch size
python train.py --data_file data.txt --batch_size 1

# Reduce model size
python train.py --data_file data.txt --d_model 128 --num_layers 4
```

**Poor Generation Quality**

```bash
# Train longer
python train.py --data_file data.txt --num_epochs 50

# Use larger model
python train.py --data_file data.txt --d_model 512 --num_layers 8
```

**Training Too Slow**

```bash
# Use smaller model
python train.py --data_file data.txt --d_model 128 --num_layers 4

# Increase batch size
python train.py --data_file data.txt --batch_size 8
```

## 🎓 Educational Value

This implementation demonstrates:

- **Transformer architecture** from scratch
- **Attention mechanisms** and their implementation
- **Training loops** and optimization
- **Text generation** techniques
- **Model serialization** and loading

Perfect for understanding how modern LLMs work under the hood!

## 🔄 Fine-tuning

Fine-tuning allows you to adapt a pre-trained model to new data or domains without training from scratch.

### Fine-tuning Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--pretrained_model` | **Required** | Path to pre-trained model |
| `--data_file` | **Required** | Path to fine-tuning data |
| `--output_name` | finetuned_model | Name for fine-tuned model |
| `--num_epochs` | 10 | Fine-tuning epochs (fewer than training) |
| `--learning_rate` | 1e-5 | Lower learning rate for fine-tuning |
| `--freeze_layers` | None | Number of layers to freeze |

### Fine-tuning Examples

```bash
# Basic fine-tuning
python finetune.py --pretrained_model models/my_model.pth --data_file new_data.txt --output_name specialized_model

# Fine-tuning with frozen layers (faster)
python finetune.py --pretrained_model models/my_model.pth --data_file new_data.txt \
    --freeze_layers 4 --learning_rate 1e-5 --num_epochs 5

# Domain-specific fine-tuning
python finetune.py --pretrained_model models/general_model.pth --data_file code_samples.txt \
    --output_name code_model --learning_rate 5e-6 --num_epochs 15
```

### Fine-tuning Tips

- **Lower learning rate**: Use 1e-5 to 1e-6 for fine-tuning
- **Fewer epochs**: 5-15 epochs usually sufficient
- **Freeze layers**: Freeze early layers to preserve general knowledge
- **Domain data**: Use data similar to your target domain
