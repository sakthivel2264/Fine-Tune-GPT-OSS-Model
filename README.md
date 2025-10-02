# Fine-Tune GPT OSS Model

A project for fine-tuning open-source GPT models using LoRA (Low-Rank Adaptation) with the HuggingFace ecosystem. This implementation fine-tunes the `openai/gpt-oss-20b` model using supervised fine-tuning (SFT) with custom conversational datasets.

## Overview

This project provides a complete pipeline for fine-tuning large language models using Parameter Efficient Fine-Tuning (PEFT) techniques. The implementation uses LoRA adapters to efficiently train models while maintaining computational efficiency and reducing memory requirements.

### Key Features

- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning using LoRA adapters
- **Custom Training Pipeline**: Configurable training with support for various hyperparameters
- **Multi-turn Conversations**: Support for conversational data with system, user, and assistant roles
- **Hugging Face Integration**: Seamless integration with HuggingFace Hub for model sharing
- **GPU Optimization**: Support for mixed precision training (BF16) and gradient checkpointing

## Project Structure

```
Fine_Tune_GPT_OSS_Model/
├── finetune.py          # Main training script
├── test.py              # Model testing and inference script
├── steps.txt            # Quick setup instructions
├── data/
│   └── train.jsonl      # Training dataset in conversational format
└── README.md           # This file
```

## Requirements

### Dependencies

Install the required packages using pip:

```bash
pip install "torch" "trl>=0.20.0" "peft>=0.17.0" "transformers>=4.55.0" datasets
```

### System Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- Sufficient GPU memory (20B model requires significant VRAM)
- HuggingFace account (for model access and optional Hub integration)

## Quick Start

### 1. Setup Authentication

First, login to HuggingFace to access the base model:

```bash
huggingface-cli login
```

### 2. Prepare Training Data

The training data should be in JSONL format with conversational messages. See `data/train.jsonl` for example format:

```jsonl
{"messages":[
  {"role":"developer","content":"You are a helpful assistant..."},
  {"role":"user","content":"What is 13 + 29?"},
  {"role":"assistant","name":"analysis","content":"Add 13 and 29: 13+20=33, 33+9=42."},
  {"role":"assistant","name":"final","content":"42"}
]}
```

### 3. Fine-tune the Model

Run the training script with default settings:

```bash
python finetune.py --bf16
```

Or with custom parameters:

```bash
python finetune.py \
    --model_id "openai/gpt-oss-20b" \
    --train_path "data/train.jsonl" \
    --output_dir "my-finetuned-model" \
    --lr 2e-4 \
    --epochs 3 \
    --per_device_batch 2 \
    --grad_accum 8 \
    --bf16
```

### 4. Test the Fine-tuned Model

Use the test script to evaluate your fine-tuned model:

```bash
python test.py
```

## Configuration Options

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_id` | `"openai/gpt-oss-20b"` | Base model from HuggingFace Hub |
| `--train_path` | `"data/train.jsonl"` | Path to training data |
| `--output_dir` | `"gpt-oss-ft"` | Output directory for checkpoints |
| `--lr` | `2e-4` | Learning rate |
| `--epochs` | `1` | Number of training epochs |
| `--per_device_batch` | `4` | Batch size per device |
| `--grad_accum` | `4` | Gradient accumulation steps |
| `--max_len` | `2048` | Maximum sequence length |
| `--warmup_ratio` | `0.03` | Warmup ratio for learning rate |
| `--bf16` | `False` | Enable mixed precision training |

### LoRA Configuration

The project uses LoRA with the following configuration:
- **Rank (r)**: 8
- **Alpha**: 16
- **Target modules**: All linear layers
- **Dropout**: Default (0.1)

Specific target parameters are configured for expert layers in the mixture-of-experts architecture.

## Data Format

The training data should follow the conversational format with these roles:

- `developer`: System instructions or context
- `user`: User queries or prompts  
- `assistant`: Model responses (can include named responses like "analysis" and "final")

Example conversation structure:
```json
{
  "messages": [
    {"role": "developer", "content": "System prompt"},
    {"role": "user", "content": "User question"},
    {"role": "assistant", "name": "analysis", "content": "Reasoning"},
    {"role": "assistant", "name": "final", "content": "Final answer"}
  ]
}
```

## Model Testing

The `test.py` script demonstrates how to:

1. Load the base model
2. Apply LoRA adapters
3. Merge and unload the model for inference
4. Generate responses using the fine-tuned model

## Advanced Usage

### Pushing to HuggingFace Hub

To upload your fine-tuned model to HuggingFace Hub:

```bash
python finetune.py --push_to_hub --hub_repo "your-username/your-model-name"
```

### Custom Dataset

Replace `data/train.jsonl` with your own conversational dataset following the same format.

### GPU Memory Optimization

For limited GPU memory, adjust these parameters:
- Reduce `--per_device_batch` 
- Increase `--grad_accum` to maintain effective batch size
- Enable `--bf16` for mixed precision training
- Use gradient checkpointing (enabled by default)

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or enable gradient checkpointing
2. **Model Access Denied**: Ensure you're logged into HuggingFace and have access to the base model
3. **Slow Training**: Enable BF16 mixed precision training with `--bf16`

### Performance Tips

- Use multiple GPUs with appropriate `device_map="auto"`
- Optimize batch size and gradient accumulation for your hardware
- Monitor GPU utilization and adjust parameters accordingly

## License

This project is intended for educational and research purposes. Please check the license of the base model (`openai/gpt-oss-20b`) for any usage restrictions.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this fine-tuning pipeline.

## Acknowledgments

- Built with [HuggingFace Transformers](https://github.com/huggingface/transformers)
- Uses [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl) for training
- Implements [PEFT](https://github.com/huggingface/peft) for efficient fine-tuning