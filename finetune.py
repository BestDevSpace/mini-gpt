#!/usr/bin/env python3
"""
Fine-tune an existing Mini-GPT model on new data.
This script loads a pre-trained model and continues training on new data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import argparse
import json
import re

from model import MiniGPT
from tokenizer import SimpleTokenizer


class TextDataset(Dataset):
    """Dataset for fine-tuning text data."""
    
    def __init__(self, text_file, tokenizer, max_length=256, chunk_size=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk_size = chunk_size
        
        # Load and process text data
        self.text_chunks = self.load_and_chunk_text(text_file)
        print(f"Created {len(self.text_chunks)} text chunks for fine-tuning")
        
    def load_and_chunk_text(self, text_file):
        """Load text and split into training chunks."""
        chunks = []
        
        if text_file.endswith('.json'):
            # Load from JSON format
            with open(text_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                # List of documents
                for doc in data:
                    if isinstance(doc, dict) and 'content' in doc:
                        content = doc['content']
                    else:
                        content = str(doc)
                    doc_chunks = self.split_text_into_chunks(content)
                    chunks.extend(doc_chunks)
            else:
                # Single document
                content = str(data)
                chunks = self.split_text_into_chunks(content)
        
        elif text_file.endswith('.txt'):
            # Load from text format
            with open(text_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            chunks = self.split_text_into_chunks(content)
        
        else:
            raise ValueError("Unsupported file format. Use .txt or .json files.")
        
        return chunks
    
    def split_text_into_chunks(self, text):
        """Split text into overlapping chunks for training."""
        chunks = []
        
        # Clean text
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Split by sentences first
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
        
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < self.chunk_size:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def __len__(self):
        return len(self.text_chunks)
    
    def __getitem__(self, idx):
        text = self.text_chunks[idx]
        
        # Encode text
        tokens = self.tokenizer.encode(text)
        
        # Ensure we have at least 2 tokens
        if len(tokens) < 2:
            tokens = [1, 2]  # Use some default tokens
        
        # Truncate to max_length - 1 (since we need input and target)
        if len(tokens) > self.max_length - 1:
            tokens = tokens[:self.max_length - 1]
        
        # Input is all tokens except the last one
        # Target is all tokens except the first one (shifted by 1)
        input_tokens = torch.tensor(tokens[:-1], dtype=torch.long)
        target_tokens = torch.tensor(tokens[1:], dtype=torch.long)
        
        # Pad to max_length - 1
        if len(input_tokens) < self.max_length - 1:
            padding_size = self.max_length - 1 - len(input_tokens)
            input_tokens = torch.cat([input_tokens, torch.zeros(padding_size, dtype=torch.long)])
            target_tokens = torch.cat([target_tokens, torch.zeros(padding_size, dtype=torch.long)])
        
        return input_tokens, target_tokens


def load_pretrained_model(model_path, device):
    """Load a pre-trained model."""
    print(f"Loading pre-trained model from {model_path}...")
    
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['model_config']
    
    # Create model with same configuration
    model = MiniGPT(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        d_ff=config['d_ff'],
        max_seq_len=config['max_seq_len']
    )
    
    # Load pre-trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    print(f"✅ Model loaded successfully!")
    print(f"   Model size: {config['d_model']} dims, {config['num_layers']} layers")
    print(f"   Vocabulary: {config['vocab_size']} tokens")
    
    return model, checkpoint


def finetune_model(model, dataloader, optimizer, device, num_epochs=10, freeze_layers=None):
    """Fine-tune the model on new data."""
    model.train()
    losses = []
    
    # Freeze specific layers if requested
    if freeze_layers:
        print(f"Freezing {freeze_layers} layers...")
        for i, transformer_block in enumerate(model.transformer_blocks):
            if i < freeze_layers:
                for param in transformer_block.parameters():
                    param.requires_grad = False
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc=f'Fine-tuning Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            logits, loss = model(inputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update weights
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        print(f'Fine-tuning Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}')
    
    return losses


def save_finetuned_model(model, tokenizer, original_checkpoint, save_path, finetune_info):
    """Save the fine-tuned model."""
    model_data = {
        'model_state_dict': model.state_dict(),
        'model_config': original_checkpoint['model_config'],
        'tokenizer_type': 'SimpleTokenizer',
        'original_training_info': original_checkpoint.get('training_info', {}),
        'finetune_info': finetune_info
    }
    
    torch.save(model_data, save_path)
    print(f'Fine-tuned model saved to {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Fine-tune Mini-GPT on new data')
    parser.add_argument('--pretrained_model', type=str, required=True, help='Path to pre-trained model')
    parser.add_argument('--data_file', type=str, required=True, help='Path to fine-tuning data file')
    parser.add_argument('--output_name', type=str, default='finetuned_model', help='Name for the fine-tuned model')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of fine-tuning epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='Fine-tuning learning rate (lower than training)')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--freeze_layers', type=int, default=None, help='Number of layers to freeze (0 = freeze all, None = freeze none)')
    parser.add_argument('--plot_loss', action='store_true', help='Plot fine-tuning loss')
    parser.add_argument('--output_dir', type=str, default='./models', help='Directory to save models')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Check if files exist
    if not os.path.exists(args.pretrained_model):
        print(f'Pre-trained model {args.pretrained_model} not found.')
        return
    
    if not os.path.exists(args.data_file):
        print(f'Data file {args.data_file} not found.')
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load pre-trained model
    model, original_checkpoint = load_pretrained_model(args.pretrained_model, device)
    
    # Initialize tokenizer
    tokenizer = SimpleTokenizer()
    
    # Create dataset and dataloader
    print(f'Loading fine-tuning data from {args.data_file}...')
    dataset = TextDataset(args.data_file, tokenizer, model.max_seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Initialize optimizer with lower learning rate for fine-tuning
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    # Fine-tuning info
    finetune_info = {
        'data_file': args.data_file,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'freeze_layers': args.freeze_layers,
        'dataset_size': len(dataset)
    }
    
    # Fine-tune model
    print('Starting fine-tuning...')
    losses = finetune_model(model, dataloader, optimizer, device, args.num_epochs, args.freeze_layers)
    
    # Save fine-tuned model
    model_path = os.path.join(args.output_dir, f'{args.output_name}.pth')
    save_finetuned_model(model, tokenizer, original_checkpoint, model_path, finetune_info)
    
    # Plot fine-tuning loss
    if args.plot_loss:
        plt.figure(figsize=(10, 6))
        plt.plot(losses, 'r-', linewidth=2)
        plt.title('Fine-tuning Loss Over Time')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plot_path = os.path.join(args.output_dir, f'{args.output_name}_finetune_loss.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f'Fine-tuning loss plot saved to {plot_path}')
        plt.show()
    
    print('Fine-tuning completed!')
    print(f'Fine-tuned model saved to: {model_path}')
    print(f'You can now use the model with: python generate.py --model_path {model_path}')


if __name__ == '__main__':
    main()
