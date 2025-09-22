#!/usr/bin/env python3
"""
General Mini-GPT Training Script
Trains a Mini-GPT model on any text data provided in a file.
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
    """Dataset for any text data."""
    
    def __init__(self, text_file, tokenizer, max_length=256, chunk_size=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk_size = chunk_size
        
        # Load and process text data
        self.text_chunks = self.load_and_chunk_text(text_file)
        print(f"Created {len(self.text_chunks)} text chunks for training")
        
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


def train_model(model, dataloader, optimizer, device, num_epochs=20):
    """Train the model."""
    model.train()
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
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
        print(f'Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}')
    
    return losses


def save_model(model, tokenizer, save_path, training_info=None):
    """Save the trained model."""
    model_data = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'vocab_size': model.vocab_size,
            'd_model': model.d_model,
            'num_heads': model.transformer_blocks[0].attention.num_heads,
            'num_layers': len(model.transformer_blocks),
            'd_ff': model.transformer_blocks[0].feed_forward.linear1.out_features,
            'max_seq_len': model.max_seq_len
        },
        'tokenizer_type': 'SimpleTokenizer',
        'training_info': training_info or {}
    }
    
    torch.save(model_data, save_path)
    print(f'Model saved to {save_path}')


def plot_training_loss(losses, save_path=None):
    """Plot training loss curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(losses, 'b-', linewidth=2)
    plt.title('Training Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Training loss plot saved to {save_path}')
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Train Mini-GPT on any text data')
    parser.add_argument('--data_file', type=str, required=True, help='Path to training data file (.txt or .json)')
    parser.add_argument('--model_name', type=str, default='trained_model', help='Name for the saved model')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--max_length', type=int, default=256, help='Maximum sequence length')
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--d_ff', type=int, default=1024, help='Feed-forward dimension')
    parser.add_argument('--chunk_size', type=int, default=512, help='Text chunk size for processing')
    parser.add_argument('--plot_loss', action='store_true', help='Plot training loss')
    parser.add_argument('--output_dir', type=str, default='./models', help='Directory to save models')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Check if data file exists
    if not os.path.exists(args.data_file):
        print(f'Data file {args.data_file} not found.')
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize tokenizer
    tokenizer = SimpleTokenizer()
    print(f'Tokenizer vocabulary size: {tokenizer.vocab_size}')
    
    # Create dataset and dataloader
    print(f'Loading data from {args.data_file}...')
    dataset = TextDataset(args.data_file, tokenizer, args.max_length, args.chunk_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Initialize model
    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        max_seq_len=args.max_length
    ).to(device)
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {param_count:,}')
    
    # Initialize optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    # Training info
    training_info = {
        'data_file': args.data_file,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'model_config': {
            'd_model': args.d_model,
            'num_heads': args.num_heads,
            'num_layers': args.num_layers,
            'd_ff': args.d_ff,
            'max_seq_len': args.max_length
        },
        'dataset_size': len(dataset)
    }
    
    # Train model
    print('Starting training...')
    losses = train_model(model, dataloader, optimizer, device, args.num_epochs)
    
    # Save model
    model_path = os.path.join(args.output_dir, f'{args.model_name}.pth')
    save_model(model, tokenizer, model_path, training_info)
    
    # Plot training loss
    if args.plot_loss:
        plot_path = os.path.join(args.output_dir, f'{args.model_name}_loss.png')
        plot_training_loss(losses, plot_path)
    
    print('Training completed!')
    print(f'Model saved to: {model_path}')
    print(f'You can now use the model with: python generate.py --model_path {model_path}')


if __name__ == '__main__':
    main()
