#!/usr/bin/env python3
"""
General Mini-GPT Text Generation Script
Generates text using a trained Mini-GPT model.
"""

import torch
import argparse
import random
import os

from model import MiniGPT
from tokenizer import SimpleTokenizer


class TextGenerator:
    """General text generator powered by Mini-GPT."""
    
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = self.load_model(model_path)
        self.tokenizer = SimpleTokenizer()
        self.training_info = self.get_training_info(model_path)
    
    def load_model(self, model_path):
        """Load a trained model."""
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint['model_config']
        
        model = MiniGPT(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            num_heads=config['num_heads'],
            num_layers=config['num_layers'],
            d_ff=config['d_ff'],
            max_seq_len=config['max_seq_len']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def get_training_info(self, model_path):
        """Get training information from the model."""
        checkpoint = torch.load(model_path, map_location=self.device)
        return checkpoint.get('training_info', {})
    
    def generate_text(self, prompt, max_length=200, temperature=0.8, top_k=50, top_p=None):
        """Generate text given a prompt."""
        with torch.no_grad():
            generated_tokens = self.model.generate(
                prompt,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
            
            generated_text = self.tokenizer.decode(generated_tokens)
            
            # Clean up the response
            generated_text = self.clean_text(generated_text)
            
            return generated_text
    
    def clean_text(self, text):
        """Clean and format the generated text."""
        # Remove any control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        # Remove extra whitespace
        import re
        text = re.sub(r'\s+', ' ', text)
        
        # Remove incomplete sentences at the end
        sentences = text.split('.')
        if len(sentences) > 1 and len(sentences[-1].strip()) < 10:
            text = '.'.join(sentences[:-1]) + '.'
        
        return text.strip()
    
    def interactive_session(self):
        """Start an interactive text generation session."""
        print("🚀 Mini-GPT Text Generator")
        print("=" * 50)
        
        # Show model info
        if self.training_info:
            print("Model Information:")
            if 'data_file' in self.training_info:
                print(f"  Trained on: {self.training_info['data_file']}")
            if 'model_config' in self.training_info:
                config = self.training_info['model_config']
                print(f"  Model size: {config.get('d_model', 'N/A')} dims, {config.get('num_layers', 'N/A')} layers")
            print()
        
        print("Enter text prompts to generate continuations.")
        print("Type 'quit' to exit, 'help' for options.")
        print("=" * 50)
        
        while True:
            try:
                prompt = input("\n📝 Your prompt: ").strip()
                
                if prompt.lower() in ['quit', 'exit', 'bye']:
                    print("👋 Goodbye!")
                    break
                
                if prompt.lower() == 'help':
                    self.show_help()
                    continue
                
                if not prompt:
                    continue
                
                print("\n🤖 Generated text:")
                print("-" * 40)
                
                # Generate response
                response = self.generate_text(prompt, max_length=150, temperature=0.8)
                print(response)
                print("-" * 40)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def show_help(self):
        """Show help information."""
        print("\n📖 Help:")
        print("  - Enter any text to generate a continuation")
        print("  - The model will try to complete your prompt")
        print("  - Use 'quit' to exit")
        print("  - Use 'help' to show this message")
        print("\n💡 Tips:")
        print("  - Start with a clear, specific prompt")
        print("  - The model works best with text similar to its training data")
        print("  - Try different prompts to see various outputs")


def main():
    parser = argparse.ArgumentParser(description='Generate text using trained Mini-GPT')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--prompt', type=str, help='Text prompt for generation')
    parser.add_argument('--interactive', action='store_true', help='Start interactive session')
    parser.add_argument('--max_length', type=int, default=200, help='Maximum generation length')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=50, help='Top-k sampling')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')
    parser.add_argument('--output_file', type=str, help='Save generated text to file')
    
    args = parser.parse_args()
    
    # Set random seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f'❌ Model file {args.model_path} not found.')
        return
    
    # Load generator
    try:
        generator = TextGenerator(args.model_path, device)
        print('✅ Model loaded successfully!')
    except Exception as e:
        print(f'❌ Error loading model: {e}')
        return
    
    if args.interactive or not args.prompt:
        # Interactive mode
        generator.interactive_session()
    else:
        # Single generation mode
        print(f"📝 Prompt: {args.prompt}")
        print("\n🤖 Generated text:")
        print("-" * 40)
        
        response = generator.generate_text(
            args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k
        )
        
        print(response)
        print("-" * 40)
        
        # Save to file if requested
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(f"Prompt: {args.prompt}\n\n")
                f.write(f"Generated: {response}\n")
            print(f"💾 Output saved to {args.output_file}")


if __name__ == '__main__':
    main()
