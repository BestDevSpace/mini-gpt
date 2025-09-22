#!/usr/bin/env python3
"""
Example usage of Mini-GPT training and generation.
This script demonstrates how to use the general training and generation scripts.
"""

import os
import subprocess
import sys


def create_sample_data():
    """Create sample training data."""
    sample_text = """
    The quick brown fox jumps over the lazy dog. This is a sample text for training our Mini-GPT model.
    
    Artificial intelligence is transforming the world around us. Machine learning algorithms can now process vast amounts of data and make predictions with remarkable accuracy.
    
    Natural language processing has made significant advances in recent years. Large language models can now understand and generate human-like text.
    
    Deep learning neural networks are inspired by the structure of the human brain. They consist of interconnected nodes that process information in layers.
    
    The future of AI looks promising. We are seeing applications in healthcare, finance, education, and many other fields.
    
    Python is a popular programming language for machine learning. It has excellent libraries like PyTorch, TensorFlow, and scikit-learn.
    
    Data science combines statistics, programming, and domain expertise. It helps organizations make data-driven decisions.
    
    Computer vision enables machines to interpret visual information. It's used in autonomous vehicles, medical imaging, and facial recognition.
    
    Reinforcement learning is a type of machine learning where agents learn through interaction with their environment. It's particularly useful for game playing and robotics.
    
    The transformer architecture has revolutionized natural language processing. It uses attention mechanisms to process sequences of data efficiently.
    """
    
    with open('sample_data.txt', 'w', encoding='utf-8') as f:
        f.write(sample_text.strip())
    
    print("✅ Created sample_data.txt")


def run_training_example():
    """Run a training example."""
    print("\n🚀 Training Example")
    print("=" * 50)
    
    # Create sample data
    create_sample_data()
    
    # Training command
    cmd = [
        sys.executable, 'train.py',
        '--data_file', 'sample_data.txt',
        '--model_name', 'example_model',
        '--num_epochs', '5',
        '--d_model', '128',
        '--num_layers', '4',
        '--batch_size', '2',
        '--learning_rate', '1e-3'
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            print("✅ Training completed successfully!")
            return True
        else:
            print(f"❌ Training failed: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("⏰ Training timed out (this is normal for larger models)")
        return False
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False


def run_generation_example():
    """Run a generation example."""
    print("\n🎯 Generation Example")
    print("=" * 50)
    
    model_path = 'models/example_model.pth'
    
    if not os.path.exists(model_path):
        print(f"❌ Model {model_path} not found. Please run training first.")
        return False
    
    # Generation command
    cmd = [
        sys.executable, 'generate.py',
        '--model_path', model_path,
        '--prompt', 'The future of AI is',
        '--max_length', '100',
        '--temperature', '0.8'
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            print("✅ Generation completed!")
            print("\nGenerated text:")
            print("-" * 40)
            print(result.stdout)
            return True
        else:
            print(f"❌ Generation failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error during generation: {e}")
        return False


def show_usage_examples():
    """Show usage examples."""
    print("\n📖 Usage Examples")
    print("=" * 50)
    
    examples = [
        {
            "title": "Train on your own text file",
            "command": "python train.py --data_file my_data.txt --model_name my_model"
        },
        {
            "title": "Train with custom configuration",
            "command": "python train.py --data_file data.txt --model_name large_model --d_model 512 --num_layers 8 --num_epochs 30"
        },
        {
            "title": "Generate text interactively",
            "command": "python generate.py --model_path models/my_model.pth --interactive"
        },
        {
            "title": "Generate with specific prompt",
            "command": "python generate.py --model_path models/my_model.pth --prompt 'Hello world' --max_length 200"
        },
        {
            "title": "Train on JSON data",
            "command": "python train.py --data_file structured_data.json --model_name json_model"
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n{i}. {example['title']}:")
        print(f"   {example['command']}")


def main():
    print("🎯 Mini-GPT Usage Examples")
    print("=" * 50)
    
    # Check if required files exist
    required_files = ['train.py', 'generate.py', 'model.py', 'tokenizer.py']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        return
    
    print("✅ All required files found")
    
    # Show usage examples
    show_usage_examples()
    
    # Ask user if they want to run the example
    response = input("\nWould you like to run a quick training and generation example? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        # Run training example
        if run_training_example():
            # Run generation example
            run_generation_example()
        
        # Clean up
        if os.path.exists('sample_data.txt'):
            os.remove('sample_data.txt')
            print("\n🧹 Cleaned up sample data file")
    
    print("\n✨ Example completed!")
    print("\nFor more information, see README.md")


if __name__ == '__main__':
    main()
