class SimpleTokenizer:
    """Simple character-level tokenizer for ASCII text."""
    
    def __init__(self):
        # Create vocabulary mapping for ASCII characters
        self.vocab_size = 256  # ASCII range 0-255
        self.char_to_idx = {chr(i): i for i in range(256)}
        self.idx_to_char = {i: chr(i) for i in range(256)}
        
        # Special tokens
        self.pad_token = 0
        self.unk_token = 1
        
    def encode(self, text):
        """Convert text to list of token indices."""
        return [self.char_to_idx.get(char, self.unk_token) for char in text]
    
    def decode(self, tokens):
        """Convert list of token indices back to text."""
        return ''.join([self.idx_to_char.get(token, '?') for token in tokens])
    
    def encode_batch(self, texts):
        """Encode a batch of texts."""
        return [self.encode(text) for text in texts]
    
    def decode_batch(self, token_batches):
        """Decode a batch of token sequences."""
        return [self.decode(tokens) for tokens in token_batches]


class WordTokenizer:
    """Simple word-level tokenizer."""
    
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.word_counts = {}
        
        # Special tokens
        self.pad_token = 0
        self.unk_token = 1
        self.eos_token = 2
        
        # Initialize with special tokens
        self.word_to_idx['<PAD>'] = self.pad_token
        self.word_to_idx['<UNK>'] = self.unk_token
        self.word_to_idx['<EOS>'] = self.eos_token
        
        self.idx_to_word[self.pad_token] = '<PAD>'
        self.idx_to_word[self.unk_token] = '<UNK>'
        self.idx_to_word[self.eos_token] = '<EOS>'
        
        self.next_idx = 3
    
    def build_vocab(self, texts):
        """Build vocabulary from a list of texts."""
        # Count word frequencies
        for text in texts:
            words = text.lower().split()
            for word in words:
                self.word_counts[word] = self.word_counts.get(word, 0) + 1
        
        # Sort by frequency and take top vocab_size - 3 (for special tokens)
        sorted_words = sorted(self.word_counts.items(), key=lambda x: x[1], reverse=True)
        
        for word, count in sorted_words[:self.vocab_size - 3]:
            if word not in self.word_to_idx:
                self.word_to_idx[word] = self.next_idx
                self.idx_to_word[self.next_idx] = word
                self.next_idx += 1
    
    def encode(self, text):
        """Convert text to list of token indices."""
        words = text.lower().split()
        tokens = []
        for word in words:
            if word in self.word_to_idx:
                tokens.append(self.word_to_idx[word])
            else:
                tokens.append(self.unk_token)
        tokens.append(self.eos_token)  # Add end-of-sequence token
        return tokens
    
    def decode(self, tokens):
        """Convert list of token indices back to text."""
        words = []
        for token in tokens:
            if token in self.idx_to_word:
                word = self.idx_to_word[token]
                if word not in ['<PAD>', '<UNK>', '<EOS>']:
                    words.append(word)
        return ' '.join(words)
    
    def encode_batch(self, texts):
        """Encode a batch of texts."""
        return [self.encode(text) for text in texts]
    
    def decode_batch(self, token_batches):
        """Decode a batch of token sequences."""
        return [self.decode(tokens) for tokens in token_batches]
