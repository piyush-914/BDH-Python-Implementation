"""
Data processing and chunking for narrative consistency task.
Handles loading novels, creating chunks, and preparing data for BDH.
"""

import os
import re
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
from tqdm import tqdm


class TokenizerSimple:
    """
    Simple character-level tokenizer.
    For production, use a proper tokenizer (e.g., from transformers).
    """

    def __init__(self, vocab_size: int = 256):
        """Initialize with basic ASCII characters."""
        self.vocab_size = vocab_size
        # Map characters to IDs (0-255 for ASCII)
        self.char_to_id = {chr(i): i for i in range(vocab_size)}
        self.id_to_char = {i: chr(i) for i in range(vocab_size)}

        # Special tokens
        self.pad_token_id = 0
        self.unk_token_id = 1

    def encode(self, text: str, max_length: Optional[int] = None) -> List[int]:
        """Encode text to token IDs."""
        # Convert to lowercase and handle unknown chars
        tokens = []
        for char in text:
            char_id = self.char_to_id.get(char, self.unk_token_id)
            tokens.append(char_id)

        # Truncate if needed
        if max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]

        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        chars = []
        for token_id in token_ids:
            char = self.id_to_char.get(token_id, '?')
            chars.append(char)
        return ''.join(chars)

    def batch_encode(
            self,
            texts: List[str],
            max_length: int,
            padding: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Batch encode with padding."""
        encoded = [self.encode(text, max_length) for text in texts]

        if padding:
            # Pad to max_length
            for i in range(len(encoded)):
                if len(encoded[i]) < max_length:
                    encoded[i] += [self.pad_token_id] * (max_length - len(encoded[i]))

        return {
            'input_ids': torch.tensor(encoded, dtype=torch.long)
        }


class NarrativeChunker:
    """
    Intelligent chunking of novels by narrative structure.
    From BDH paper guidelines and problem statement.
    """

    def __init__(
            self,
            chunk_size: int = 512,
            overlap: int = 50,
            strategy: str = 'paragraph'
    ):
        """
        Args:
            chunk_size: Maximum tokens per chunk
            overlap: Tokens to overlap between chunks
            strategy: 'paragraph', 'sentence', or 'sliding'
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy = strategy

    def chunk_by_paragraphs(self, text: str) -> List[str]:
        """Chunk by paragraph boundaries (best for narratives)."""
        # Split by double newlines
        paragraphs = re.split(r'\n\s*\n', text)

        chunks = []
        current_chunk = []
        current_length = 0

        for para in paragraphs:
            para_length = len(para)

            if current_length + para_length > self.chunk_size:
                # Save current chunk
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append(chunk_text)

                # Start new chunk with overlap
                if self.overlap > 0 and current_chunk:
                    # Keep last paragraph for overlap
                    current_chunk = [current_chunk[-1], para]
                    current_length = len(current_chunk[-2]) + para_length
                else:
                    current_chunk = [para]
                    current_length = para_length
            else:
                current_chunk.append(para)
                current_length += para_length

        # Add final chunk
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))

        return chunks

    def chunk_by_sentences(self, text: str) -> List[str]:
        """Chunk by sentence boundaries."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+\s+', text)

        chunks = []
        current_chunk = []
        current_length = 0

        for sent in sentences:
            sent_length = len(sent)

            if current_length + sent_length > self.chunk_size:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))

                # Overlap
                if self.overlap > 0 and current_chunk:
                    current_chunk = [current_chunk[-1], sent]
                    current_length = len(current_chunk[-2]) + sent_length
                else:
                    current_chunk = [sent]
                    current_length = sent_length
            else:
                current_chunk.append(sent)
                current_length += sent_length

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def chunk_sliding_window(self, text: str) -> List[str]:
        """Simple sliding window chunking."""
        chunks = []
        stride = self.chunk_size - self.overlap

        for i in range(0, len(text), stride):
            chunk = text[i:i + self.chunk_size]
            if len(chunk) > 0:
                chunks.append(chunk)

        return chunks

    def chunk(self, text: str) -> List[str]:
        """Main chunking method."""
        if self.strategy == 'paragraph':
            return self.chunk_by_paragraphs(text)
        elif self.strategy == 'sentence':
            return self.chunk_by_sentences(text)
        else:
            return self.chunk_sliding_window(text)


class NarrativeDataset(Dataset):
    """
    Dataset for narrative consistency task.
    Updated to match actual CSV format:
    - id, book_name, char, caption (backstory), content, label
    """

    def __init__(
            self,
            csv_path: str,
            books_dir: str,
            tokenizer: TokenizerSimple,
            chunker: NarrativeChunker,
            max_chunks: int = 100,
            chunk_max_length: int = 512,
            backstory_max_length: int = 1024,
            cache_dir: Optional[str] = None
    ):
        self.tokenizer = tokenizer
        self.chunker = chunker
        self.max_chunks = max_chunks
        self.chunk_max_length = chunk_max_length
        self.backstory_max_length = backstory_max_length
        self.books_dir = Path(books_dir)

        # Load CSV
        self.df = pd.read_csv(csv_path)
        print(f"Loaded {len(self.df)} examples from {csv_path}")
        print(f"Columns: {list(self.df.columns)}")

        # Check if this is train or test
        self.is_train = 'label' in self.df.columns

        # Setup cache
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Preprocess
        self.data = self._preprocess_all()

    def _load_novel(self, book_name: str) -> str:
        """Load novel text from file based on book_name."""
        # Try different naming patterns
        possible_names = [
            f"{book_name}.txt",
            f"{book_name.replace(' ', '_')}.txt",
            f"{book_name.replace(' ', '')}.txt",
            f"{book_name.lower()}.txt",
            f"{book_name.lower().replace(' ', '_')}.txt",
        ]

        for name in possible_names:
            novel_path = self.books_dir / name
            if novel_path.exists():
                with open(novel_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()

        # If not found, raise error with helpful message
        raise FileNotFoundError(
            f"Novel file not found for book: '{book_name}'\n"
            f"Tried: {possible_names}\n"
            f"Available files: {list(self.books_dir.glob('*.txt'))[:5]}"
        )

    def _preprocess_example(self, idx: int) -> Dict:
        """Preprocess single example."""
        row = self.df.iloc[idx]

        example_id = int(row['id'])
        book_name = str(row['book_name'])
        char_name = str(row['char'])
        caption = str(row['caption'])  # This is the backstory
        content = str(row['content']) if pd.notna(row['content']) else ""
        label = int(row['label']) if self.is_train else -1

        # Check cache
        if self.cache_dir:
            cache_path = self.cache_dir / f"{example_id}.pt"
            if cache_path.exists():
                return torch.load(cache_path)

        # Load novel
        try:
            novel_text = self._load_novel(book_name)
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            # Use content as fallback if available
            novel_text = content if content else caption

        # Combine content with novel if available
        if content:
            full_text = novel_text + "\n\n" + content
        else:
            full_text = novel_text

        # Chunk novel
        chunks = self.chunker.chunk(full_text)

        # Limit number of chunks
        if len(chunks) > self.max_chunks:
            # Sample evenly
            indices = torch.linspace(
                0, len(chunks) - 1, self.max_chunks
            ).long().tolist()
            chunks = [chunks[i] for i in indices]

        # Tokenize chunks
        chunk_ids = []
        for chunk in chunks:
            ids = self.tokenizer.encode(chunk, self.chunk_max_length)
            # Pad
            if len(ids) < self.chunk_max_length:
                ids += [self.tokenizer.pad_token_id] * (
                        self.chunk_max_length - len(ids)
                )
            chunk_ids.append(ids)

        # Tokenize backstory (caption)
        backstory_text = f"Character: {char_name}\nBackstory: {caption}"
        backstory_ids = self.tokenizer.encode(
            backstory_text,
            self.backstory_max_length
        )
        if len(backstory_ids) < self.backstory_max_length:
            backstory_ids += [self.tokenizer.pad_token_id] * (
                    self.backstory_max_length - len(backstory_ids)
            )

        processed = {
            'id': example_id,
            'book_name': book_name,
            'char_name': char_name,
            'chunk_ids': chunk_ids,
            'backstory_ids': backstory_ids,
            'label': label,
            'num_chunks': len(chunk_ids)
        }

        # Cache
        if self.cache_dir:
            torch.save(processed, cache_path)

        return processed

    def _preprocess_all(self) -> List[Dict]:
        """Preprocess all examples."""
        print("Preprocessing dataset...")
        data = []

        for idx in tqdm(range(len(self.df))):
            try:
                processed = self._preprocess_example(idx)
                data.append(processed)
            except Exception as e:
                print(f"Error processing example {idx}: {e}")
                continue

        print(f"Successfully preprocessed {len(data)} examples")
        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get single example."""
        item = self.data[idx]

        return {
            'id': item['id'],
            'book_name': item['book_name'],
            'char_name': item['char_name'],
            'chunk_ids': torch.tensor(item['chunk_ids'], dtype=torch.long),
            'backstory_ids': torch.tensor(
                item['backstory_ids'],
                dtype=torch.long
            ).unsqueeze(0),
            'label': torch.tensor(item['label'], dtype=torch.long),
            'num_chunks': item['num_chunks']
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate function - UPDATED for new format."""
    ids = [item['id'] for item in batch]
    book_names = [item['book_name'] for item in batch]
    char_names = [item['char_name'] for item in batch]

    # Chunks
    max_chunks = max(item['num_chunks'] for item in batch)

    batch_chunk_ids = []
    for item in batch:
        chunks = item['chunk_ids']
        num_chunks = chunks.shape[0]

        if num_chunks < max_chunks:
            padding = torch.zeros(
                max_chunks - num_chunks,
                chunks.shape[1],
                dtype=torch.long
            )
            chunks = torch.cat([chunks, padding], dim=0)

        batch_chunk_ids.append(chunks)

    chunk_ids = torch.stack(batch_chunk_ids)

    # Backstories
    backstory_ids = torch.cat(
        [item['backstory_ids'] for item in batch],
        dim=0
    )

    # Labels
    labels = torch.stack([item['label'] for item in batch])

    # Num chunks
    num_chunks = torch.tensor(
        [item['num_chunks'] for item in batch],
        dtype=torch.long
    )

    return {
        'ids': ids,
        'book_names': book_names,
        'char_names': char_names,
        'chunk_ids': chunk_ids,
        'backstory_ids': backstory_ids,
        'labels': labels,
        'num_chunks': num_chunks
    }

def create_dataloaders(
        train_csv: str,
        test_csv: str,
        books_dir: str,
        config: Dict,
        cache_dir: str = "./cache/"
) -> Tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders."""

    # Initialize tokenizer
    tokenizer = TokenizerSimple(vocab_size=256)

    # Initialize chunker
    chunker = NarrativeChunker(
        chunk_size=config['data']['chunk_size'],
        overlap=config['data']['overlap'],
        strategy='paragraph'
    )

    # Create datasets
    train_dataset = NarrativeDataset(
        csv_path=train_csv,
        books_dir=books_dir,
        tokenizer=tokenizer,
        chunker=chunker,
        max_chunks=config['data']['max_chunks'],
        chunk_max_length=config['data']['chunk_size'],
        cache_dir=os.path.join(cache_dir, 'train')
    )

    test_dataset = NarrativeDataset(
        csv_path=test_csv,
        books_dir=books_dir,
        tokenizer=tokenizer,
        chunker=chunker,
        max_chunks=config['data']['max_chunks'],
        chunk_max_length=config['data']['chunk_size'],
        cache_dir=os.path.join(cache_dir, 'test')
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader, tokenizer


if __name__ == "__main__":
    # Test data processing
    print("Testing data processing...")

    # Mock config
    config = {
        'data': {
            'chunk_size': 512,
            'overlap': 50,
            'max_chunks': 10
        },
        'training': {
            'batch_size': 2
        }
    }

    # Test tokenizer
    tokenizer = TokenizerSimple()
    text = "Hello, world! This is a test."
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    print(f"Original: {text}")
    print(f"Decoded: {decoded}")
    assert text == decoded, "Tokenizer test failed!"

    # Test chunker
    chunker = NarrativeChunker(chunk_size=100, overlap=20)
    long_text = "This is a paragraph.\n\nThis is another paragraph.\n\n" * 10
    chunks = chunker.chunk(long_text)
    print(f"Created {len(chunks)} chunks")

    print("✓ Data processing test passed!")