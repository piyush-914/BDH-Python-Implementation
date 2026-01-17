"""
Quick start script for BDH narrative consistency
"""
import os
import sys
sys.path.append('src')

print("="*60)
print("BDH NARRATIVE CONSISTENCY - QUICK START")
print("="*60)

# Step 1: Check data
print("\n[1/5] Checking data...")
assert os.path.exists('data/train.csv'), "❌ train.csv not found!"
assert os.path.exists('data/test.csv'), "❌ test.csv not found!"
assert os.path.exists('data/books'), "❌ books/ directory not found!"

import pandas as pd
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
print(f"✓ Train examples: {len(train_df)}")
print(f"✓ Test examples: {len(test_df)}")
print(f"✓ Columns: {list(train_df.columns)}")

# Count book files
book_files = list(os.listdir('data/books'))
print(f"✓ Book files: {len(book_files)}")

# Step 2: Test imports
print("\n[2/5] Testing imports...")
from bdh_model import BDHNarrativeModel
from data_processing import TokenizerSimple, NarrativeChunker
print("✓ All imports successful")

# Step 3: Test tokenizer
print("\n[3/5] Testing tokenizer...")
tokenizer = TokenizerSimple()
test_text = "Hello, world!"
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert test_text == decoded
print("✓ Tokenizer working")

# Step 4: Test model creation
print("\n[4/5] Testing model...")
model = BDHNarrativeModel(
    vocab_size=256,
    n=1024,
    d=64,
    L=2,
    H=2
)
params = sum(p.numel() for p in model.parameters())
print(f"✓ Model created: {params:,} parameters")

# Step 5: Ready to train
print("\n[5/5] Ready!")
print("\n" + "="*60)
print("NEXT STEPS:")
print("="*60)
print("1. Preprocess data:")
print("   python preprocess.py")
print("\n2. Train model:")
print("   python src/training.py")
print("\n3. Generate predictions:")
print("   python src/inference.py")
print("\n4. Check output:")
print("   head results.csv")
print("="*60)