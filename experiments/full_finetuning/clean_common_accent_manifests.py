"""
Clean common accent manifest files by removing unicode escape sequences,
quotes around words, and <word> tags.

Usage:
    python clean_common_accent_manifests.py
"""

import json
import re
import unicodedata
from pathlib import Path


def clean_text(text: str) -> str:
    """
    Clean text by:
    1. Normalizing unicode characters to ASCII equivalents
    2. Removing quotes around words (e.g., "word" -> word)
    3. Removing <word> tags
    4. Normalizing whitespace
    """
    # Normalize unicode characters to ASCII equivalents where possible
    # Replace various quotation marks with standard quotes
    text = text.replace('\u2019', "'")  # Right single quotation mark -> apostrophe
    text = text.replace('\u2018', "'")  # Left single quotation mark -> apostrophe
    text = text.replace('\u201c', '"')  # Left double quotation mark -> double quote
    text = text.replace('\u201d', '"')  # Right double quotation mark -> double quote
    text = text.replace('\u2013', '-')  # En dash -> hyphen
    text = text.replace('\u2014', '--')  # Em dash -> double hyphen
    text = text.replace('\u2026', '...')  # Ellipsis -> three dots
    
    # Remove problematic unicode characters that might cause tokenization issues
    text = text.replace('\u2047', '')  # Double question mark (⁇) - often used for unknown tokens
    text = text.replace('\u2048', '')  # Question exclamation mark
    text = text.replace('\u2049', '')  # Exclamation question mark
    text = text.replace('\ufffd', '')  # Replacement character ()
    text = text.replace('\u200b', '')  # Zero-width space
    text = text.replace('\u200c', '')  # Zero-width non-joiner
    text = text.replace('\u200d', '')  # Zero-width joiner
    text = text.replace('\ufeff', '')  # Zero-width no-break space (BOM)
    
    # Remove <word> tags if they exist
    text = re.sub(r'<word>', '', text)
    text = re.sub(r'</word>', '', text)
    
    # Remove all double quotes (they're not needed for ASR training)
    # First remove complete quoted phrases
    text = re.sub(r'"([^"]+)"', r'\1', text)  # Remove double quotes around any content
    
    # Then remove any remaining standalone/orphaned double quotes
    text = text.replace('"', '')  # Remove all remaining double quotes
    
    # Remove single quotes around words/phrases (but preserve apostrophes in contractions like "don't")
    # Only remove single quotes that are clearly quotation marks, not apostrophes
    text = re.sub(r"'([^']+)'", r'\1', text)  # Remove single quotes around phrases
    # Note: Apostrophes in contractions (don't, it's, etc.) are preserved as they're part of the word
    
    # Remove punctuation marks (ASR CTC models typically don't use punctuation)
    # Remove periods, commas, exclamation marks, question marks, semicolons, colons
    text = text.replace('.', '')  # Period
    text = text.replace(',', '')  # Comma
    text = text.replace('!', '')  # Exclamation mark
    text = text.replace('?', '')  # Question mark
    text = text.replace(';', '')  # Semicolon
    text = text.replace(':', '')  # Colon
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    return text.strip()


def clean_manifest_file(manifest_path: str, output_path: str = None):
    """
    Clean a manifest JSONL file.
    
    Args:
        manifest_path: Path to the input manifest file
        output_path: Path to save cleaned manifest (if None, overwrites input)
    """
    if output_path is None:
        output_path = manifest_path
    
    manifest_path = Path(manifest_path)
    output_path = Path(output_path)
    
    print(f"Cleaning manifest: {manifest_path}")
    
    cleaned_entries = []
    total_entries = 0
    
    # Read and clean entries
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                entry = json.loads(line)
                total_entries += 1
                
                # Clean the text field
                original_text = entry.get('text', '')
                cleaned_text = clean_text(original_text)
                entry['text'] = cleaned_text
                
                cleaned_entries.append(entry)
                
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON line: {e}")
                continue
    
    # Write cleaned entries
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in cleaned_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"Cleaned {total_entries} entries")
    print(f"Saved to: {output_path}")
    print()


if __name__ == "__main__":
    train_manifest = "/mnt/diyo_data/datasets/common_accent/train_manifest.json"
    val_manifest = "/mnt/diyo_data/datasets/common_accent/val_manifest.json"
    
    # Clean both manifests
    clean_manifest_file(train_manifest)
    clean_manifest_file(val_manifest)
    
    print("="*50)
    print("Manifest cleaning complete!")
    print("="*50)

