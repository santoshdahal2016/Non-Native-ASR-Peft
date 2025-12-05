#!/usr/bin/env python3
"""
Quick script to run phoneme analysis on ASR results
"""

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from experiments.nepali_accent_analysis.analysis.phoneme import PhonemeAnalyzer
from pathlib import Path

def main():
    # Initialize analyzer
    analyzer = PhonemeAnalyzer()
    
    # Define CSV files to analyze
    csv_files = [
        'large-openai-svarah-test.csv',
        'stt_en_conformer_ctc_large-nvidia-svarah-test.csv'
    ]
    
    # Check which files exist
    existing_files = []
    for csv_file in csv_files:
        if Path(csv_file).exists():
            existing_files.append(csv_file)
        else:
            print(f"Warning: {csv_file} not found, skipping...")
    
    if not existing_files:
        print("No CSV files found!")
        return
    
    print("="*80)
    print("PHONEME-LEVEL ASR ERROR ANALYSIS")
    print("="*80)
    print(f"\nAnalyzing {len(existing_files)} model(s)...")
    
    # Compare models
    if len(existing_files) > 1:
        print("\nRunning comparison analysis...")
        analyzer.compare_models(existing_files, output_dir='phoneme_analysis')
    else:
        print(f"\nAnalyzing single model...")
        analyzer.analyze_csv(existing_files[0], output_dir='phoneme_analysis')
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nResults saved in 'phoneme_analysis/' directory")
    print("\nKey insights to look for:")
    print("  1. Substitution errors: which phonemes are confused")
    print("  2. Deletion errors: which phonemes are missed")
    print("  3. Insertion errors: which phonemes are hallucinated")
    print("  4. Patterns in errors (e.g., accent-specific issues)")
    print("\n")

if __name__ == '__main__':
    main()

