#!/usr/bin/env python3
"""
Normalize the text field in a JSON manifest file using Whisper's EnglishTextNormalizer.
"""

import json
from whisper.normalizers import EnglishTextNormalizer

def normalize_manifest(input_file, output_file):
    """
    Read a JSONL manifest file, normalize the 'text' field, and save to output file.
    """
    normalizer = EnglishTextNormalizer()
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line_num, line in enumerate(f_in, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                # Parse JSON object
                data = json.loads(line)
                
                # Normalize the text field
                if 'text' in data:
                    original_text = data['text']
                    normalized_text = normalizer(original_text)
                    data['text'] = normalized_text
                
                # Write normalized JSON object
                f_out.write(json.dumps(data, ensure_ascii=False) + '\n')
                
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping line {line_num} due to JSON decode error: {e}")
                continue
            except Exception as e:
                print(f"Warning: Error processing line {line_num}: {e}")
                continue
    
    print(f"Normalization complete. Output saved to: {output_file}")

if __name__ == "__main__":
    input_file = "/mnt/diyo_data/datasets/svarah/test_manifest.json"
    output_file = "/mnt/diyo_data/datasets/svarah/test_manifest_normalized.json"
    
    normalize_manifest(input_file, output_file)

