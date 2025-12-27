#!/usr/bin/env python3
"""
Fix existing phoneme label JSON files to account for encoder temporal subsampling.

This script corrects files that were generated with the old code (frame_duration=0.01)
to use the correct frame duration (0.04) accounting for 4x encoder subsampling.

It:
1. Updates frame_duration from 0.01 to 0.04
2. Scales all timestamps (start/end) by 4x
3. Updates total_duration by 4x

Usage:
    python fix_frame_duration.py \
        --input_dir ./phoneme_labels \
        --backup
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List


def fix_phoneme_labels_file(file_path: str, backup: bool = True) -> bool:
    """
    Fix a single phoneme labels JSON file.
    
    Args:
        file_path: Path to JSON file
        backup: Whether to create a backup before modifying
    
    Returns:
        True if file was fixed, False if no changes needed
    """
    # Read the file
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Check if frame_duration is 0.01 (needs fixing)
    if data.get('frame_duration', 0) != 0.01:
        print(f"  Skipping {Path(file_path).name}: frame_duration is {data.get('frame_duration')}, not 0.01")
        return False
    
    # Create backup if requested
    if backup:
        backup_path = file_path + '.backup'
        with open(backup_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"  Created backup: {Path(backup_path).name}")
    
    # Fix frame_duration
    old_frame_duration = data['frame_duration']
    data['frame_duration'] = 0.04  # 40ms accounting for 4x subsampling
    
    # Fix total_duration
    old_total_duration = data.get('total_duration', 0)
    num_frames = data.get('num_frames', 0)
    data['total_duration'] = num_frames * 0.04
    
    # Fix timestamps in phoneme_labels
    scaling_factor = 0.04 / 0.01  # 4x
    fixed_count = 0
    for label in data.get('phoneme_labels', []):
        if 'start' in label:
            label['start'] = label['start'] * scaling_factor
        if 'end' in label:
            label['end'] = label['end'] * scaling_factor
        fixed_count += 1
    
    # Save the fixed file
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"  Fixed {Path(file_path).name}:")
    print(f"    frame_duration: {old_frame_duration} -> {data['frame_duration']}")
    print(f"    total_duration: {old_total_duration:.2f} -> {data['total_duration']:.2f}")
    print(f"    Scaled {fixed_count} phoneme label timestamps by {scaling_factor}x")
    
    return True


def fix_all_files(input_dir: str, backup: bool = True) -> Dict[str, int]:
    """
    Fix all phoneme label JSON files in a directory.
    
    Args:
        input_dir: Directory containing JSON files
        backup: Whether to create backups
    
    Returns:
        Dictionary with counts of fixed, skipped, and error files
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Directory not found: {input_dir}")
    
    # Find all JSON files
    json_files = list(input_path.glob('*_phoneme_labels.json'))
    
    if not json_files:
        print(f"No phoneme label JSON files found in {input_dir}")
        return {'fixed': 0, 'skipped': 0, 'errors': 0}
    
    print(f"Found {len(json_files)} JSON files in {input_dir}")
    print("=" * 60)
    
    stats = {'fixed': 0, 'skipped': 0, 'errors': 0}
    
    for json_file in json_files:
        try:
            if fix_phoneme_labels_file(str(json_file), backup=backup):
                stats['fixed'] += 1
            else:
                stats['skipped'] += 1
        except Exception as e:
            print(f"  ERROR processing {json_file.name}: {e}")
            stats['errors'] += 1
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Fix existing phoneme label JSON files to account for encoder temporal subsampling'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing phoneme label JSON files'
    )
    parser.add_argument(
        '--backup',
        action='store_true',
        default=True,
        help='Create backup files before modifying (default: True)'
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='Do not create backup files'
    )
    
    args = parser.parse_args()
    
    # Handle backup flag
    create_backup = args.backup and not args.no_backup
    
    print("=" * 60)
    print("Fix Phoneme Label JSON Files - Frame Duration Correction")
    print("=" * 60)
    print(f"Input directory: {args.input_dir}")
    print(f"Create backups: {create_backup}")
    print("=" * 60)
    print()
    print("This will:")
    print("  - Update frame_duration from 0.01 to 0.04 (40ms)")
    print("  - Scale all timestamps (start/end) by 4x")
    print("  - Update total_duration by 4x")
    print()
    
    if create_backup:
        print("Backup files will be created with .backup extension")
    else:
        print("WARNING: No backups will be created!")
    
    print()
    
    # Fix all files
    stats = fix_all_files(args.input_dir, backup=create_backup)
    
    print()
    print("=" * 60)
    print("Summary:")
    print(f"  Fixed: {stats['fixed']} files")
    print(f"  Skipped: {stats['skipped']} files (already correct or different frame_duration)")
    print(f"  Errors: {stats['errors']} files")
    print("=" * 60)


if __name__ == '__main__':
    main()

