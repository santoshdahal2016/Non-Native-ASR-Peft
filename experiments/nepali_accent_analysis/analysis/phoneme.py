"""
Phoneme-level Analysis for ASR Error Detection
Analyzes where ASR systems make errors at the phoneme level
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import json
import re
from pathlib import Path
import argparse

try:
    from g2p_en import G2p
    G2P_AVAILABLE = True
except ImportError:
    G2P_AVAILABLE = False
    print("Warning: g2p_en not installed. Install with: pip install g2p-en")

try:
    import jellyfish
    JELLYFISH_AVAILABLE = True
except ImportError:
    JELLYFISH_AVAILABLE = False
    print("Warning: jellyfish not installed. Install with: pip install jellyfish")


class PhonemeAnalyzer:
    """Analyzes phoneme-level errors in ASR systems"""
    
    def __init__(self):
        if G2P_AVAILABLE:
            self.g2p = G2p()
        else:
            self.g2p = None
            
    def text_to_phonemes(self, text):
        """Convert text to phonemes using G2P"""
        if self.g2p is None:
            # Fallback: use character-level analysis
            return list(text.lower().replace(' ', '|'))
        
        try:
            # Clean text
            text = text.lower().strip()
            phonemes = self.g2p(text)
            # Filter out space markers
            phonemes = [p for p in phonemes if p != ' ']
            return phonemes
        except Exception as e:
            print(f"Error converting '{text}' to phonemes: {e}")
            return list(text.lower().replace(' ', '|'))
    
    def levenshtein_alignment(self, ref, hyp):
        """
        Compute Levenshtein alignment between reference and hypothesis phonemes
        Returns: list of (ref_phoneme, hyp_phoneme, error_type)
        """
        n, m = len(ref), len(hyp)
        
        # Create DP table
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        
        # Initialize
        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j
        
        # Fill DP table
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if ref[i-1] == hyp[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(
                        dp[i-1][j],      # deletion
                        dp[i][j-1],      # insertion
                        dp[i-1][j-1]     # substitution
                    )
        
        # Backtrack to get alignment
        alignment = []
        i, j = n, m
        
        while i > 0 or j > 0:
            if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
                alignment.append((ref[i-1], hyp[j-1], 'correct'))
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
                alignment.append((ref[i-1], hyp[j-1], 'substitution'))
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
                alignment.append((ref[i-1], '<DEL>', 'deletion'))
                i -= 1
            elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
                alignment.append(('<INS>', hyp[j-1], 'insertion'))
                j -= 1
            else:
                break
        
        alignment.reverse()
        return alignment, dp[n][m]
    
    def analyze_errors(self, ref_text, hyp_text):
        """Analyze errors between reference and hypothesis"""
        ref_phonemes = self.text_to_phonemes(ref_text)
        hyp_phonemes = self.text_to_phonemes(hyp_text)
        
        alignment, distance = self.levenshtein_alignment(ref_phonemes, hyp_phonemes)
        
        errors = {
            'substitutions': [],
            'deletions': [],
            'insertions': [],
            'correct': []
        }
        
        for ref_ph, hyp_ph, err_type in alignment:
            if err_type == 'substitution':
                errors['substitutions'].append((ref_ph, hyp_ph))
            elif err_type == 'deletion':
                errors['deletions'].append(ref_ph)
            elif err_type == 'insertion':
                errors['insertions'].append(hyp_ph)
            elif err_type == 'correct':
                errors['correct'].append(ref_ph)
        
        return {
            'errors': errors,
            'alignment': alignment,
            'distance': distance,
            'ref_phonemes': ref_phonemes,
            'hyp_phonemes': hyp_phonemes,
            'per': distance / len(ref_phonemes) if len(ref_phonemes) > 0 else 0
        }
    
    def analyze_csv(self, csv_path, output_dir=None):
        """Analyze a CSV file containing ASR results"""
        print(f"\nAnalyzing: {csv_path}")
        df = pd.read_csv(csv_path)
        
        if output_dir is None:
            output_dir = Path(csv_path).parent / 'phoneme_analysis'
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Use normalized columns if available
        if 'normalized_reference' in df.columns and 'normalized_hypothesis' in df.columns:
            ref_col = 'normalized_reference'
            hyp_col = 'normalized_hypothesis'
        else:
            ref_col = 'ground_truth'
            hyp_col = 'hypothesis'
        
        results = []
        all_substitutions = Counter()
        all_deletions = Counter()
        all_insertions = Counter()
        total_phonemes = 0
        total_errors = 0
        
        print(f"Processing {len(df)} samples...")
        
        for idx, row in df.iterrows():
            if idx % 100 == 0:
                print(f"  Progress: {idx}/{len(df)}")
            
            ref_text = str(row[ref_col])
            hyp_text = str(row[hyp_col])
            
            analysis = self.analyze_errors(ref_text, hyp_text)
            
            # Accumulate statistics
            for sub in analysis['errors']['substitutions']:
                all_substitutions[sub] += 1
            for dele in analysis['errors']['deletions']:
                all_deletions[dele] += 1
            for ins in analysis['errors']['insertions']:
                all_insertions[ins] += 1
            
            total_phonemes += len(analysis['ref_phonemes'])
            total_errors += analysis['distance']
            
            results.append({
                'path': row.get('path', idx),
                'ref_text': ref_text,
                'hyp_text': hyp_text,
                'per': analysis['per'],
                'distance': analysis['distance'],
                'num_substitutions': len(analysis['errors']['substitutions']),
                'num_deletions': len(analysis['errors']['deletions']),
                'num_insertions': len(analysis['errors']['insertions']),
            })
        
        # Calculate overall statistics
        overall_per = total_errors / total_phonemes if total_phonemes > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"PHONEME ERROR ANALYSIS RESULTS")
        print(f"{'='*60}")
        print(f"Total samples: {len(df)}")
        print(f"Total phonemes: {total_phonemes}")
        print(f"Total errors: {total_errors}")
        print(f"Phoneme Error Rate (PER): {overall_per:.2%}")
        print(f"\nError breakdown:")
        print(f"  Substitutions: {sum(all_substitutions.values())} ({sum(all_substitutions.values())/total_errors*100:.1f}%)")
        print(f"  Deletions: {sum(all_deletions.values())} ({sum(all_deletions.values())/total_errors*100:.1f}%)")
        print(f"  Insertions: {sum(all_insertions.values())} ({sum(all_insertions.values())/total_errors*100:.1f}%)")
        
        # Save detailed results
        results_df = pd.DataFrame(results)
        results_file = output_dir / f"{Path(csv_path).stem}_phoneme_results.csv"
        results_df.to_csv(results_file, index=False)
        print(f"\nDetailed results saved to: {results_file}")
        
        # Generate error reports
        self.generate_error_report(
            all_substitutions, all_deletions, all_insertions,
            output_dir, Path(csv_path).stem
        )
        
        return {
            'results_df': results_df,
            'per': overall_per,
            'substitutions': all_substitutions,
            'deletions': all_deletions,
            'insertions': all_insertions,
            'total_phonemes': total_phonemes,
            'total_errors': total_errors
        }
    
    def generate_error_report(self, substitutions, deletions, insertions, output_dir, prefix):
        """Generate detailed error reports"""
        
        # Top substitution errors
        print(f"\n{'='*60}")
        print("TOP 20 SUBSTITUTION ERRORS")
        print(f"{'='*60}")
        print(f"{'Reference':<15} {'Hypothesis':<15} {'Count':>10}")
        print("-" * 60)
        for (ref, hyp), count in substitutions.most_common(20):
            print(f"{ref:<15} {hyp:<15} {count:>10}")
        
        # Top deletion errors
        print(f"\n{'='*60}")
        print("TOP 20 DELETION ERRORS (Missing Phonemes)")
        print(f"{'='*60}")
        print(f"{'Phoneme':<20} {'Count':>10}")
        print("-" * 60)
        for phoneme, count in deletions.most_common(20):
            print(f"{phoneme:<20} {count:>10}")
        
        # Top insertion errors
        print(f"\n{'='*60}")
        print("TOP 20 INSERTION ERRORS (Extra Phonemes)")
        print(f"{'='*60}")
        print(f"{'Phoneme':<20} {'Count':>10}")
        print("-" * 60)
        for phoneme, count in insertions.most_common(20):
            print(f"{phoneme:<20} {count:>10}")
        
        # Save to files
        sub_file = output_dir / f"{prefix}_substitutions.txt"
        del_file = output_dir / f"{prefix}_deletions.txt"
        ins_file = output_dir / f"{prefix}_insertions.txt"
        
        with open(sub_file, 'w') as f:
            f.write("Reference\tHypothesis\tCount\n")
            for (ref, hyp), count in substitutions.most_common():
                f.write(f"{ref}\t{hyp}\t{count}\n")
        
        with open(del_file, 'w') as f:
            f.write("Phoneme\tCount\n")
            for phoneme, count in deletions.most_common():
                f.write(f"{phoneme}\t{count}\n")
        
        with open(ins_file, 'w') as f:
            f.write("Phoneme\tCount\n")
            for phoneme, count in insertions.most_common():
                f.write(f"{phoneme}\t{count}\n")
        
        print(f"\nDetailed error files saved to:")
        print(f"  - {sub_file}")
        print(f"  - {del_file}")
        print(f"  - {ins_file}")
    
    def compare_models(self, csv_paths, output_dir=None):
        """Compare phoneme errors across multiple ASR models"""
        if output_dir is None:
            output_dir = Path('phoneme_analysis_comparison')
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        all_results = {}
        
        for csv_path in csv_paths:
            model_name = Path(csv_path).stem
            print(f"\n{'='*60}")
            print(f"Analyzing: {model_name}")
            print(f"{'='*60}")
            results = self.analyze_csv(csv_path, output_dir / model_name)
            all_results[model_name] = results
        
        # Generate comparison report
        print(f"\n{'='*80}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*80}")
        print(f"{'Model':<50} {'PER':>10} {'Total Errors':>15}")
        print("-" * 80)
        
        comparison_data = []
        for model_name, results in all_results.items():
            print(f"{model_name:<50} {results['per']:>9.2%} {results['total_errors']:>15}")
            comparison_data.append({
                'model': model_name,
                'per': results['per'],
                'total_errors': results['total_errors'],
                'total_phonemes': results['total_phonemes'],
                'substitutions': sum(results['substitutions'].values()),
                'deletions': sum(results['deletions'].values()),
                'insertions': sum(results['insertions'].values()),
            })
        
        # Save comparison
        comparison_df = pd.DataFrame(comparison_data)
        comparison_file = output_dir / 'model_comparison.csv'
        comparison_df.to_csv(comparison_file, index=False)
        print(f"\nComparison saved to: {comparison_file}")
        
        return all_results


def main():
    parser = argparse.ArgumentParser(description='Phoneme-level ASR Error Analysis')
    parser.add_argument('csv_files', nargs='+', help='CSV file(s) containing ASR results')
    parser.add_argument('--output-dir', '-o', help='Output directory for results')
    parser.add_argument('--compare', action='store_true', 
                        help='Compare multiple models (if multiple CSV files provided)')
    
    args = parser.parse_args()
    
    analyzer = PhonemeAnalyzer()
    
    if args.compare and len(args.csv_files) > 1:
        analyzer.compare_models(args.csv_files, args.output_dir)
    else:
        for csv_file in args.csv_files:
            analyzer.analyze_csv(csv_file, args.output_dir)


if __name__ == '__main__':
    main()

