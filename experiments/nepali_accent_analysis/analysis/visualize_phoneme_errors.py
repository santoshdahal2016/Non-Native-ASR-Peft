#!/usr/bin/env python3
"""
Visualize phoneme error patterns
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10


def load_error_data(base_dir='phoneme_analysis'):
    """Load all phoneme error data"""
    base_path = Path(base_dir)
    
    # Load comparison data
    comparison_df = pd.read_csv(base_path / 'model_comparison.csv')
    
    # Extract model names
    models = {}
    for model_name in comparison_df['model']:
        model_path = base_path / model_name
        models[model_name] = {
            'substitutions': pd.read_csv(
                model_path / f'{model_name}_substitutions.txt',
                sep='\t'
            ),
            'deletions': pd.read_csv(
                model_path / f'{model_name}_deletions.txt',
                sep='\t'
            ),
            'insertions': pd.read_csv(
                model_path / f'{model_name}_insertions.txt',
                sep='\t'
            ),
            'results': pd.read_csv(
                model_path / f'{model_name}_phoneme_results.csv'
            )
        }
    
    return comparison_df, models


def plot_model_comparison(comparison_df, output_dir='phoneme_analysis/visualizations'):
    """Plot overall model comparison"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # Prepare data
    models = comparison_df['model'].apply(lambda x: 'Whisper' if 'openai' in x else 'NeMo').values
    
    # Figure 1: Overall PER comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # PER comparison
    ax = axes[0, 0]
    bars = ax.bar(models, comparison_df['per'] * 100, color=['#3498db', '#e74c3c'])
    ax.set_ylabel('Phoneme Error Rate (%)')
    ax.set_title('Overall Phoneme Error Rate Comparison', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # Total errors
    ax = axes[0, 1]
    bars = ax.bar(models, comparison_df['total_errors'], color=['#3498db', '#e74c3c'])
    ax.set_ylabel('Total Errors')
    ax.set_title('Total Phoneme Errors', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    # Error distribution (stacked bar)
    ax = axes[1, 0]
    error_types = ['substitutions', 'deletions', 'insertions']
    colors = ['#e74c3c', '#f39c12', '#3498db']
    
    bottom = np.zeros(len(models))
    for i, error_type in enumerate(error_types):
        values = comparison_df[error_type].values
        bars = ax.bar(models, values, bottom=bottom, label=error_type.capitalize(),
                     color=colors[i], alpha=0.8)
        
        # Add labels
        for j, bar in enumerate(bars):
            height = bar.get_height()
            if height > 100:  # Only show if significant
                ax.text(bar.get_x() + bar.get_width()/2., bottom[j] + height/2,
                       f'{int(height)}', ha='center', va='center', fontweight='bold')
        
        bottom += values
    
    ax.set_ylabel('Number of Errors')
    ax.set_title('Error Type Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Error percentages
    ax = axes[1, 1]
    total_errors = comparison_df['total_errors'].values
    percentages = []
    for error_type in error_types:
        pct = comparison_df[error_type].values / total_errors * 100
        percentages.append(pct)
    
    x = np.arange(len(models))
    width = 0.25
    for i, (error_type, pct) in enumerate(zip(error_types, percentages)):
        ax.bar(x + i*width, pct, width, label=error_type.capitalize(),
               color=colors[i], alpha=0.8)
    
    ax.set_ylabel('Percentage of Total Errors (%)')
    ax.set_title('Error Type Percentage Distribution', fontsize=12, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'model_comparison.png'}")
    plt.close()


def plot_top_errors(models_data, output_dir='phoneme_analysis/visualizations', top_n=15):
    """Plot top errors for each model"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    for model_name, data in models_data.items():
        short_name = 'Whisper' if 'openai' in model_name else 'NeMo'
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Top substitutions
        ax = axes[0]
        subs = data['substitutions'].head(top_n).copy()
        subs['label'] = subs['Reference'] + ' → ' + subs['Hypothesis']
        y_pos = np.arange(len(subs))
        ax.barh(y_pos, subs['Count'], color='#e74c3c', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(subs['label'], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Count')
        ax.set_title(f'Top {top_n} Substitution Errors', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Top deletions
        ax = axes[1]
        dels = data['deletions'].head(top_n)
        y_pos = np.arange(len(dels))
        ax.barh(y_pos, dels['Count'], color='#f39c12', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(dels['Phoneme'], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Count')
        ax.set_title(f'Top {top_n} Deletion Errors', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Top insertions
        ax = axes[2]
        ins = data['insertions'].head(top_n)
        y_pos = np.arange(len(ins))
        ax.barh(y_pos, ins['Count'], color='#3498db', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ins['Phoneme'], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Count')
        ax.set_title(f'Top {top_n} Insertion Errors', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        plt.suptitle(f'{short_name} - Phoneme Error Patterns', 
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filename = f'{model_name}_error_patterns.png'
        plt.savefig(output_path / filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path / filename}")
        plt.close()


def plot_per_distribution(models_data, output_dir='phoneme_analysis/visualizations'):
    """Plot PER distribution across samples"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for i, (model_name, data) in enumerate(models_data.items()):
        short_name = 'Whisper' if 'openai' in model_name else 'NeMo'
        per_data = data['results']['per'] * 100
        
        # Histogram
        ax = axes[i]
        ax.hist(per_data, bins=50, color=['#3498db', '#e74c3c'][i], 
                alpha=0.7, edgecolor='black')
        ax.axvline(per_data.mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {per_data.mean():.2f}%')
        ax.axvline(per_data.median(), color='green', linestyle='--', 
                   linewidth=2, label=f'Median: {per_data.median():.2f}%')
        ax.set_xlabel('Phoneme Error Rate (%)')
        ax.set_ylabel('Number of Samples')
        ax.set_title(f'{short_name} - PER Distribution', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'per_distribution.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'per_distribution.png'}")
    plt.close()


def plot_error_comparison_heatmap(models_data, output_dir='phoneme_analysis/visualizations'):
    """Create heatmap comparing common errors between models"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    model_names = list(models_data.keys())
    short_names = ['Whisper' if 'openai' in m else 'NeMo' for m in model_names]
    
    # Get top substitution errors for each model
    all_subs = {}
    for model_name, data in models_data.items():
        subs = data['substitutions'].head(20)
        for _, row in subs.iterrows():
            key = f"{row['Reference']} → {row['Hypothesis']}"
            if key not in all_subs:
                all_subs[key] = {}
            all_subs[key][model_name] = row['Count']
    
    # Create comparison matrix
    common_errors = sorted(all_subs.keys(), 
                          key=lambda x: sum(all_subs[x].values()), 
                          reverse=True)[:20]
    
    matrix = []
    for error in common_errors:
        row = [all_subs[error].get(m, 0) for m in model_names]
        matrix.append(row)
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(10, 12))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    
    # Set ticks
    ax.set_xticks(np.arange(len(short_names)))
    ax.set_yticks(np.arange(len(common_errors)))
    ax.set_xticklabels(short_names)
    ax.set_yticklabels(common_errors, fontsize=9)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Error Count', rotation=270, labelpad=20)
    
    # Add text annotations
    for i in range(len(common_errors)):
        for j in range(len(short_names)):
            text = ax.text(j, i, int(matrix[i][j]),
                          ha="center", va="center", color="black", fontweight='bold')
    
    ax.set_title('Top Substitution Errors - Model Comparison', 
                 fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_path / 'error_comparison_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'error_comparison_heatmap.png'}")
    plt.close()


def main():
    print("Loading phoneme error data...")
    comparison_df, models_data = load_error_data()
    
    print("\nGenerating visualizations...")
    print("-" * 60)
    
    # Overall comparison
    print("\n1. Model comparison charts...")
    plot_model_comparison(comparison_df)
    
    # Top errors for each model
    print("\n2. Error pattern charts...")
    plot_top_errors(models_data)
    
    # PER distribution
    print("\n3. PER distribution charts...")
    plot_per_distribution(models_data)
    
    # Error comparison heatmap
    print("\n4. Error comparison heatmap...")
    plot_error_comparison_heatmap(models_data)
    
    print("\n" + "="*60)
    print("Visualization complete!")
    print("="*60)
    print("\nAll charts saved in: phoneme_analysis/visualizations/")
    print("\nGenerated files:")
    print("  - model_comparison.png")
    print("  - *_error_patterns.png (per model)")
    print("  - per_distribution.png")
    print("  - error_comparison_heatmap.png")
    print()


if __name__ == '__main__':
    main()

