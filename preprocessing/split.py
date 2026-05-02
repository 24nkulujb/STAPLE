import pandas as pd
import numpy as np
import os
import traceback
import pickle
import argparse

from sklearn.model_selection import train_test_split
from collections import Counter

# ============ Path Configuration ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_FILE = os.path.join(PROJECT_ROOT, 'benchmark_final.csv')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'preprocessing')
TEST2_ORIGINAL_FILE = os.path.join(SCRIPT_DIR, 'test2_original.csv')
# ==================================


def load_dataset(file_path):
    print(f"Loading dataset from {file_path}")
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} entries")
    return df


def parse_chains(chain_str):
    if pd.isna(chain_str) or chain_str == '':
        return []
    
    chains = []
    for group in chain_str.split('_'):
        chains.extend([c.strip() for c in group.split(',') if c.strip()])
    return chains


def add_chain_features(df):
    print("Adding chain features...")
    df['ligand_chain_count'] = df['ligand'].apply(lambda x: len(parse_chains(x)) if pd.notna(x) else 0)
    df['receptor_chain_count'] = df['receptor'].apply(lambda x: len(parse_chains(x)) if pd.notna(x) else 0)
    df['total_chain_count'] = df['ligand_chain_count'] + df['receptor_chain_count']
    
    print(f"Chain count distribution:")
    print(f"  Ligand chains: min={df['ligand_chain_count'].min()}, max={df['ligand_chain_count'].max()}, mean={df['ligand_chain_count'].mean():.2f}")
    print(f"  Receptor chains: min={df['receptor_chain_count'].min()}, max={df['receptor_chain_count'].max()}, mean={df['receptor_chain_count'].mean():.2f}")
    print(f"  Total chains: min={df['total_chain_count'].min()}, max={df['total_chain_count'].max()}, mean={df['total_chain_count'].mean():.2f}")
    
    return df


def create_dG_bins(df, num_bins=5):
    print(f"Creating {num_bins} dG bins...")
    df['dG_bin'] = pd.qcut(df['dG'], q=num_bins, labels=False, duplicates='drop')
    
    print("dG bin distribution:")
    for bin_idx in sorted(df['dG_bin'].unique()):
        bin_data = df[df['dG_bin'] == bin_idx]
        dG_range = f"[{bin_data['dG'].min():.2f}, {bin_data['dG'].max():.2f}]"
        print(f"  Bin {bin_idx}: {len(bin_data)} samples, dG range: {dG_range}")
    
    return df


def create_chain_bins(df, num_bins=3):
    print(f"Creating {num_bins} chain count bins...")
    df['chain_bin'] = pd.qcut(df['total_chain_count'], q=num_bins, labels=False, duplicates='drop')
    
    print("Chain count bin distribution:")
    for bin_idx in sorted(df['chain_bin'].unique()):
        bin_data = df[df['chain_bin'] == bin_idx]
        chain_range = f"[{bin_data['total_chain_count'].min()}, {bin_data['total_chain_count'].max()}]"
        print(f"  Bin {bin_idx}: {len(bin_data)} samples, chain count range: {chain_range}")
    
    return df


def stratified_train_val_test_split(df, train_size=0.8, val_size=0.1, test_size=0.1, random_state=42):
    print(f"\nPerforming stratified train({train_size})/val({val_size})/test({test_size}) split...")
    
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Split ratios must sum to 1.0"
    
    strat_columns = [
        df['dG_bin'].astype(str), 
        df['Subgroup'].fillna('Unknown').astype(str),
        df['chain_bin'].astype(str)
    ]
    
    df['strat_column'] = (strat_columns[0] + "_" + 
                         strat_columns[1] + "_" + 
                         strat_columns[2])
    
    strat_counts = df['strat_column'].value_counts()
    print(f"\nStratum sizes (before merging small strata):")
    for stratum, count in strat_counts.head(10).items():
        print(f"  {stratum}: {count} samples")
    
    temp_size = val_size + test_size
    min_samples_per_stratum = max(6, int(2 / temp_size) + 1)
    
    small_strata = strat_counts[strat_counts < min_samples_per_stratum].index
    if len(small_strata) > 0:
        print(f"\nMerging {len(small_strata)} small strata (< {min_samples_per_stratum} samples) into a special group")
        df.loc[df['strat_column'].isin(small_strata), 'strat_column'] = 'small_stratum_combined'
        
        strat_counts = df['strat_column'].value_counts()
        print(f"Final stratum sizes:")
        for stratum, count in strat_counts.items():
            print(f"  {stratum}: {count} samples")
    
    train_df, temp_df = train_test_split(
        df, 
        test_size=temp_size,
        stratify=df['strat_column'],
        random_state=random_state
    )
    
    print(f"\nAfter first split:")
    print(f"  Training set: {len(train_df)} samples")
    print(f"  Temporary set (val+test): {len(temp_df)} samples")
    
    temp_strat_counts = temp_df['strat_column'].value_counts()
    small_temp_strata = temp_strat_counts[temp_strat_counts < 2]
    
    if len(small_temp_strata) > 0:
        print(f"\nWarning: {len(small_temp_strata)} strata in temp set have < 2 samples:")
        for stratum, count in small_temp_strata.items():
            print(f"  {stratum}: {count} samples")
        
        print("\nUsing hybrid splitting strategy for val/test split...")
        
        sufficient_strata_mask = temp_df['strat_column'].isin(temp_strat_counts[temp_strat_counts >= 2].index)
        sufficient_temp_df = temp_df[sufficient_strata_mask]
        insufficient_temp_df = temp_df[~sufficient_strata_mask]
        
        if len(sufficient_temp_df) > 0:
            val_ratio_in_temp = val_size / temp_size
            val_sufficient, test_sufficient = train_test_split(
                sufficient_temp_df,
                test_size=(1 - val_ratio_in_temp),
                stratify=sufficient_temp_df['strat_column'],
                random_state=random_state
            )
        else:
            val_sufficient = pd.DataFrame()
            test_sufficient = pd.DataFrame()
        
        if len(insufficient_temp_df) > 0:
            val_ratio_in_temp = val_size / temp_size
            val_insufficient, test_insufficient = train_test_split(
                insufficient_temp_df,
                test_size=(1 - val_ratio_in_temp),
                random_state=random_state
            )
        else:
            val_insufficient = pd.DataFrame()
            test_insufficient = pd.DataFrame()
        
        val_df = pd.concat([val_sufficient, val_insufficient], ignore_index=True)
        test_df = pd.concat([test_sufficient, test_insufficient], ignore_index=True)
        
        print(f"  Stratified split: {len(sufficient_temp_df)} samples")
        print(f"  Random split: {len(insufficient_temp_df)} samples")
        
    else:
        print("\nAll strata have sufficient samples, using full stratified split...")
        val_ratio_in_temp = val_size / temp_size
        
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_ratio_in_temp),
            stratify=temp_df['strat_column'],
            random_state=random_state
        )
    
    features_to_remove = ['dG_bin', 'chain_bin', 'strat_column', 'ligand_chain_count', 
                         'receptor_chain_count', 'total_chain_count']
    
    train_df = train_df.drop(columns=features_to_remove, errors='ignore').reset_index(drop=True)
    val_df = val_df.drop(columns=features_to_remove, errors='ignore').reset_index(drop=True)
    test_df = test_df.drop(columns=features_to_remove, errors='ignore').reset_index(drop=True)
    
    print(f"\nFinal split results:")
    print(f"  Training set: {len(train_df)} samples ({len(train_df)/len(df):.1%})")
    print(f"  Validation set: {len(val_df)} samples ({len(val_df)/len(df):.1%})")
    print(f"  Test set: {len(test_df)} samples ({len(test_df)/len(df):.1%})")
    
    return train_df, val_df, test_df


def analyze_split_distributions(train_df, val_df, test_df, original_df):
    print("\n" + "="*60)
    print("DATASET DISTRIBUTION ANALYSIS")
    print("="*60)
    
    datasets = {
        'Training': train_df,
        'Validation': val_df,
        'Test': test_df
    }
    
    for dataset_name, df in datasets.items():
        print(f"\n{dataset_name} Set Distribution Analysis:")
        
        print(f"  dG Distribution:")
        print(f"    Mean: {df['dG'].mean():.3f}, Std: {df['dG'].std():.3f}, "
              f"Range: [{df['dG'].min():.2f}, {df['dG'].max():.2f}]")
        
        print(f"  Subgroup Distribution (top 5):")
        subgroups = df['Subgroup'].fillna('Unknown').value_counts()
        
        for subgroup in list(subgroups.index)[:5]:
            count = subgroups[subgroup]
            percentage = count / len(df) * 100
            print(f"    {subgroup}: {count} ({percentage:.1f}%)")
        
        ligand_chains = df['ligand'].apply(lambda x: len(parse_chains(x)))
        receptor_chains = df['receptor'].apply(lambda x: len(parse_chains(x)))
        total_chains = ligand_chains + receptor_chains
        
        print(f"  Chain Count Distribution:")
        print(f"    Mean: {total_chains.mean():.2f}, Range: [{total_chains.min()}, {total_chains.max()}]")
    
    print(f"\n" + "="*60)
    print("DISTRIBUTION CONSISTENCY CHECK")
    print("="*60)
    
    from scipy import stats
    
    print(f"dG Distribution Consistency (KS test p-values):")
    ks_train_val = stats.ks_2samp(train_df['dG'], val_df['dG']).pvalue
    ks_train_test = stats.ks_2samp(train_df['dG'], test_df['dG']).pvalue
    ks_val_test = stats.ks_2samp(val_df['dG'], test_df['dG']).pvalue
    
    print(f"  Train vs Validation: p = {ks_train_val:.4f} {'' if ks_train_val > 0.05 else ''}")
    print(f"  Train vs Test: p = {ks_train_test:.4f} {'' if ks_train_test > 0.05 else ''}")
    print(f"  Validation vs Test: p = {ks_val_test:.4f} {'' if ks_val_test > 0.05 else ''}")
    
    if all(p > 0.05 for p in [ks_train_val, ks_train_test, ks_val_test]):
        print("   All distributions are statistically similar (good stratification!)")
    else:
        print("   Some distributions differ significantly")


def save_splits(train_df, val_df, test_df, output_dir, test2_original_file):
    print(f"\nSaving splits to {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    train_file = os.path.join(output_dir, 'train.csv')
    val_file = os.path.join(output_dir, 'val.csv')
    
    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    test_df.to_csv(test2_original_file, index=False)
    
    print(f"  Training set: {train_file} ({len(train_df)} samples)")
    print(f"  Validation set: {val_file} ({len(val_df)} samples)")
    print(f"  Test set (original): {test2_original_file} ({len(test_df)} samples)")
    
    split_info = {
        'total_samples': len(train_df) + len(val_df) + len(test_df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'train_ratio': len(train_df) / (len(train_df) + len(val_df) + len(test_df)),
        'val_ratio': len(val_df) / (len(train_df) + len(val_df) + len(test_df)),
        'test_ratio': len(test_df) / (len(train_df) + len(val_df) + len(test_df)),
        'split_strategy': 'stratified_3d',
        'stratification_features': ['dG_bins', 'subgroup', 'chain_count_bins']
    }
    
    split_info_file = os.path.join(output_dir, 'split_info.json')
    import json
    with open(split_info_file, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    splits_dict = {
        'train': train_df,
        'val': val_df,
        'test': test_df,
        'info': split_info
    }
    
    splits_file = os.path.join(output_dir, 'splits.pkl')
    with open(splits_file, 'wb') as f:
        pickle.dump(splits_dict, f)
    
    print(f"  Split info saved to: {split_info_file}")
    print(f"  Split objects saved to: {splits_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Stratified Train/Validation/Test Split for Protein Binding Affinity',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python split.py
  python split.py --input_file ../benchmark_final.csv --output_dir ../data_splits
  python split.py --train_size 0.8 --val_size 0.1 --test_size 0.1
        """
    )
    
    parser.add_argument('--input_file', 
                        default=INPUT_FILE,
                        help='Input CSV file path')
    parser.add_argument('--output_dir', 
                        default=OUTPUT_DIR,
                        help='Output directory for train.csv and val.csv')
    parser.add_argument('--test2_original_file',
                        default=TEST2_ORIGINAL_FILE,
                        help='Output path for test2_original.csv')
    parser.add_argument('--train_size', type=float, default=0.8,
                        help='Training set ratio (default: 0.8)')
    parser.add_argument('--val_size', type=float, default=0.1,
                        help='Validation set ratio (default: 0.1)')
    parser.add_argument('--test_size', type=float, default=0.1,
                        help='Test set ratio (default: 0.1)')
    parser.add_argument('--random_state', type=int, default=42,
                        help='Random state for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    if abs(args.train_size + args.val_size + args.test_size - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {args.train_size + args.val_size + args.test_size}")
    
    print("="*70)
    print("PROTEIN BINDING AFFINITY STRATIFIED DATA SPLIT")
    print("="*70)
    print(" Data Quality: Pre-validated and deduplicated")
    print(" Stratification: 3D (dG + Subgroup + Chain complexity)")  
    print(f" Split Ratios: Train({args.train_size:.1%}) / Val({args.val_size:.1%}) / Test({args.test_size:.1%})")
    print("="*70)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        df = load_dataset(args.input_file)
        
        required_columns = ['dG', 'ligand', 'receptor']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        df = add_chain_features(df)
        
        df = create_dG_bins(df, num_bins=5)
        df = create_chain_bins(df, num_bins=3)
        
        train_df, val_df, test_df = stratified_train_val_test_split(
            df, 
            train_size=args.train_size,
            val_size=args.val_size, 
            test_size=args.test_size,
            random_state=args.random_state
        )
        
        analyze_split_distributions(train_df, val_df, test_df, df)
        
        save_splits(train_df, val_df, test_df, args.output_dir, args.test2_original_file)
        
        print(f"\n{'='*70}")
        print("STRATIFIED DATA SPLIT COMPLETED SUCCESSFULLY!")
        print(f"{'='*70}")
        print(f" Output directory: {args.output_dir}")
        print(f" Total samples: {len(df)}")
        print(f" Training set: {len(train_df)} samples ({len(train_df)/len(df):.1%})")
        print(f" Validation set: {len(val_df)} samples ({len(val_df)/len(df):.1%})")
        print(f" Test set: {len(test_df)} samples ({len(test_df)/len(df):.1%})")
        print(f" Stratification: dG (5 bins) + Subgroup + Chain count (3 bins)")
        
        print(f"\n Generated files:")
        print(f"   {os.path.join(args.output_dir, 'train.csv')} ({len(train_df)} samples)")
        print(f"   {os.path.join(args.output_dir, 'val.csv')} ({len(val_df)} samples)")
        print(f"   {args.test2_original_file} ({len(test_df)} samples)")
        print(f"   {os.path.join(args.output_dir, 'split_info.json')}")
        print(f"   {os.path.join(args.output_dir, 'splits.pkl')}")
        
    except Exception as e:
        print(f"\n Error during split: {str(e)}")
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())