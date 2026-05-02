import pandas as pd
import os
from pathlib import Path

# ============ Path Configuration ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

TRAINING_LIST_FILE = os.path.join(SCRIPT_DIR, 'ProAffinity-GNN_training_list.txt')
TEST_CSV_FILE = os.path.join(SCRIPT_DIR, 'test2_original.csv')
OUTPUT_FILE = os.path.join(PROJECT_ROOT, 'preprocessing', 'test2.csv')
# ==================================


def load_training_pdb_ids(training_list_file):
    training_ids = set()
    
    if not os.path.exists(training_list_file):
        print(f" Training list file not found: {training_list_file}")
        return training_ids
    
    try:
        with open(training_list_file, 'r', encoding='utf-8') as f:
            for line in f:
                pdb_id = line.strip()
                if pdb_id:
                    training_ids.add(pdb_id)
        
        print(f" Loaded {len(training_ids)} training PDB IDs")
        return training_ids
    
    except Exception as e:
        print(f" Error reading training list file: {e}")
        return set()


def remove_training_data_from_test(test_csv_file, training_ids, output_file):
    if not os.path.exists(test_csv_file):
        print(f" Test results file not found: {test_csv_file}")
        return None
    
    try:
        print(f" Loading test results from: {test_csv_file}")
        df = pd.read_csv(test_csv_file)
        
        print(f" Original test data: {len(df)} entries")
        
        pdb_col = None
        for col in df.columns:
            if 'pdb' in col.lower():
                pdb_col = col
                break
        
        if pdb_col is None:
            print(" Could not find PDB ID column in the CSV file")
            print(f"Available columns: {list(df.columns)}")
            return None
        
        print(f" Using column '{pdb_col}' as PDB ID column")
        
        original_count = len(df)
        overlapping_entries = df[df[pdb_col].isin(training_ids)]
        overlap_count = len(overlapping_entries)
        
        if overlap_count > 0:
            print(f"  Found {overlap_count} overlapping entries with training data:")
            for _, row in overlapping_entries.iterrows():
                print(f"   - {row[pdb_col]}")
        else:
            print(" No overlapping entries found with training data")
        
        cleaned_df = df[~df[pdb_col].isin(training_ids)]
        cleaned_count = len(cleaned_df)
        
        print(f" Cleaned test data: {cleaned_count} entries")
        print(f"  Removed: {original_count - cleaned_count} entries")
        
        # Ensure the output directory exists
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        cleaned_df.to_csv(output_file, index=False)
        print(f" Saved cleaned data to: {output_file}")
        
        print("\n" + "="*50)
        print(" SUMMARY")
        print("="*50)
        print(f"Original entries: {original_count}")
        print(f"Training set size: {len(training_ids)}")
        print(f"Overlapping entries: {overlap_count}")
        print(f"Final cleaned entries: {cleaned_count}")
        print(f"Data retention rate: {cleaned_count/original_count*100:.1f}%")
        
        return cleaned_df
        
    except Exception as e:
        print(f" Error processing test results: {e}")
        return None


def main():
    print(" ProAffinity-GNN Data Cleaning Tool")
    print("="*50)
    print(f"Training list: {TRAINING_LIST_FILE}")
    print(f"Test results: {TEST_CSV_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print()
    
    training_ids = load_training_pdb_ids(TRAINING_LIST_FILE)
    if not training_ids:
        print(" Failed to load training PDB IDs. Exiting.")
        return
    
    cleaned_df = remove_training_data_from_test(TEST_CSV_FILE, training_ids, OUTPUT_FILE)
    
    if cleaned_df is not None:
        print(" Data cleaning completed successfully!")
    else:
        print(" Data cleaning failed!")


if __name__ == "__main__":
    main()
