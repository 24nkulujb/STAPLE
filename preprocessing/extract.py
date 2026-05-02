import pandas as pd
import os
import numpy as np
from Bio.PDB import PDBParser, PPBuilder
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ============ Path Configuration ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_FILE = os.path.join(SCRIPT_DIR, 'benchmark.csv')
OUTPUT_FILE = os.path.join(SCRIPT_DIR, 'unique_pdb_native.csv')
TEST_FILE = os.path.join(PROJECT_ROOT, 'preprocessing', 'test1.csv')
PDB_BASE_PATH = PROJECT_ROOT
# ==================================


class Extractor:
    def __init__(self, pdb_base_path=PDB_BASE_PATH):
        self.pdb_base_path = pdb_base_path
        self.parser = PDBParser(QUIET=True)
        self.ppb = PPBuilder()
    
    def _parse_chain_ids(self, chain_string):
        if pd.isna(chain_string) or chain_string == "":
            return []
        
        chain_str = str(chain_string).strip()
        
        if ',' in chain_str:
            return [chain.strip() for chain in chain_str.split(',') if chain.strip()]
        elif '_' in chain_str:
            return [chain.strip() for chain in chain_str.split('_') if chain.strip()]
        else:
            return [chain_str]
    
    def _resolve_pdb_path(self, original_path):
        if pd.isna(original_path):
            return None
            
        if os.path.isabs(original_path) and os.path.exists(original_path):
            return original_path
        
        if original_path.startswith('../'):
            potential_path = os.path.join(self.pdb_base_path, original_path[3:])
            if os.path.exists(potential_path):
                return potential_path
            
            if os.path.exists(original_path):
                return original_path
        
        if os.path.exists(original_path):
            return original_path
            
        return None
    
    def _get_available_chains(self, pdb_path):
        try:
            resolved_path = self._resolve_pdb_path(pdb_path)
            if not resolved_path:
                return None, "file_not_found"
                
            structure = self.parser.get_structure('protein', resolved_path)
            chains = set()
            
            for model in structure:
                for chain in model:
                    chains.add(chain.id)
            
            return chains, "success"
            
        except Exception:
            return None, "parse_error"
    
    def _can_extract_sequence(self, pdb_path, chain_id):
        try:
            resolved_path = self._resolve_pdb_path(pdb_path)
            if not resolved_path:
                return False, "file_not_found"
                
            structure = self.parser.get_structure('protein', resolved_path)
            
            for model in structure:
                for chain in model:
                    if chain.id == chain_id:
                        polypeptides = self.ppb.build_peptides(chain)
                        if polypeptides:
                            longest_peptide = max(polypeptides, key=len)
                            sequence = str(longest_peptide.get_sequence())
                            if len(sequence) > 0:
                                return True, "valid_sequence"
                        return False, "no_extractable_sequence"
            
            return False, "chain_not_found"
            
        except Exception:
            return False, "parse_error"
    
    def _validate_entry_chains(self, row):
        ligand_chains = self._parse_chain_ids(row['ligand'])
        receptor_chains = self._parse_chain_ids(row['receptor'])
        all_required_chains = set(ligand_chains + receptor_chains)
        
        available_chains, status = self._get_available_chains(row['pdb_path'])
        if status != "success" or available_chains is None:
            return False
        
        missing_chains = all_required_chains - available_chains
        if missing_chains:
            return False
        
        for chain_id in all_required_chains:
            can_extract, reason = self._can_extract_sequence(row['pdb_path'], chain_id)
            if not can_extract:
                return False
        
        return True
    
    def _create_normalized_combination_key(self, pdb, ligand, receptor):
        ligand_chains = self._parse_chain_ids(ligand)
        receptor_chains = self._parse_chain_ids(receptor)
        
        ligand_sorted = sorted([chain.strip() for chain in ligand_chains if chain.strip()])
        receptor_sorted = sorted([chain.strip() for chain in receptor_chains if chain.strip()])
        
        ligand_normalized = ','.join(ligand_sorted) if ligand_sorted else ''
        receptor_normalized = ','.join(receptor_sorted) if receptor_sorted else ''
        
        roles = sorted([ligand_normalized, receptor_normalized])
        
        normalized_key = str(pdb) + '_' + roles[0] + '_' + roles[1]
        return normalized_key
    
    def _load_test_combinations(self, test_file_path):
        if not os.path.exists(test_file_path):
            return set()
        
        try:
            test_df = pd.read_csv(test_file_path)
            
            test_combinations = set()
            for _, row in test_df.iterrows():
                normalized_key = self._create_normalized_combination_key(
                    row['pdb'], row['ligand'], row['receptor']
                )
                test_combinations.add(normalized_key)
            
            return test_combinations
            
        except Exception:
            return set()
    
    def _exclude_test_entries(self, df, test_combinations):
        if not test_combinations:
            return df
        
        df = df.copy()
        df['normalized_combination_key'] = df.apply(
            lambda row: self._create_normalized_combination_key(
                row['pdb'], row['ligand'], row['receptor']
            ), axis=1
        )
        
        overlapping_count = len(df[df['normalized_combination_key'].isin(test_combinations)])
        
        filtered_df = df[~df['normalized_combination_key'].isin(test_combinations)].copy()
        filtered_df = filtered_df.drop('normalized_combination_key', axis=1)
        
        return filtered_df
    
    def _remove_duplicate_pdb_dg_entries(self, df):
        original_count = len(df)
        
        df_deduplicated = df.drop_duplicates(subset=['pdb', 'dG'], keep='first').copy()
        df_deduplicated = df_deduplicated.reset_index(drop=True)
        
        return df_deduplicated
    
    def extract_unique_pdbs_with_validation(self, input_file, output_file, test_file_path=None):
        print(" Processing PDB data...")
        
        # 1. Load raw data
        df = pd.read_csv(input_file)
        original_count = len(df)
        
        # 2. Retain only native (wild-type) entries by keeping rows without annotated mutations
        null_mutstr_df = df[df['mutstr'].isna() | (df['mutstr'] == '')]
        wildtype_count = len(null_mutstr_df)
        
        if len(null_mutstr_df) == 0:
            print(" No wildtype entries found!")
            empty_df = pd.DataFrame(columns=df.columns)
            empty_df.to_csv(output_file, index=False)
            return empty_df
        
        # 3. Deduplicate using a normalized combination key defined by PDB identifier
        #    and ligand/receptor chain sets, accounting for swapped roles across sources
        null_mutstr_df = null_mutstr_df.copy()
        null_mutstr_df['normalized_combination_key'] = null_mutstr_df.apply(
            lambda row: self._create_normalized_combination_key(
                row['pdb'], row['ligand'], row['receptor']
            ), axis=1
        )
        
        null_mutstr_df['abs_dG'] = np.abs(null_mutstr_df['dG'])
        idx_to_keep = null_mutstr_df.groupby('normalized_combination_key')['abs_dG'].idxmax()
        unique_df = null_mutstr_df.loc[idx_to_keep].copy()
        
        unique_df = unique_df.drop(['normalized_combination_key', 'abs_dG'], axis=1)
        unique_df = unique_df.sort_values('pdb').reset_index(drop=True)
        
        dedup_count = len(unique_df)
        
        # 4. Remove entries overlapping with Test set 1 based on the same normalized key
        if test_file_path:
            test_combinations = self._load_test_combinations(test_file_path)
            unique_df = self._exclude_test_entries(unique_df, test_combinations)
        
        test_excluded_count = len(unique_df)
        
        # 5. Validate annotated chains against PDB files to confirm presence and sequence consistency
        print(" Validating chains...")
        valid_indices = []
        
        for index, row in tqdm(unique_df.iterrows(), total=len(unique_df), desc="Validating", ncols=80):
            if self._validate_entry_chains(row):
                valid_indices.append(index)
        
        # 6. Retain only validated entries
        validated_df = unique_df.loc[valid_indices].copy()
        validated_count = len(validated_df)
        
        # 7. Discard exact duplicates sharing both PDB identifier and dG value
        final_df = self._remove_duplicate_pdb_dg_entries(validated_df)
        
        # 8. Re-index entries
        if 'Unnamed: 0' in final_df.columns:
            final_df = final_df.drop('Unnamed: 0', axis=1)
        final_df.insert(0, 'Unnamed: 0', range(len(final_df)))
        
        final_count = len(final_df)
        
        # 9. Save the curated dataset
        final_df.to_csv(output_file, index=False)
        
        # 10. Print summary statistics
        print(f"\n Processing completed:")
        print(f"   {original_count} -> {wildtype_count} (wildtype) -> {dedup_count} (deduplicated)")
        if test_file_path:
            print(f"   -> {test_excluded_count} (test excluded) -> {validated_count} (validated)")
        else:
            print(f"   -> {validated_count} (validated)")
        print(f"   -> {final_count} (final)")
        
        validation_rate = len(valid_indices)/len(unique_df)*100 if len(unique_df) > 0 else 0
        overall_reduction = (original_count - final_count)/original_count*100 if original_count > 0 else 0
        
        print(f"   Validation rate: {validation_rate:.1f}%, Overall reduction: {overall_reduction:.1f}%")
        print(f"   Output: {output_file}")
        
        return final_df


def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Input file '{INPUT_FILE}' not found.")
        return 1
    
    extractor = Extractor(pdb_base_path=PDB_BASE_PATH)
    
    try:
        result_df = extractor.extract_unique_pdbs_with_validation(
            INPUT_FILE, 
            OUTPUT_FILE, 
            test_file_path=TEST_FILE
        )
        print("Extraction completed successfully!")
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
