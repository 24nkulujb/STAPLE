import os
import pandas as pd
import numpy as np
import subprocess
import tempfile
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from Bio.PDB import PDBParser, PPBuilder
import warnings
from tqdm import tqdm
import random

warnings.filterwarnings('ignore')

# ============ Path Configuration ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_FILE = os.path.join(SCRIPT_DIR, 'unique_pdb_native.csv')
OUTPUT_FILE = os.path.join(PROJECT_ROOT, 'benchmark_final.csv')
TEST_FILE = os.path.join(PROJECT_ROOT, 'preprocessing', 'test1.csv')
PDB_BASE_PATH = PROJECT_ROOT
# ==================================


class TrainSetDeduplicator:
    def __init__(self, input_file=INPUT_FILE, 
                 output_file=OUTPUT_FILE,
                 test_file=TEST_FILE,
                 similarity_threshold=0.9,
                 coverage_threshold=0.9,
                 pdb_base_path=PDB_BASE_PATH,
                 random_seed=42):
        
        self.input_file = input_file
        self.output_file = output_file
        self.test_file = test_file
        self.similarity_threshold = similarity_threshold
        self.coverage_threshold = coverage_threshold
        self.pdb_base_path = pdb_base_path
        self.random_seed = random_seed
        
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        self._check_mmseqs2()
        
        self.parser = PDBParser(QUIET=True)
        self.ppb = PPBuilder()
    
    def _check_mmseqs2(self):
        try:
            subprocess.run(['mmseqs', 'version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("MMseqs2 not found. Install with: conda install -c conda-forge mmseqs2")
    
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
    
    def _extract_sequence_from_pdb(self, pdb_path, chain_id):
        try:
            resolved_path = self._resolve_pdb_path(pdb_path)
            if not resolved_path:
                return None
                
            structure = self.parser.get_structure('protein', resolved_path)
            
            for model in structure:
                for chain in model:
                    if chain.id == chain_id:
                        polypeptides = self.ppb.build_peptides(chain)
                        if polypeptides:
                            longest_peptide = max(polypeptides, key=len)
                            sequence = str(longest_peptide.get_sequence())
                            if len(sequence) > 0:
                                return sequence
            return None
            
        except Exception:
            return None
    
    def load_test_sequences_by_subgroup(self):
        print("Loading test set sequences by subgroup...")
        
        if not os.path.exists(self.test_file):
            print(f"   Warning: Test file {self.test_file} not found, skipping test exclusion")
            return {}
        
        test_df = pd.read_csv(self.test_file)

        test_df_temp = test_df.copy()
        test_df_temp['Subgroup'] = test_df_temp['Subgroup'].fillna('Unknown')
        
        test_sequences_by_subgroup = {}
        total_test_sequences = 0
        
        for subgroup in sorted(test_df_temp['Subgroup'].unique()):
            subgroup_test_df = test_df_temp[test_df_temp['Subgroup'] == subgroup]
            test_sequences = {}
            
            sorted_rows = subgroup_test_df.sort_values(['pdb', 'ligand', 'receptor'])
            
            for _, row in sorted_rows.iterrows():
                pdb_code = row['pdb']
                pdb_path = row['pdb_path']
                ligand_chains = sorted(self._parse_chain_ids(row['ligand']))
                receptor_chains = sorted(self._parse_chain_ids(row['receptor']))
                
                for chain in ligand_chains + receptor_chains:
                    chain_key = f"TEST_{pdb_code}_{chain}"
                    sequence = self._extract_sequence_from_pdb(pdb_path, chain)
                    if sequence and len(sequence) > 0:
                        test_sequences[chain_key] = sequence
            
            test_sequences_by_subgroup[subgroup] = test_sequences
            total_test_sequences += len(test_sequences)
        
        print(f"   Loaded {total_test_sequences} test sequences across {len(test_sequences_by_subgroup)} subgroups")
        return test_sequences_by_subgroup
    
    def extract_sequences_by_subgroup(self, df):
        df = df.copy()
        df_temp = df.copy()
        df_temp['Subgroup'] = df_temp['Subgroup'].fillna('Unknown')
        
        subgroup_sequences = {}
        total_successful = 0
        total_chains = 0
        
        sorted_subgroups = sorted(df_temp['Subgroup'].unique())
        
        for subgroup in tqdm(sorted_subgroups, desc="Processing subgroups"):
            subgroup_df = df_temp[df_temp['Subgroup'] == subgroup]
            
            all_chains = set()
            sequences = {}
            
            sorted_rows = subgroup_df.sort_values(['pdb', 'ligand', 'receptor'])
            
            for _, row in sorted_rows.iterrows():
                pdb_code = row['pdb']
                pdb_path = row['pdb_path']
                ligand_chains = sorted(self._parse_chain_ids(row['ligand']))
                receptor_chains = sorted(self._parse_chain_ids(row['receptor']))
                
                for chain in ligand_chains + receptor_chains:
                    chain_key = f"TRAIN_{pdb_code}_{chain}"
                    all_chains.add((chain_key, pdb_path, chain))
            
            all_chains = sorted(list(all_chains))
            total_chains += len(all_chains)
            
            successful_for_subgroup = 0
            for chain_key, pdb_path, chain_id in all_chains:
                sequence = self._extract_sequence_from_pdb(pdb_path, chain_id)
                if sequence and len(sequence) > 0:
                    sequences[chain_key] = sequence
                    successful_for_subgroup += 1
            
            subgroup_sequences[subgroup] = sequences
            total_successful += successful_for_subgroup
        
        print(f"   Extracted {total_successful}/{total_chains} training sequences successfully")
        return subgroup_sequences
    
    def run_clustering_by_subgroup_with_test_exclusion(self, subgroup_sequences, test_sequences_by_subgroup):
        print("Running MMseqs2 clustering with test set exclusion (within subgroups)...")
        
        subgroup_clusters = {}
        excluded_train_chains = set()
        total_clusters = 0
        
        sorted_subgroups = sorted(subgroup_sequences.keys())
        
        for subgroup in tqdm(sorted_subgroups, desc="Clustering subgroups"):
            sequences = subgroup_sequences[subgroup]
            
            if not sequences:
                subgroup_clusters[subgroup] = {}
                continue
            
            test_sequences_for_subgroup = test_sequences_by_subgroup.get(subgroup, {})
            
            with tempfile.TemporaryDirectory() as tmp_dir:

                all_sequences = {**sequences, **test_sequences_for_subgroup}
                
                if len(all_sequences) <= 1:
                    subgroup_clusters[subgroup] = {}
                    continue
                
                fasta_path = os.path.join(tmp_dir, f"sequences_{subgroup}.fasta")
                sorted_items = sorted(all_sequences.items())
                records = [SeqRecord(Seq(seq), id=chain_id, description="") 
                          for chain_id, seq in sorted_items]
                
                with open(fasta_path, 'w') as f:
                    SeqIO.write(records, f, "fasta")

                db_path = os.path.join(tmp_dir, "db")
                cluster_path = os.path.join(tmp_dir, "cluster")
                cluster_tsv = os.path.join(tmp_dir, "cluster.tsv")
                
                try:
                    subprocess.run(['mmseqs', 'createdb', fasta_path, db_path], 
                                  check=True, capture_output=True)
                    
                    subprocess.run(['mmseqs', 'cluster', db_path, cluster_path, tmp_dir,
                                   '--min-seq-id', str(self.similarity_threshold),
                                   '-c', str(self.coverage_threshold)], 
                                  check=True, capture_output=True)
                    
                    subprocess.run(['mmseqs', 'createtsv', db_path, db_path, cluster_path, cluster_tsv], 
                                  check=True, capture_output=True)
                    
                    clusters = {}
                    train_only_clusters = {}
                    
                    with open(cluster_tsv, 'r') as f:
                        lines = f.readlines()
                        for line in sorted(lines):
                            parts = line.strip().split('\t')
                            if len(parts) >= 2:
                                rep, member = parts[0], parts[1]
                                if rep not in clusters:
                                    clusters[rep] = []
                                clusters[rep].append(member)
                    
                    subgroup_excluded_count = 0
                    for rep, members in sorted(clusters.items()):
                        has_test = any(member.startswith('TEST_') for member in members)
                        if has_test:
                            train_members_in_test_cluster = [m for m in members if m.startswith('TRAIN_')]
                            excluded_train_chains.update(train_members_in_test_cluster)
                            subgroup_excluded_count += len(train_members_in_test_cluster)
                        else:
                            train_members = [m for m in members if m.startswith('TRAIN_')]
                            if train_members:
                                train_only_clusters[rep] = train_members
                    
                    subgroup_clusters[subgroup] = train_only_clusters
                    total_clusters += len(train_only_clusters)
                    
                    if subgroup_excluded_count > 0:
                        print(f"   Subgroup {subgroup}: excluded {subgroup_excluded_count} training chains similar to test")
                    
                except subprocess.CalledProcessError:
                    subgroup_clusters[subgroup] = {}
        
        print(f"   Found {total_clusters} training-only clusters")
        print(f"   Excluded {len(excluded_train_chains)} training chains similar to test set (within subgroups)")
        return subgroup_clusters, excluded_train_chains
    
    def select_representative_pdbs_by_subgroup(self, df, subgroup_clusters, excluded_train_chains):
        df = df.copy()
        df_temp = df.copy()
        df_temp['Subgroup'] = df_temp['Subgroup'].fillna('Unknown')
        
        selected_pdbs_by_subgroup = {}
        total_selected = 0
        total_original = 0
        total_excluded_by_test = 0
        
        sorted_subgroups = sorted(df_temp['Subgroup'].unique())
        
        for subgroup in tqdm(sorted_subgroups, desc="Selecting representatives"):
            subgroup_df = df_temp[df_temp['Subgroup'] == subgroup]
            clusters = subgroup_clusters.get(subgroup, {})
            original_pdbs = subgroup_df['pdb'].nunique()
            total_original += original_pdbs
            
            excluded_pdbs_in_subgroup = set()
            for _, row in subgroup_df.iterrows():
                pdb_code = row['pdb']
                ligand_chains = self._parse_chain_ids(row['ligand'])
                receptor_chains = self._parse_chain_ids(row['receptor'])
                
                for chain in ligand_chains + receptor_chains:
                    train_chain_key = f"TRAIN_{pdb_code}_{chain}"
                    if train_chain_key in excluded_train_chains:
                        excluded_pdbs_in_subgroup.add(pdb_code)
                        break
            
            total_excluded_by_test += len(excluded_pdbs_in_subgroup)
            
            if not clusters:
                remaining_pdbs = set(subgroup_df['pdb'].unique()) - excluded_pdbs_in_subgroup
                selected_pdbs_by_subgroup[subgroup] = remaining_pdbs
                total_selected += len(remaining_pdbs)
                continue
            
            chain_representatives = {}
            for rep, members in sorted(clusters.items()):
                best_chain = rep
                max_abs_dg = -1
                best_pdb_id = ""
                
                for member in sorted(members):
                    if member in excluded_train_chains:
                        continue
                        
                    pdb_code = member.replace('TRAIN_', '').split('_')[0]
                    pdb_entries = subgroup_df[subgroup_df['pdb'] == pdb_code]
                    if not pdb_entries.empty:
                        max_dg_for_pdb = pdb_entries['dG'].abs().max()
                        if (max_dg_for_pdb > max_abs_dg or 
                            (max_dg_for_pdb == max_abs_dg and (best_pdb_id == "" or pdb_code < best_pdb_id))):
                            max_abs_dg = max_dg_for_pdb
                            best_chain = member
                            best_pdb_id = pdb_code
                
                chain_representatives[rep] = best_chain
            
            selected_pdbs = set()
            unique_combinations = subgroup_df[['pdb', 'ligand', 'receptor']].drop_duplicates()
            unique_combinations = unique_combinations.sort_values(['pdb', 'ligand', 'receptor'])
            
            for _, row in unique_combinations.iterrows():
                pdb_code = row['pdb']
                
                if pdb_code in excluded_pdbs_in_subgroup:
                    continue
                
                ligand_chains = sorted(self._parse_chain_ids(row['ligand']))
                receptor_chains = sorted(self._parse_chain_ids(row['receptor']))
                all_chains = ligand_chains + receptor_chains
                
                should_keep_pdb = False
                
                for chain in all_chains:
                    train_chain_key = f"TRAIN_{pdb_code}_{chain}"
                    
                    for rep, members in sorted(clusters.items()):
                        if train_chain_key in members:
                            representative = chain_representatives.get(rep)
                            if representative and representative.startswith(f"TRAIN_{pdb_code}_"):
                                should_keep_pdb = True
                                break
                    
                    if should_keep_pdb:
                        break
                
                if should_keep_pdb or not any(f"TRAIN_{pdb_code}_" in str(members) for members in clusters.values()):
                    selected_pdbs.add(pdb_code)
            
            selected_pdbs_by_subgroup[subgroup] = selected_pdbs
            total_selected += len(selected_pdbs)
        
        test_reduction_rate = (total_excluded_by_test / total_original) * 100 if total_original > 0 else 0
        cluster_reduction_rate = ((total_original - total_excluded_by_test - total_selected) / total_original) * 100 if total_original > 0 else 0
        
        print(f"   Selected {total_selected}/{total_original} PDBs")
        print(f"   Excluded by test similarity: {total_excluded_by_test} PDBs ({test_reduction_rate:.1f}%)")
        print(f"   Excluded by clustering: {total_original - total_excluded_by_test - total_selected} PDBs ({cluster_reduction_rate:.1f}%)")
        
        return selected_pdbs_by_subgroup
    
    def run_deduplication(self):
        print(f"   Starting training set deduplication with test exclusion...")
        print(f"   Input file: {self.input_file}")
        print(f"   Test file: {self.test_file}")
        print(f"   Random seed: {self.random_seed}")
        print(f"   Similarity threshold: {self.similarity_threshold}")
        print(f"   Coverage threshold: {self.coverage_threshold}")
        
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"Input file not found: {self.input_file}")
        
        original_df = pd.read_csv(self.input_file)
        print(f"   Loaded {len(original_df)} entries with {original_df['pdb'].nunique()} unique PDBs")
        
        df = original_df.copy()
        
        test_sequences_by_subgroup = self.load_test_sequences_by_subgroup()
        
        subgroup_sequences = self.extract_sequences_by_subgroup(df)
        
        total_sequences = sum(len(sequences) for sequences in subgroup_sequences.values())
        if total_sequences == 0:
            raise RuntimeError("No sequences extracted from PDB files")
        
        subgroup_clusters, excluded_train_chains = self.run_clustering_by_subgroup_with_test_exclusion(
            subgroup_sequences, test_sequences_by_subgroup)
        
        selected_pdbs_by_subgroup = self.select_representative_pdbs_by_subgroup(
            df, subgroup_clusters, excluded_train_chains)
        
        all_selected_pdbs = set()
        for subgroup, pdbs in selected_pdbs_by_subgroup.items():
            all_selected_pdbs.update(pdbs)
        
        filtered_df = original_df[original_df['pdb'].isin(all_selected_pdbs)].copy()
        
        if 'Unnamed: 0' in filtered_df.columns:
            filtered_df = filtered_df.drop('Unnamed: 0', axis=1)
        filtered_df.insert(0, 'Unnamed: 0', range(len(filtered_df)))
        
        filtered_df.to_csv(self.output_file, index=False)
        
        print(f"   Training set deduplication completed:")
        print(f"   Original: {len(original_df)} entries, {original_df['pdb'].nunique()} PDBs")
        print(f"   Final: {len(filtered_df)} entries, {len(all_selected_pdbs)} PDBs")
        print(f"   Entry reduction: {(1-len(filtered_df)/len(original_df))*100:.1f}%")
        print(f"   PDB reduction: {(1-len(all_selected_pdbs)/original_df['pdb'].nunique())*100:.1f}%")
        print(f"   Output saved to: {self.output_file}")
        
        original_temp = original_df.copy()
        original_temp['Subgroup'] = original_temp['Subgroup'].fillna('Unknown')
        filtered_temp = filtered_df.copy()
        filtered_temp['Subgroup'] = filtered_temp['Subgroup'].fillna('Unknown')
        
        all_subgroups = set(original_temp['Subgroup'].unique()) | set(filtered_temp['Subgroup'].unique())
        
        for subgroup in sorted(all_subgroups):
            if subgroup == 'Unknown':
                display_name = ''
                original_count = len(original_df[original_df['Subgroup'].isna()])
                final_count = len(filtered_df[filtered_df['Subgroup'].isna()])
            else:
                display_name = str(subgroup)
                original_count = len(original_df[original_df['Subgroup'] == subgroup])
                final_count = len(filtered_df[filtered_df['Subgroup'] == subgroup])
            
            if original_count > 0:
                reduction = (1 - final_count/original_count)*100 if original_count > 0 else 0
                if display_name == '':
                    print(f"   [Empty]: {original_count} to {final_count} ({reduction:.1f}% reduction)")
                else:
                    print(f"   {display_name}: {original_count} to {final_count} ({reduction:.1f}% reduction)")
        
        return filtered_df


def main():
    deduplicator = TrainSetDeduplicator()
    
    try:
        result_df = deduplicator.run_deduplication()
        print("Training set deduplication successful!")
        return result_df
    except Exception as e:
        print(f"Training set deduplication failed: {e}")
        raise


if __name__ == "__main__":
    main()
