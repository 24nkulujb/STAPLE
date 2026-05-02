import numpy as np
from Bio import PDB
from functools import lru_cache
from collections import defaultdict
import torch


class InterfaceDetector:
    
    def __init__(self, interface_cutoff=8.0, gpu_id=3):
        self.interface_cutoff = interface_cutoff
        self.device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
        self._parser = PDB.PDBParser(QUIET=True)
    
    @lru_cache(maxsize=128)
    def _load_structure(self, pdb_file):
        return self._parser.get_structure('protein', pdb_file)
    
    def _extract_residue_data(self, pdb_file):
        structure = self._load_structure(pdb_file)
        chain_data = {}
        
        for chain in structure[0]:
            residues = {}
            
            for residue in chain:
                if PDB.is_aa(residue, standard=True) and 'CA' in residue:
                    res_id = residue.get_id()[1]
                    res_type = residue.get_resname()
                    ca_coord = residue['CA'].get_coord()
                    
                    heavy_atoms = [atom.get_coord() for atom in residue 
                                   if not atom.get_name().startswith('H')]
                    
                    if heavy_atoms:
                        residues[res_id] = (res_type, ca_coord, heavy_atoms)
            
            if residues:
                chain_data[chain.id] = residues
        
        return chain_data
    
    def _compute_min_distance(self, coords1, coords2):
        if not coords1 or not coords2:
            return float('inf')
        
        n_pairs = len(coords1) * len(coords2)
        if self.device.type == 'cuda' and n_pairs > 100:
            try:
                c1 = torch.from_numpy(np.array(coords1)).to(dtype=torch.float32, device=self.device)
                c2 = torch.from_numpy(np.array(coords2)).to(dtype=torch.float32, device=self.device)
                
                diff = c1.unsqueeze(1) - c2.unsqueeze(0)
                distances = torch.sqrt(torch.sum(diff ** 2, dim=2))
                
                return torch.min(distances).item()
            except:
                pass
        
        min_dist = float('inf')
        for c1 in coords1:
            for c2 in coords2:
                dist = np.linalg.norm(c1 - c2)
                if dist < min_dist:
                    min_dist = dist
        
        return min_dist
    
    def detect_interface(self, pdb_file, ligand_chains, receptor_chains):
        ligand_set = set(ligand_chains)
        receptor_set = set(receptor_chains)
        overlap = ligand_set & receptor_set
        
        if overlap:
            receptor_set -= overlap
        
        ligand_chains = list(ligand_set)
        receptor_chains = list(receptor_set)
        
        chain_data = self._extract_residue_data(pdb_file)
        interface_residues = defaultdict(set)
        
        for lig_chain in ligand_chains:
            if lig_chain not in chain_data:
                continue
            
            for rec_chain in receptor_chains:
                if rec_chain not in chain_data:
                    continue
                
                lig_residues = chain_data[lig_chain]
                rec_residues = chain_data[rec_chain]
                
                for lig_res, (_, _, lig_coords) in lig_residues.items():
                    for rec_res, (_, _, rec_coords) in rec_residues.items():
                        min_dist = self._compute_min_distance(lig_coords, rec_coords)
                        
                        if min_dist <= self.interface_cutoff:
                            interface_residues[lig_chain].add(lig_res)
                            interface_residues[rec_chain].add(rec_res)
        
        return dict(interface_residues)
    
    def select_patch(self, pdb_file, ligand_chains, receptor_chains, 
                     interface_residues=None, patch_size=128):
        if interface_residues is None:
            interface_residues = self.detect_interface(pdb_file, ligand_chains, receptor_chains)
        
        if not interface_residues:
            return {}
        
        ligand_set = set(ligand_chains) - set(receptor_chains)
        receptor_set = set(receptor_chains)
        
        chain_data = self._extract_residue_data(pdb_file)
        
        ligand_interface = []
        receptor_interface = []
        
        for chain_id, res_ids in interface_residues.items():
            if chain_id not in chain_data:
                continue
            
            for res_id in res_ids:
                if res_id not in chain_data[chain_id]:
                    continue
                
                _, _, coords = chain_data[chain_id][res_id]
                
                if chain_id in ligand_set:
                    ligand_interface.append((chain_id, res_id, coords))
                elif chain_id in receptor_set:
                    receptor_interface.append((chain_id, res_id, coords))
        
        if not ligand_interface or not receptor_interface:
            return {}
        
        total_interface = len(ligand_interface) + len(receptor_interface)
        
        if total_interface > patch_size:
            selected = self._select_centered_patch(ligand_interface, receptor_interface, patch_size)
        elif total_interface == patch_size:
            selected = [(c, r) for c, r, _ in ligand_interface + receptor_interface]
        else:
            selected = self._select_expanded_patch(ligand_interface, receptor_interface, 
                                                   chain_data, interface_residues, 
                                                   ligand_set, receptor_set, patch_size)
        
        patch = defaultdict(set)
        for chain_id, res_id in selected:
            patch[chain_id].add(res_id)
        
        ligand_count = sum(1 for c, _ in selected if c in ligand_set)
        receptor_count = sum(1 for c, _ in selected if c in receptor_set)
        
        if ligand_count == 0 or receptor_count == 0:
            return {}
        
        return dict(patch)
    
    def _select_centered_patch(self, ligand_interface, receptor_interface, patch_size):
        min_dist = float('inf')
        seed_lig = seed_rec = None
        
        for lig_chain, lig_res, lig_coords in ligand_interface:
            for rec_chain, rec_res, rec_coords in receptor_interface:
                dist = self._compute_min_distance(lig_coords, rec_coords)
                if dist < min_dist:
                    min_dist = dist
                    seed_lig = (lig_chain, lig_res, lig_coords)
                    seed_rec = (rec_chain, rec_res, rec_coords)
        
        if not seed_lig or not seed_rec:
            return []
        
        selected = [(seed_lig[0], seed_lig[1]), (seed_rec[0], seed_rec[1])]
        current_interface = [seed_lig, seed_rec]
        
        remaining = []
        for c, r, coords in ligand_interface:
            if (c, r) != (seed_lig[0], seed_lig[1]):
                remaining.append((c, r, coords))
        for c, r, coords in receptor_interface:
            if (c, r) != (seed_rec[0], seed_rec[1]):
                remaining.append((c, r, coords))
        
        remaining_sorted = []
        for chain_id, res_id, coords in remaining:
            min_dist = min(self._compute_min_distance(coords, iface_coords)
                          for _, _, iface_coords in current_interface)
            remaining_sorted.append((chain_id, res_id, min_dist))
        
        remaining_sorted.sort(key=lambda x: x[2])
        
        needed = patch_size - 2
        selected.extend([(c, r) for c, r, _ in remaining_sorted[:needed]])
        
        return selected
    
    def _select_expanded_patch(self, ligand_interface, receptor_interface, chain_data,
                               interface_residues, ligand_set, receptor_set, patch_size):
        all_interface = ligand_interface + receptor_interface
        selected = [(c, r) for c, r, _ in all_interface]
        
        interface_keys = {(c, r) for c, res_set in interface_residues.items() for r in res_set}
        
        non_interface = []
        for chain_id, residues in chain_data.items():
            if chain_id in ligand_set or chain_id in receptor_set:
                for res_id, (_, _, coords) in residues.items():
                    if (chain_id, res_id) not in interface_keys:
                        non_interface.append((chain_id, res_id, coords))
        
        non_interface_sorted = []
        for chain_id, res_id, coords in non_interface:
            min_dist = min(self._compute_min_distance(coords, iface_coords)
                          for _, _, iface_coords in all_interface)
            non_interface_sorted.append((chain_id, res_id, min_dist))
        
        non_interface_sorted.sort(key=lambda x: x[2])
        
        needed = patch_size - len(selected)
        selected.extend([(c, r) for c, r, _ in non_interface_sorted[:needed]])
        
        return selected
    
    def get_statistics(self, interface_residues, ligand_chains, receptor_chains):
        ligand_set = set(ligand_chains)
        receptor_set = set(receptor_chains) - ligand_set
        
        ligand_count = sum(len(interface_residues.get(c, set())) for c in ligand_set)
        receptor_count = sum(len(interface_residues.get(c, set())) for c in receptor_set)
        total_count = ligand_count + receptor_count
        
        return {
            'total': total_count,
            'ligand': ligand_count,
            'receptor': receptor_count,
            'ratio': round(ligand_count / max(receptor_count, 1), 2)
        }
    
    def clear_cache(self):
        self._load_structure.cache_clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()