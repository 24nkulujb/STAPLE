import numpy as np
import pandas as pd
import traceback
from tqdm import tqdm
import torch
from collections import defaultdict
from Bio import PDB


class SimplexBuilder:
    
    def __init__(self, distance_thresholds=[2.0, 2.5, 3.0, 3.5, 4.0], device=None):
        self.distance_thresholds = distance_thresholds
        self.amino_acids = [
            'ALA', 'CYS', 'ASP', 'GLU', 'PHE', 'GLY', 'HIS', 'ILE', 'LYS', 'LEU',
            'MET', 'ASN', 'PRO', 'GLN', 'ARG', 'SER', 'THR', 'VAL', 'TRP', 'TYR'
        ]
        
        if device is None:
            self.device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

    def calculate_min_distance_between_residues(self, residue1_coords, residue2_coords):
        if len(residue1_coords) == 0 or len(residue2_coords) == 0:
            return float('inf')
        
        if self.device.type == 'cuda':
            try:
                coords1 = torch.from_numpy(residue1_coords).to(
                    dtype=torch.float32, device=self.device
                )
                coords2 = torch.from_numpy(residue2_coords).to(
                    dtype=torch.float32, device=self.device
                )
                
                diff = coords1.unsqueeze(1) - coords2.unsqueeze(0)
                distances = torch.sqrt(torch.sum(diff ** 2, dim=2))
                min_distance = torch.min(distances).item()
                
                return min_distance
            except Exception:
                pass
        
        distances = np.sqrt(np.sum(
            (residue1_coords[:, np.newaxis, :] - residue2_coords[np.newaxis, :, :]) ** 2, 
            axis=2
        ))
        return np.min(distances)

    def _calculate_distance_matrix_gpu(self, all_atom_coords):
        num_residues = len(all_atom_coords)
        min_distances = np.full((num_residues, num_residues), np.inf, dtype=np.float32)
        
        for i in range(num_residues):
            for j in range(i + 1, num_residues):
                min_dist = self.calculate_min_distance_between_residues(
                    all_atom_coords[i], all_atom_coords[j]
                )
                min_distances[i, j] = min_dist
                min_distances[j, i] = min_dist
        
        np.fill_diagonal(min_distances, 0.0)
        return min_distances

    def _safe_normalize(self, vector):
        norm = np.linalg.norm(vector)
        if norm > 0:
            return vector / norm
        else:
            return np.zeros(3)

    def _calculate_sidechain_centroid(self, residue_coords):
        if len(residue_coords) > 4:
            return np.mean(residue_coords[4:], axis=0)
        else:
            return residue_coords[1] if len(residue_coords) > 1 else residue_coords[0]

    def _calculate_residue_centroid(self, residue_coords):
        return np.mean(residue_coords, axis=0)

    def _find_closest_atoms_vector(self, coords1, coords2):
        if len(coords1) == 0 or len(coords2) == 0:
            return np.zeros(3)
        
        distances = np.sqrt(np.sum(
            (coords1[:, np.newaxis, :] - coords2[np.newaxis, :, :]) ** 2, 
            axis=2
        ))
        
        min_idx = np.unravel_index(np.argmin(distances), distances.shape)
        closest_vector = coords2[min_idx[1]] - coords1[min_idx[0]]
        
        return self._safe_normalize(closest_vector)

    def _compute_16dim_edge_features(self, residue_data, simplex_1, min_distances):
        all_atom_coords = residue_data['all_atom_coords']
        ca_coords = residue_data['ca_coords']
        
        n_edges = len(simplex_1)
        features = np.zeros((n_edges, 16), dtype=np.float32)
        
        for idx, (i, j) in enumerate(simplex_1):
            coords_i = all_atom_coords[i]
            coords_j = all_atom_coords[j]
            
            ca_i = ca_coords[i]
            ca_j = ca_coords[j]
            
            ca_distance = np.linalg.norm(ca_j - ca_i)
            min_distance = min_distances[i, j]
            
            centroid_i = self._calculate_residue_centroid(coords_i)
            centroid_j = self._calculate_residue_centroid(coords_j)
            centroid_distance = np.linalg.norm(centroid_j - centroid_i)
            
            sidechain_i = self._calculate_sidechain_centroid(coords_i)
            sidechain_j = self._calculate_sidechain_centroid(coords_j)
            sidechain_distance = np.linalg.norm(sidechain_j - sidechain_i)
            
            distance_vector = np.array([
                ca_distance, min_distance, centroid_distance, sidechain_distance
            ], dtype=np.float32)
            
            ca_direction = self._safe_normalize(ca_j - ca_i)
            closest_vector = self._find_closest_atoms_vector(coords_i, coords_j)
            centroid_direction = self._safe_normalize(centroid_j - centroid_i)
            sidechain_direction = self._safe_normalize(sidechain_j - sidechain_i)
            
            features[idx, :4] = distance_vector
            features[idx, 4:7] = ca_direction
            features[idx, 7:10] = closest_vector
            features[idx, 10:13] = centroid_direction
            features[idx, 13:16] = sidechain_direction
        
        return features

    def _compute_neighborhood_frequency(self, residue_data, distances, threshold):
        residue_types = residue_data['residue_types']
        num_residues = len(residue_types)
        
        neighborhood_freq = np.zeros((num_residues, 20))
        
        for i in range(num_residues):
            neighbors = distances[i] <= threshold
            neighbors[i] = False
            
            if np.sum(neighbors) > 0:
                for j in np.where(neighbors)[0]:
                    res_type = residue_types[j]
                    if res_type in self.amino_acids:
                        aa_idx = self.amino_acids.index(res_type)
                        neighborhood_freq[i, aa_idx] += 1
                
                total_neighbors = np.sum(neighborhood_freq[i])
                if total_neighbors > 0:
                    neighborhood_freq[i] /= total_neighbors
        
        return neighborhood_freq

    def build_simplicial_complex(self, residue_data):
        try:
            residue_types = residue_data['residue_types']
            ca_coords = residue_data['ca_coords']
            all_atom_coords = residue_data['all_atom_coords']
            chain_ids = residue_data['chain_ids']
            chain_types = residue_data['chain_types']
            num_residues = len(residue_types)
            
            min_distances = self._calculate_distance_matrix_gpu(all_atom_coords)
            
            multi_scale_complexes = {}
            
            for threshold in self.distance_thresholds:
                simplex_0 = list(range(num_residues))
                
                mask = min_distances <= threshold
                np.fill_diagonal(mask, False)
                simplex_1_indices = np.where(np.triu(mask))
                simplex_1 = list(zip(simplex_1_indices[0].tolist(), simplex_1_indices[1].tolist()))
     
                adj_0 = np.eye(num_residues, dtype=np.float32)
                for i, j in simplex_1:
                    adj_0[i, j] = 1.0
                    adj_0[j, i] = 1.0
                
                n_edges = len(simplex_1)
                adj_1 = np.eye(max(1, n_edges), dtype=np.float32)
                
                vertex_to_edges = {}
                for idx, (i, j) in enumerate(simplex_1):
                    if i not in vertex_to_edges:
                        vertex_to_edges[i] = []
                    if j not in vertex_to_edges:
                        vertex_to_edges[j] = []
                    vertex_to_edges[i].append(idx)
                    vertex_to_edges[j].append(idx)
                
                for vertex, edge_indices in vertex_to_edges.items():
                    for i in range(len(edge_indices)):
                        for j in range(i+1, len(edge_indices)):
                            idx1 = edge_indices[i]
                            idx2 = edge_indices[j]
                            adj_1[idx1, idx2] = 1.0
                            adj_1[idx2, idx1] = 1.0
                
                features_0 = self._compute_neighborhood_frequency(residue_data, min_distances, threshold)
                features_1 = self._compute_16dim_edge_features(residue_data, simplex_1, min_distances)
                
                upper_degree_0 = np.sum(adj_0, axis=1)
                lower_degree_1 = np.array([2] * len(simplex_1)) if simplex_1 else np.zeros(0)
                
                complex_data = {
                    'simplex_0': simplex_0,
                    'simplex_1': simplex_1,
                    'features_0': features_0,
                    'features_1': features_1,
                    'adj_0': adj_0,
                    'adj_1': adj_1,
                    'upper_degree_0': upper_degree_0,
                    'lower_degree_1': lower_degree_1,
                    'num_0': len(simplex_0),
                    'num_1': len(simplex_1)
                }
                
                multi_scale_complexes[f'scale_{threshold}'] = complex_data
            
            multi_scale_complexes['distances'] = min_distances
            multi_scale_complexes['chain_ids'] = chain_ids
            multi_scale_complexes['chain_types'] = chain_types
            multi_scale_complexes['scales'] = self.distance_thresholds
            
            return multi_scale_complexes
            
        except Exception as e:
            traceback.print_exc()
            return self._create_empty_multi_scale_complex()

    def _create_empty_multi_scale_complex(self):
        multi_scale_complex = {}
        
        for threshold in self.distance_thresholds:
            multi_scale_complex[f'scale_{threshold}'] = {
                'simplex_0': [],
                'simplex_1': [],
                'features_0': np.zeros((0, 20)),
                'features_1': np.zeros((0, 16)),
                'adj_0': np.zeros((0, 0)),
                'adj_1': np.zeros((0, 0)),
                'upper_degree_0': np.zeros(0),
                'lower_degree_1': np.zeros(0),
                'num_0': 0,
                'num_1': 0
            }
        
        multi_scale_complex['distances'] = np.zeros((0, 0))
        multi_scale_complex['chain_ids'] = []
        multi_scale_complex['chain_types'] = []
        multi_scale_complex['scales'] = self.distance_thresholds
        
        return multi_scale_complex

    def _extract_residue_data_from_interface(self, pdb_file, interface_residues,
                                            ligand_chains, receptor_chains):
        try:
            parser = PDB.PDBParser(QUIET=True)
            structure = parser.get_structure('protein', pdb_file)
            model = structure[0]
            
            residue_types = []
            ca_coords = []
            all_atom_coords = []
            chain_ids = []
            chain_types = []
            
            for chain in model:
                chain_id = chain.id
                
                for residue in chain:
                    if residue.id[0] != ' ':
                        continue
                    
                    res_id = residue.id[1]
                    
                    if (chain_id, res_id) not in interface_residues:
                        continue
                    
                    res_name = residue.get_resname()
                    
                    if res_name not in self.amino_acids:
                        continue
                    
                    ca_atom = residue['CA'] if 'CA' in residue else None
                    if ca_atom is None:
                        continue
                    
                    coords = []
                    for atom in residue:
                        if atom.element != 'H':
                            coords.append(atom.coord)
                    
                    if len(coords) == 0:
                        continue
                    
                    residue_types.append(res_name)
                    ca_coords.append(ca_atom.coord)
                    all_atom_coords.append(np.array(coords))
                    chain_ids.append(chain_id)
                    
                    if chain_id in ligand_chains:
                        chain_types.append('ligand')
                    elif chain_id in receptor_chains:
                        chain_types.append('receptor')
                    else:
                        chain_types.append('unknown')
            
            if len(residue_types) == 0:
                return None
            
            return {
                'residue_types': residue_types,
                'ca_coords': np.array(ca_coords),
                'all_atom_coords': all_atom_coords,
                'chain_ids': chain_ids,
                'chain_types': chain_types
            }
            
        except Exception as e:
            return None

    def build_complex_from_interface(self, pdb_file, interface_residues,
                                   ligand_chains, receptor_chains):
        try:
            all_interface_residues = {}
            for chain_id, residues in interface_residues.items():
                for res_id in residues:
                    all_interface_residues[(chain_id, res_id)] = True
            
            if not all_interface_residues:
                return None
            
            residue_data = self._extract_residue_data_from_interface(
                pdb_file, all_interface_residues, ligand_chains, receptor_chains
            )
            
            if not residue_data:
                return None
            
            complex_data = self.build_simplicial_complex(residue_data)
            
            if not complex_data:
                return None
            
            return complex_data
            
        except Exception as e:
            traceback.print_exc()
            return None