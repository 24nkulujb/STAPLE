import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import traceback


class SimplexMessagePassing(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        nn.init.xavier_uniform_(self.linear1.weight, gain=1.0)
        nn.init.xavier_uniform_(self.linear2.weight, gain=1.0)
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)
    
    def forward(self, features, adj_matrix, degree_matrix=None):
        batch_size, num_simplices, feature_dim = features.shape
        device = features.device
        
        identity = torch.eye(num_simplices, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        
        if degree_matrix is not None:
            degree_with_self = degree_matrix.unsqueeze(-1) + 1.0
            norm_adj = (adj_matrix + identity) / degree_with_self.clamp(min=1.0)
        else:
            adj_with_self = adj_matrix + identity
            rowsum = adj_with_self.sum(dim=2, keepdim=True).clamp(min=1e-8)
            norm_adj = adj_with_self / rowsum
            
        aggregated = torch.bmm(norm_adj, features)
        reshaped = aggregated.reshape(-1, feature_dim)
        
        transformed = self.linear1(reshaped)
        transformed = self.norm(transformed)
        transformed = F.relu(transformed)
        transformed = self.linear2(transformed)
        
        output = transformed.view(batch_size, num_simplices, self.output_dim)
        
        return output


class ProteinFeatureExtractor(nn.Module):
    
    def __init__(self, input_dim_0=20, input_dim_1=16, n_layers=3, 
                 distance_thresholds=(2.0, 2.5, 3.0, 3.5, 4.0)):
        super().__init__()
        
        self.input_dim_0 = input_dim_0
        self.input_dim_1 = input_dim_1
        self.hidden_dim_0 = 20
        self.hidden_dim_1 = 16
        self.n_layers = n_layers
        self.distance_thresholds = distance_thresholds
        
        self.proj_0 = nn.Linear(input_dim_0, self.hidden_dim_0)
        self.proj_1 = nn.Linear(input_dim_1, self.hidden_dim_1)
        
        self.mp_layers = nn.ModuleDict()
        
        for threshold_idx, threshold in enumerate(distance_thresholds):
            for layer in range(n_layers):
                self.mp_layers[f'mp_{threshold_idx}_0_{layer}'] = SimplexMessagePassing(
                    self.hidden_dim_0, self.hidden_dim_0, self.hidden_dim_0
                )
                self.mp_layers[f'mp_{threshold_idx}_1_{layer}'] = SimplexMessagePassing(
                    self.hidden_dim_1, self.hidden_dim_1, self.hidden_dim_1
                )
        
        self.feature_dim_per_threshold = (self.hidden_dim_0 + self.input_dim_0 + 
                                          self.hidden_dim_1 + self.input_dim_1)
        self.output_dim = len(distance_thresholds) * self.feature_dim_per_threshold * 2
    
    def forward(self, complex_data):
        device = next(self.parameters()).device
        
        if 'scales' in complex_data:
            threshold_embeddings_mean = []
            threshold_embeddings_max = []
            
            for threshold_idx, threshold in enumerate(self.distance_thresholds):
                if threshold not in complex_data['scales']:
                    continue
                    
                scale_key = f'scale_{threshold}'
                if scale_key not in complex_data:
                    continue
                
                scale_data = complex_data[scale_key]
                
                simplex_embeddings_mean = []
                simplex_embeddings_max = []
                
                embedding_0_mean, embedding_0_max = self._process_simplex_dual_pooling(
                    scale_data, 0, threshold_idx
                )
                if embedding_0_mean is not None and embedding_0_max is not None:
                    simplex_embeddings_mean.append(embedding_0_mean)
                    simplex_embeddings_max.append(embedding_0_max)
                
                embedding_1_mean, embedding_1_max = self._process_simplex_dual_pooling(
                    scale_data, 1, threshold_idx
                )
                if embedding_1_mean is not None and embedding_1_max is not None:
                    simplex_embeddings_mean.append(embedding_1_mean)
                    simplex_embeddings_max.append(embedding_1_max)
                
                if simplex_embeddings_mean:
                    threshold_embedding_mean = torch.cat(simplex_embeddings_mean, dim=1)
                    threshold_embeddings_mean.append(threshold_embedding_mean)
                
                if simplex_embeddings_max:
                    threshold_embedding_max = torch.cat(simplex_embeddings_max, dim=1)
                    threshold_embeddings_max.append(threshold_embedding_max)
            
            if threshold_embeddings_mean and threshold_embeddings_max:
                all_mean_features = torch.cat(threshold_embeddings_mean, dim=1)
                all_max_features = torch.cat(threshold_embeddings_max, dim=1)
                final_embedding = torch.cat([all_mean_features, all_max_features], dim=1)
                return final_embedding.squeeze(0)
            else:
                return torch.zeros(self.output_dim, device=device)
        else:
            return self.process_single_scale(complex_data, device)
    
    def _process_simplex_dual_pooling(self, scale_data, order, threshold_idx):
        """Process simplex and return both mean and max pooled features"""
        device = next(self.parameters()).device
        
        if scale_data[f'num_{order}'] <= 0:
            if order == 0:
                zero_tensor = torch.zeros(1, self.hidden_dim_0 + self.input_dim_0, device=device)
                return zero_tensor, zero_tensor
            elif order == 1:
                zero_tensor = torch.zeros(1, self.hidden_dim_1 + self.input_dim_1, device=device)
                return zero_tensor, zero_tensor
            else:
                return None, None
        
        features = scale_data[f'features_{order}']
        adj = scale_data[f'adj_{order}']
        
        if order == 0:
            degree = scale_data['upper_degree_0']
        else:
            degree = scale_data[f'lower_degree_{order}']
        
        if isinstance(features, np.ndarray):
            features = torch.tensor(features, dtype=torch.float32, device=device)
        else:
            features = features.to(device=device, dtype=torch.float32)
        
        raw_features = features.clone()
        
        if isinstance(adj, np.ndarray):
            adj = torch.tensor(adj, dtype=torch.float32, device=device).unsqueeze(0)
        else:
            adj = adj.to(device=device, dtype=torch.float32).unsqueeze(0)
        
        if isinstance(degree, np.ndarray):
            degree = torch.tensor(degree, dtype=torch.float32, device=device).unsqueeze(0)
        else:
            degree = degree.to(device=device, dtype=torch.float32).unsqueeze(0)
        
        if order == 0:
            h = self.proj_0(features).unsqueeze(0)
        else:
            h = self.proj_1(features).unsqueeze(0)
        
        for layer in range(self.n_layers):
            mp_layer = self.mp_layers[f'mp_{threshold_idx}_{order}_{layer}']
            h = mp_layer(h, adj, degree)
        
        final_features = torch.cat([h.squeeze(0), raw_features], dim=1)
        
        mean_pooled = final_features.mean(dim=0, keepdim=True)
        max_pooled = final_features.max(dim=0, keepdim=True)[0]
        
        return mean_pooled, max_pooled
    
    def process_single_scale(self, complex_data, device):
        """Process single scale data (fallback)"""
        simplex_embeddings_mean = []
        simplex_embeddings_max = []
        
        embedding_0_mean, embedding_0_max = self._process_simplex_dual_pooling(complex_data, 0, 0)
        if embedding_0_mean is not None and embedding_0_max is not None:
            simplex_embeddings_mean.append(embedding_0_mean)
            simplex_embeddings_max.append(embedding_0_max)
        
        embedding_1_mean, embedding_1_max = self._process_simplex_dual_pooling(complex_data, 1, 0)
        if embedding_1_mean is not None and embedding_1_max is not None:
            simplex_embeddings_mean.append(embedding_1_mean)
            simplex_embeddings_max.append(embedding_1_max)
        
        if simplex_embeddings_mean and simplex_embeddings_max:
            mean_features = torch.cat(simplex_embeddings_mean, dim=1)
            max_features = torch.cat(simplex_embeddings_max, dim=1)
            final_embedding = torch.cat([mean_features, max_features], dim=1)
            return final_embedding.squeeze(0)
        else:
            return torch.zeros(self.output_dim, device=device)


class ComplexProcessor:
    """Process protein complexes for feature extraction"""
    
    def __init__(self, interface_detector, simplex_builder, esm2_extractor=None, interface_cache=None):
        self.interface_detector = interface_detector
        self.simplex_builder = simplex_builder
        self.esm2_extractor = esm2_extractor
        self.interface_cache = interface_cache
    
    def process_complex(self, pdb_file, ligand_chains, receptor_chains):
        try:
            # Step 1: Detect interface residues
            interface_residues = {}
            
            if self.interface_cache:
                def compute_interface():
                    return self.interface_detector.detect_interface(
                        pdb_file, ligand_chains, receptor_chains
                    )
                
                interface_residues = self.interface_cache.get_interface(
                    pdb_file, ligand_chains, receptor_chains,
                    cutoff=self.interface_detector.interface_cutoff,
                    compute_func=compute_interface
                )
            else:
                interface_residues = self.interface_detector.detect_interface(
                    pdb_file, ligand_chains, receptor_chains
                )
            
            if not interface_residues:
                return {'success': False, 'error': 'No interface residues found'}
            
            # Step 2: Build simplicial complexes
            topo_features = self.simplex_builder.build_complex_from_interface(
                pdb_file, interface_residues, ligand_chains, receptor_chains
            )
            
            if not topo_features:
                return {'success': False, 'error': 'Failed to build simplicial complexes'}
            
            # Step 3: Extract ESM2 features
            esm2_features = None
            if self.esm2_extractor is not None:
                try:
                    if self.interface_cache:
                        def compute_esm2_features():
                            return self.esm2_extractor.extract_features(
                                pdb_file, interface_residues, ligand_chains, receptor_chains
                            )
                        
                        esm2_features = self.interface_cache.get_esm2_features(
                            pdb_file, ligand_chains, receptor_chains,
                            patch_size=128,
                            compute_func=compute_esm2_features
                        )
                        
                        if esm2_features is not None:
                            if isinstance(esm2_features, np.ndarray):
                                device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
                                esm2_features = torch.tensor(esm2_features, dtype=torch.float32, device=device)
                    else:
                        esm2_features = self.esm2_extractor.extract_features(
                            pdb_file, interface_residues, ligand_chains, receptor_chains
                        )
                    
                    if esm2_features is not None and isinstance(esm2_features, np.ndarray):
                        device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
                        esm2_features = torch.tensor(esm2_features, dtype=torch.float32, device=device)
                        
                except Exception as e:
                    esm2_features = None
            
            return {
                'success': True,
                'topo_features': topo_features,
                'esm2_features': esm2_features
            }
        
        except Exception as e:
            traceback.print_exc()
            return {'success': False, 'error': str(e)}