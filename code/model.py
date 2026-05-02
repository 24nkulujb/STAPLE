import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os


class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dims=[512, 256], 
                 output_dim=1, dropout_rate=0.2):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        
        layers = []
        
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(dropout_rate))
        
        for i in range(1, len(hidden_dims)):
            layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            layers.append(nn.BatchNorm1d(hidden_dims[i]))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout_rate))
        
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        
        self.layers = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        original_shape = x.shape
        was_1d = False
        
        if x.dim() == 1:
            x = x.unsqueeze(0)
            was_1d = True
        
        need_eval_mode = (x.size(0) == 1 and self.training)
        if need_eval_mode:
            self.eval()
        
        output = self.layers(x)
        
        if need_eval_mode:
            self.train()
        
        if was_1d and output.shape[0] == 1:
            output = output.squeeze(0)
        
        return output


class ProteinAffinityPredictor(nn.Module):
    
    def __init__(self, feature_extractor, esm2_model, hidden_dims=[512, 256],
                 dropout_rate=0.2):
        super().__init__()
        
        if esm2_model is None:
            raise ValueError("ESM2 model is REQUIRED!")
        
        self.feature_extractor = feature_extractor
        self.esm2_model = esm2_model
        
        topology_dim = feature_extractor.output_dim
        esm2_dim = 512
        
        self.topology_dim = topology_dim
        self.esm2_dim = esm2_dim
        self.combined_dim = topology_dim + esm2_dim
        
        self.predictor = MLP(
            input_dim=self.combined_dim,
            hidden_dims=hidden_dims,
            output_dim=1,
            dropout_rate=dropout_rate
        )
    
    def forward(self, complex_data, esm2_features):
        if esm2_features is None:
            raise ValueError("ESM2 features are REQUIRED!")
        
        topology_embedding = self.feature_extractor(complex_data)
        esm2_embedding = self.esm2_model(esm2_features)
        
        if topology_embedding.dim() != esm2_embedding.dim():
            if topology_embedding.dim() == 1 and esm2_embedding.dim() == 2:
                esm2_embedding = esm2_embedding.squeeze(0)
            elif topology_embedding.dim() == 2 and esm2_embedding.dim() == 1:
                esm2_embedding = esm2_embedding.unsqueeze(0)
        
        combined_embedding = torch.cat([topology_embedding, esm2_embedding], dim=-1)
        dG = self.predictor(combined_embedding)
        
        return dG
    
    def predict_from_complex(self, complexes, esm2_features):
        return self.forward(complexes, esm2_features)


class ProteinInteractionModel:
    
    def __init__(self, interface_detector, simplex_builder, feature_extractor, 
                 predictor, esm2_feature_extractor, interface_cache=None):
        
        if esm2_feature_extractor is None:
            raise ValueError("ESM2 feature extractor is REQUIRED!")
        
        self.interface_detector = interface_detector
        self.simplex_builder = simplex_builder
        self.feature_extractor = feature_extractor
        self.predictor = predictor
        self.esm2_feature_extractor = esm2_feature_extractor
        self.interface_cache = interface_cache
        
        self.feature_extractor.eval()
        self.predictor.eval()
    
    def predict_affinity(self, pdb_file, ligand_chains, receptor_chains, training=False):
        try:
            # Step 1: Detect interface residues
            interface_residues = self.interface_detector.detect_interface(
                pdb_file, ligand_chains, receptor_chains
            )
            
            if not interface_residues:
                return {
                    'success': False, 
                    'error': 'No interface residues found',
                    'predicted_dG': float('nan')
                }
            
            # Step 2: Build simplicial complexes
            if self.interface_cache:
                def compute_topology():
                    return self.simplex_builder.build_complex_from_interface(
                        pdb_file, interface_residues,
                        ligand_chains, receptor_chains
                    )
                
                complexes = self.interface_cache.get_topology(
                    pdb_file, ligand_chains, receptor_chains,
                    thresholds=self.simplex_builder.distance_thresholds,
                    compute_func=compute_topology
                )
            else:
                complexes = self.simplex_builder.build_complex_from_interface(
                    pdb_file, interface_residues,
                    ligand_chains, receptor_chains
                )
            
            if not complexes:
                return {
                    'success': False, 
                    'error': 'Failed to build simplicial complexes',
                    'predicted_dG': float('nan')
                }
            
            # Step 3: Extract ESM2 features
            esm2_features = None
            try:
                if self.interface_cache:
                    def compute_esm2_features():
                        return self.esm2_feature_extractor.extract_features(
                            pdb_file, interface_residues, ligand_chains, receptor_chains
                        )
                    
                    esm2_features = self.interface_cache.get_esm2_features(
                        pdb_file, ligand_chains, receptor_chains,
                        patch_size=128,
                        compute_func=compute_esm2_features
                    )
                else:
                    esm2_features = self.esm2_feature_extractor.extract_features(
                        pdb_file, interface_residues, ligand_chains, receptor_chains
                    )
                
                if esm2_features is not None:
                    device = next(self.feature_extractor.parameters()).device
                    if isinstance(esm2_features, np.ndarray):
                        esm2_features = torch.tensor(esm2_features, dtype=torch.float32, device=device)
                    elif isinstance(esm2_features, torch.Tensor):
                        esm2_features = esm2_features.to(device)
                        
            except Exception as e:
                return {
                    'success': False,
                    'error': f'ESM2 feature extraction failed: {str(e)}',
                    'predicted_dG': float('nan')
                }
            
            if esm2_features is None:
                return {
                    'success': False,
                    'error': 'ESM2 features are REQUIRED',
                    'predicted_dG': float('nan')
                }
            
            # Step 4: Predict binding affinity
            device = next(self.feature_extractor.parameters()).device
            torch_complexes = self._convert_complex_to_torch(complexes, device)
            
            if not training:
                with torch.no_grad():
                    predicted_dG = self.predictor.predict_from_complex(torch_complexes, esm2_features)
                    dG_value = predicted_dG.item() if predicted_dG.numel() == 1 else predicted_dG.mean().item()
            else:
                predicted_dG = self.predictor.predict_from_complex(torch_complexes, esm2_features)
                dG_value = predicted_dG
            
            return {
                'success': True,
                'predicted_dG': dG_value
            }
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                'success': False, 
                'error': str(e),
                'predicted_dG': float('nan')
            }
    
    def _convert_complex_to_torch(self, complex_data, device):
        torch_complex = {}
        
        for key, value in complex_data.items():
            if isinstance(value, dict):
                torch_complex[key] = self._convert_complex_to_torch(value, device)
            elif isinstance(value, np.ndarray):
                torch_complex[key] = torch.tensor(value, dtype=torch.float32, device=device)
            elif isinstance(value, list):
                torch_complex[key] = value
            else:
                torch_complex[key] = value
        
        return torch_complex
    
    def batch_predict(self, complex_data_list):
        results = {}
        
        for idx, (pdb_file, ligand_chains, receptor_chains) in enumerate(complex_data_list):
            try:
                result = self.predict_affinity(pdb_file, ligand_chains, receptor_chains)
                pdb_id = os.path.basename(pdb_file).split('.')[0]
                results[pdb_id] = result
            except Exception as e:
                pass
        
        return results
    
    def save_model(self, filepath):
        checkpoint = {
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'predictor_state_dict': self.predictor.state_dict(),
            'simplex_builder_thresholds': self.simplex_builder.distance_thresholds,
            'interface_detector_cutoff': self.interface_detector.interface_cutoff,
            'model_config': {
                'topology_dim': self.predictor.topology_dim,
                'esm2_dim': self.predictor.esm2_dim,
                'combined_dim': self.predictor.combined_dim,
                'distance_thresholds': self.simplex_builder.distance_thresholds,
                'interface_cutoff': self.interface_detector.interface_cutoff,
                'mode': 'combined_only'
            },
            'model_improvements': {
                'two_layer_mlp': True,
                'relu_activation': True,
                'batch_norm': True,
                'improved_dropout': True,
                'xavier_initialization': True,
                'batchnorm_handling': True,
                'updated_feature_dims': True,
                'dual_pooling': True,
                'combined_mode_only': True
            }
        }
        
        torch.save(checkpoint, filepath)
    
    @classmethod
    def load_model(cls, filepath, device=None, cache_dir=None, local_esm2_path=None):
        from interface_detector import InterfaceDetector
        from simplicial_complex import SimplexBuilder
        from feature_extractor import ProteinFeatureExtractor
        from esm2_feature import ESM2ProteinRepresentationModule
        
        if device is None:
            device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
        
        checkpoint = torch.load(filepath, map_location=device)
        
        simplex_thresholds = checkpoint.get('simplex_builder_thresholds', [2.0, 2.5, 3.0, 3.5, 4.0])
        interface_cutoff = checkpoint.get('interface_detector_cutoff', 8.0)
        
        interface_detector = InterfaceDetector(interface_cutoff=interface_cutoff)
        simplex_builder = SimplexBuilder(distance_thresholds=simplex_thresholds)
        
        feature_extractor = ProteinFeatureExtractor(
            input_dim_0=20,
            input_dim_1=16,
            n_layers=3,
            distance_thresholds=tuple(simplex_thresholds)
        )
        
        if local_esm2_path is None:
            try:
                from esm2_feature import LOCAL_ESM2_MODEL_PATH
                local_esm2_path = LOCAL_ESM2_MODEL_PATH
            except ImportError:
                local_esm2_path = os.path.expanduser("~/.cache/esm2_models/facebook_esm2_t33_650M_UR50D")
        
        try:
            esm2_model = ESM2ProteinRepresentationModule(
                esm_model_name="facebook/esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device,
                local_model_path=local_esm2_path
            ).to(device)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize ESM2: {str(e)}\nESM2 is REQUIRED!")
        
        predictor = ProteinAffinityPredictor(
            feature_extractor=feature_extractor,
            esm2_model=esm2_model,
            hidden_dims=[512, 256],
            dropout_rate=0.2
        )
        
        feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        predictor.load_state_dict(checkpoint['predictor_state_dict'])
        
        feature_extractor.to(device)
        predictor.to(device)
        
        interface_cache = None
        if cache_dir is not None:
            try:
                from cache import Cache
                interface_cache = Cache(cache_dir=cache_dir, readonly=True)
            except Exception as e:
                pass
        
        model = cls(
            interface_detector=interface_detector,
            simplex_builder=simplex_builder,
            feature_extractor=feature_extractor,
            predictor=predictor,
            esm2_feature_extractor=esm2_model,
            interface_cache=interface_cache
        )
        
        return model