import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List, Optional
import os

LOCAL_ESM2_MODEL_PATH = os.path.expanduser("~/.cache/esm2_models/facebook_esm2_t33_650M_UR50D")

try:
    from transformers import AutoTokenizer, EsmModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from Bio import SeqIO
from Bio.PDB import PDBParser


three_to_one = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E',
    'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N',
    'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S',
    'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
}

standard_aa_names = set(three_to_one.keys())


class ESM2FeatureExtractor:
    
    def __init__(self, model_name="facebook/esm2_t33_650M_UR50D", device=None, 
                 local_model_path=LOCAL_ESM2_MODEL_PATH):

        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers library is required but not installed")
        
        if device is None:
            self.device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        if not os.path.exists(local_model_path):
            raise FileNotFoundError(
                f"Local model not found: {local_model_path}\n"
                f"Please download the model first using download_esm2_model.py"
            )
        
        required_files = ['config.json', 'tokenizer_config.json', 'vocab.txt']
        missing_files = []
        for file in required_files:
            if not os.path.exists(os.path.join(local_model_path, file)):
                missing_files.append(file)
        
        if missing_files:
            raise FileNotFoundError(
                f"Missing required files in {local_model_path}: {missing_files}"
            )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            local_model_path,
            local_files_only=True
        )
        
        self.model = EsmModel.from_pretrained(
            local_model_path,
            local_files_only=True
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.embed_dim = self.model.config.hidden_size
    
    def extract_features_from_sequences(self, sequences, chain_ids=None):
        if chain_ids is None:
            chain_ids = [f"chain_{i}" for i in range(len(sequences))]
        
        features = {}
        
        for chain_id, seq in zip(chain_ids, sequences):
            inputs = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                hidden_states = outputs.last_hidden_state
                sequence_representations = hidden_states[0, 1:len(seq)+1]
                features[chain_id] = sequence_representations.cpu()
        
        return features
    
    def extract_features_from_pdb(self, pdb_file, chain_ids=None):
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("protein", pdb_file)
        model = structure[0]
        
        sequences = []
        extracted_chain_ids = []
        residue_positions = {}
        
        for chain in model:
            chain_id = chain.id
            
            if chain_ids is not None and chain_id not in chain_ids:
                continue
            
            seq = ""
            pdb_to_seq_map = {}
            seq_pos = 0
            
            for residue in chain:
                if residue.id[0] == " ":
                    pdb_res_id = residue.id[1]
                    resname = residue.get_resname()
                    if resname in standard_aa_names:
                        seq += three_to_one[resname]
                        pdb_to_seq_map[pdb_res_id] = seq_pos
                        seq_pos += 1
            
            if seq:
                sequences.append(seq)
                extracted_chain_ids.append(chain_id)
                residue_positions[chain_id] = pdb_to_seq_map
        
        chain_features = self.extract_features_from_sequences(sequences, extracted_chain_ids)
        
        return chain_features, residue_positions
    
    def extract_interface_features(self, pdb_file, interface_residues, ligand_chains, receptor_chains):
        """Extract ESM2 features for interface residues (fixed to 128 residues)"""
        chain_features, residue_positions = self.extract_features_from_pdb(
            pdb_file, chain_ids=ligand_chains + receptor_chains
        )
        
        interface_embeddings = []
        max_residues = 128  # Fixed to 128 residues
        
        for chain_id, residue_indices in interface_residues.items():
            if chain_id not in chain_features:
                continue
            
            chain_embedding = chain_features[chain_id]
            pdb_to_seq_map = residue_positions[chain_id]
            
            for pdb_res_id in residue_indices:
                if pdb_res_id in pdb_to_seq_map:
                    seq_pos = pdb_to_seq_map[pdb_res_id]
                    if seq_pos < chain_embedding.shape[0]:
                        interface_embeddings.append(chain_embedding[seq_pos:seq_pos+1])
        
        if len(interface_embeddings) > max_residues:
            interface_embeddings = interface_embeddings[:max_residues]
        elif len(interface_embeddings) < max_residues:
            padding_size = max_residues - len(interface_embeddings)
            if interface_embeddings:
                padding = torch.zeros(padding_size, interface_embeddings[0].shape[-1])
                interface_embeddings.append(padding)
            else:
                interface_embeddings = [torch.zeros(max_residues, self.embed_dim)]
        
        if interface_embeddings:
            return torch.cat(interface_embeddings, dim=0)
        else:
            return torch.zeros(max_residues, self.embed_dim)


class CustomLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))
    
    def forward(self, x):
        return F.layer_norm(
            x, self.normalized_shape, self.gamma, self.beta, self.eps
        )


class GraphAttentionLayer(nn.Module):
    def __init__(self, node_dim, num_heads=8, ffn_dim=None):
        super().__init__()
        self.node_dim = node_dim
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        
        if ffn_dim is None:
            ffn_dim = node_dim * 4
        
        self.query_proj = nn.Linear(node_dim, node_dim)
        self.key_proj = nn.Linear(node_dim, node_dim)
        self.value_proj = nn.Linear(node_dim, node_dim)
        self.output_proj = nn.Linear(node_dim, node_dim)
        
        self.layer_norm1 = CustomLayerNorm(node_dim)
        self.layer_norm2 = CustomLayerNorm(node_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(node_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, node_dim)
        )
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        Q = self.query_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~mask, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.node_dim)
        attn_output = self.output_proj(attn_output)
        
        x = self.layer_norm1(x + attn_output)
        
        ffn_output = self.ffn(x)
        
        x = self.layer_norm2(x + ffn_output)
        
        return x


class GraphAttentionNetwork(nn.Module):
    def __init__(self, node_dim, num_layers=3, num_heads=8):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphAttentionLayer(node_dim, num_heads)
            for _ in range(num_layers)
        ])
    
    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return x


class ESM2ProteinRepresentationModule(nn.Module):
    
    def __init__(self, esm_model_name="facebook/esm2_t33_650M_UR50D", 
                 projection_dim=256, num_layers=3, num_heads=8,
                 device=None, local_model_path=LOCAL_ESM2_MODEL_PATH):
        super().__init__()
        
        self.esm_extractor = ESM2FeatureExtractor(
            model_name=esm_model_name,
            device=device,
            local_model_path=local_model_path
        )
        
        self.embed_dim = self.esm_extractor.embed_dim
        self.use_projection = True
        self.projection_dim = projection_dim
        self.output_dim = projection_dim * 2
        
        self.projection = nn.Linear(self.embed_dim, self.projection_dim)
        
        self.graph_attn = GraphAttentionNetwork(
            node_dim=self.projection_dim,
            num_layers=num_layers,
            num_heads=num_heads
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def extract_features(self, pdb_file, interface_residues, ligand_chains, receptor_chains):
        return self.esm_extractor.extract_interface_features(
            pdb_file, interface_residues, ligand_chains, receptor_chains
        )
    
    def forward(self, features=None, batch=None):
        if batch is not None and isinstance(batch, dict):
            if 'pdb_file' in batch and 'interface_residues' in batch:
                features = self.extract_features(
                    batch['pdb_file'],
                    batch['interface_residues'],
                    batch.get('ligand_chains', []),
                    batch.get('receptor_chains', [])
                )
            elif 'esm2_features' in batch:
                features = batch['esm2_features']
        
        if features is None:
            return torch.zeros(self.output_dim, device=next(self.parameters()).device)
        
        device = next(self.parameters()).device
        if isinstance(features, np.ndarray):
            features = torch.tensor(features, dtype=torch.float32, device=device)
        elif isinstance(features, torch.Tensor):
            features = features.to(device)
        
        need_squeeze = False
        if len(features.shape) == 2:
            features = features.unsqueeze(0)
            need_squeeze = True
        
        if self.use_projection:
            features = self.projection(features)
        
        residue_mask = (features.sum(dim=-1) != 0)
        
        updated_features = self.graph_attn(features, mask=residue_mask)
        
        masked_features = updated_features * residue_mask.unsqueeze(-1)
        
        mean_pool = masked_features.sum(dim=1) / residue_mask.sum(dim=1, keepdim=True).clamp(min=1)
        max_pool = masked_features.max(dim=1)[0]
        
        pooled_features = torch.cat([mean_pool, max_pool], dim=-1)
        
        if need_squeeze:
            pooled_features = pooled_features.squeeze(0)
        
        return pooled_features

