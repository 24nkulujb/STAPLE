import os
import sys
import argparse
import traceback
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
import json
import warnings

# Project root directory (parent of code/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_trained_model(model_path, device, cache_dir):
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except Exception as e:
        raise
    
    from interface_detector import InterfaceDetector
    from simplicial_complex import SimplexBuilder
    from feature_extractor import ProteinFeatureExtractor
    from model import ProteinAffinityPredictor, ProteinInteractionModel
    from cache import Cache
    
    interface_cutoff = 8.0
    simplex_thresholds = [2.0, 2.5, 3.0, 3.5, 4.0]
    
    interface_detector = InterfaceDetector(interface_cutoff=interface_cutoff)
    simplex_builder = SimplexBuilder(distance_thresholds=simplex_thresholds)
    
    feature_extractor = ProteinFeatureExtractor(
        input_dim_0=20,
        input_dim_1=16,
        n_layers=3,
        distance_thresholds=simplex_thresholds
    ).to(device)
    
    esm2_model = None
    try:
        from esm2_feature import ESM2ProteinRepresentationModule
        
        original_stdout = sys.stdout
        try:
            sys.stdout = open(os.devnull, 'w')
            esm2_model = ESM2ProteinRepresentationModule(
                esm_model_name="facebook/esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device
            ).to(device)
        finally:
            sys.stdout.close()
            sys.stdout = original_stdout
    except Exception as e:
        pass
    
    original_stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, 'w')
        predictor = ProteinAffinityPredictor(
            feature_extractor=feature_extractor,
            esm2_model=esm2_model,
            hidden_dims=[512, 256],
            dropout_rate=0.2
        ).to(device)
    finally:
        sys.stdout.close()
        sys.stdout = original_stdout
    
    feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
    predictor.load_state_dict(checkpoint['predictor_state_dict'])
    
    cache = Cache(cache_dir=cache_dir, readonly=True)
    
    model = ProteinInteractionModel(
        interface_detector=interface_detector,
        simplex_builder=simplex_builder,
        feature_extractor=feature_extractor,
        predictor=predictor,
        esm2_feature_extractor=esm2_model,
        interface_cache=cache
    )
    
    model.feature_extractor.eval()
    model.predictor.eval()
    
    model_info = {
        'epoch': checkpoint.get('epoch', 'Unknown'),
        'best_val_correlation': checkpoint.get('metrics', {}).get('correlation', 'Unknown'),
        'architecture': '1232D->512->256->1',
        'topology_dim': '720D',
        'esm2_dim': '512D',
        'has_esm2': esm2_model is not None
    }
    
    return model, model_info

def parse_chains(chain_str):
    """Parse chain string"""
    if pd.isna(chain_str) or chain_str == '':
        return []
    chains = []
    for group in chain_str.split('_'):
        chains.extend([c.strip() for c in group.split(',') if c.strip()])
    return chains

def calculate_metrics(predictions, targets):
    """Calculate evaluation metrics"""
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    valid_mask = ~(np.isnan(predictions) | np.isnan(targets))
    predictions = predictions[valid_mask]
    targets = targets[valid_mask]
    
    if len(predictions) == 0:
        return {
            'correlation': 0.0, 'mse': float('inf'), 'mae': float('inf'), 
            'r2': -float('inf'), 'n_samples': 0
        }
    
    correlation, _ = pearsonr(predictions, targets)
    mse = mean_squared_error(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    
    return {
        'correlation': correlation,
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'n_samples': len(predictions)
    }

def evaluate_test_set(model, test_df, pdb_dir, device, cache, dataset_name="Test"):
    """Evaluate on test set - load directly from cache"""
    model.feature_extractor.eval()
    model.predictor.eval()
    
    predictions = []
    targets = []
    successful = 0
    failed = 0
    
    with torch.no_grad():
        for idx, row in test_df.iterrows():
            try:
                pdb_file = os.path.join(pdb_dir, row['pdb_path'].lstrip('./'))
                
                if not os.path.exists(pdb_file):
                    failed += 1
                    continue
                
                ligand_chains = parse_chains(row['ligand'])
                receptor_chains = parse_chains(row['receptor'])
                
                if not ligand_chains or not receptor_chains:
                    failed += 1
                    continue
                
                # Load topology from cache
                topo_data = cache.get_topology(
                    pdb_file,
                    ligand_chains,
                    receptor_chains,
                    thresholds=[2.0, 2.5, 3.0, 3.5, 4.0]
                )
                
                # Load ESM2 features from cache
                esm2_features = cache.get_esm2_features(
                    pdb_file,
                    ligand_chains,
                    receptor_chains,
                    patch_size=128
                )
                
                if not topo_data or esm2_features is None:
                    failed += 1
                    continue
                
                # Convert topology to torch tensors
                topo_torch = {}
                for key, value in topo_data.items():
                    if isinstance(value, dict):
                        topo_torch[key] = {}
                        for k, v in value.items():
                            if isinstance(v, np.ndarray):
                                topo_torch[key][k] = torch.tensor(v, dtype=torch.float32, device=device)
                            else:
                                topo_torch[key][k] = v
                    elif isinstance(value, np.ndarray):
                        topo_torch[key] = torch.tensor(value, dtype=torch.float32, device=device)
                    else:
                        topo_torch[key] = value
                
                # Convert ESM2 features to torch
                if isinstance(esm2_features, np.ndarray):
                    esm2_torch = torch.tensor(esm2_features, dtype=torch.float32, device=device)
                elif isinstance(esm2_features, torch.Tensor):
                    esm2_torch = esm2_features.to(device)
                else:
                    failed += 1
                    continue
                
                # Get embeddings
                topo_embedding = model.feature_extractor(topo_torch)
                esm2_embedding = model.esm2_feature_extractor(esm2_torch)
                
                # Ensure same dimensions
                if topo_embedding.dim() != esm2_embedding.dim():
                    if topo_embedding.dim() == 1 and esm2_embedding.dim() == 2:
                        esm2_embedding = esm2_embedding.squeeze(0)
                    elif topo_embedding.dim() == 2 and esm2_embedding.dim() == 1:
                        esm2_embedding = esm2_embedding.unsqueeze(0)
                
                # Combine and predict
                combined = torch.cat([topo_embedding, esm2_embedding], dim=-1)
                pred_dG = model.predictor.predictor(combined)
                
                if pred_dG.dim() > 1:
                    pred_dG = pred_dG.squeeze()
                if pred_dG.dim() == 0:
                    pred_dG = pred_dG.unsqueeze(0)
                
                predictions.append(pred_dG.item())
                targets.append(row['dG'])
                successful += 1
                    
            except Exception as e:
                failed += 1
                continue
    
    print(f"{dataset_name}: Success={successful}, Failed={failed}, Rate={successful/(successful+failed)*100:.1f}%")
    
    return predictions, targets, successful, failed


def save_dual_test_results(predictions1, targets1, predictions2, targets2,
                          test_df1, test_df2, metrics1, metrics2, combined_metrics,
                          output_dir, model_info=None):
    """Save dual test results"""
    summary = {
        'test1_performance': {
            'correlation': metrics1['correlation'],
            'mse': metrics1['mse'],
            'mae': metrics1['mae'],
            'r2': metrics1['r2'],
            'n_samples': metrics1['n_samples']
        },
        'test2_performance': {
            'correlation': metrics2['correlation'],
            'mse': metrics2['mse'],
            'mae': metrics2['mae'],
            'r2': metrics2['r2'],
            'n_samples': metrics2['n_samples']
        },
        'combined_performance': {
            'correlation': combined_metrics['correlation'],
            'mse': combined_metrics['mse'],
            'mae': combined_metrics['mae'],
            'r2': combined_metrics['r2'],
            'n_samples': combined_metrics['n_samples']
        },
        'dataset_info': {
            'test1_total_samples': len(test_df1),
            'test1_successful_predictions': len(predictions1),
            'test1_success_rate': len(predictions1) / len(test_df1),
            'test2_total_samples': len(test_df2),
            'test2_successful_predictions': len(predictions2),
            'test2_success_rate': len(predictions2) / len(test_df2),
            'combined_total_samples': len(test_df1) + len(test_df2),
            'combined_successful_predictions': len(predictions1) + len(predictions2),
            'combined_success_rate': (len(predictions1) + len(predictions2)) / (len(test_df1) + len(test_df2))
        }
    }
    
    if model_info:
        summary['model_info'] = model_info
    
    summary_file = os.path.join(output_dir, 'dual_test_results_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Test1 results
    test1_results = []
    pred_idx = 0
    for idx, row in test_df1.iterrows():
        result_row = {
            'pdb_id': row['pdb'],
            'experimental_dG': row['dG'],
            'subgroup': row.get('Subgroup', 'Unknown')
        }
        
        if pred_idx < len(predictions1):
            result_row['predicted_dG'] = predictions1[pred_idx]
            result_row['error'] = predictions1[pred_idx] - row['dG']
            result_row['abs_error'] = abs(predictions1[pred_idx] - row['dG'])
            pred_idx += 1
        else:
            result_row['predicted_dG'] = np.nan
            result_row['error'] = np.nan
            result_row['abs_error'] = np.nan
        
        test1_results.append(result_row)
    
    test1_df = pd.DataFrame(test1_results)
    test1_file = os.path.join(output_dir, 'test1_results.csv')
    test1_df.to_csv(test1_file, index=False)
    
    # Test2 results
    test2_results = []
    pred_idx = 0
    for idx, row in test_df2.iterrows():
        result_row = {
            'pdb_id': row['pdb'],
            'experimental_dG': row['dG'],
            'subgroup': row.get('Subgroup', 'Unknown')
        }
        
        if pred_idx < len(predictions2):
            result_row['predicted_dG'] = predictions2[pred_idx]
            result_row['error'] = predictions2[pred_idx] - row['dG']
            result_row['abs_error'] = abs(predictions2[pred_idx] - row['dG'])
            pred_idx += 1
        else:
            result_row['predicted_dG'] = np.nan
            result_row['error'] = np.nan
            result_row['abs_error'] = np.nan
        
        test2_results.append(result_row)
    
    test2_df = pd.DataFrame(test2_results)
    test2_file = os.path.join(output_dir, 'test2_results.csv')
    test2_df.to_csv(test2_file, index=False)
    
    return test1_file, test2_file, summary_file

def main():

    parser = argparse.ArgumentParser(description='Dual Test Set Evaluation (Cache-Accelerated)')
    
    parser.add_argument('--model_path', 
                        default=os.path.join(PROJECT_ROOT, 'hyperparam_search_45', 'exp_034', 'best_model.pt'),
                        help='Path to trained model checkpoint')
    parser.add_argument('--test1_data',
                        default=os.path.join(PROJECT_ROOT, 'data_splits', 'test1.csv'),
                        help='Path to test1.csv')
    parser.add_argument('--test2_data',
                        default=os.path.join(PROJECT_ROOT, 'data_splits', 'test2.csv'),
                        help='Path to test2.csv')
    parser.add_argument('--pdb_dir',
                        default=PROJECT_ROOT,
                        help='Base directory for PDB files')
    parser.add_argument('--output_dir',
                        default=os.path.join(PROJECT_ROOT, 'test_evaluation'),
                        help='Output directory for results')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU usage')
    parser.add_argument('--cache_dir',
                        default=os.path.join(PROJECT_ROOT, 'feature'),
                        help='Cache directory')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("DUAL TEST SET EVALUATION (CACHE-ACCELERATED)")
    print("=" * 80)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda:3' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Device: {device}")
    
    try:
        # Load test datasets
        test_df1 = pd.read_csv(args.test1_data)
        test_df2 = pd.read_csv(args.test2_data)
        print(f"Test1: {len(test_df1)} samples, Test2: {len(test_df2)} samples")
        
        # Load trained model
        model, model_info = load_trained_model(args.model_path, device, args.cache_dir)
        
        # Initialize cache
        from cache import Cache
        cache = Cache(cache_dir=args.cache_dir, readonly=True)
        
        # Evaluate Test1
        predictions1, targets1, successful1, failed1 = evaluate_test_set(
            model, test_df1, args.pdb_dir, device, cache, "Test1"
        )
        
        # Evaluate Test2
        predictions2, targets2, successful2, failed2 = evaluate_test_set(
            model, test_df2, args.pdb_dir, device, cache, "Test2"
        )
        
        if len(predictions1) == 0 and len(predictions2) == 0:
            print("No successful predictions!")
            return 1
        
        # Calculate metrics
        metrics1 = calculate_metrics(predictions1, targets1)
        metrics2 = calculate_metrics(predictions2, targets2)
        
        combined_predictions = np.concatenate([predictions1, predictions2])
        combined_targets = np.concatenate([targets1, targets2])
        combined_metrics = calculate_metrics(combined_predictions, combined_targets)
        
        print(f"\n{'=' * 80}")
        print("PERFORMANCE SUMMARY")
        print(f"{'=' * 80}")
        print(f"Test1: r={metrics1['correlation']:.4f}, MSE={metrics1['mse']:.4f}, n={metrics1['n_samples']}")
        print(f"Test2: r={metrics2['correlation']:.4f}, MSE={metrics2['mse']:.4f}, n={metrics2['n_samples']}")
        print(f"Combined: r={combined_metrics['correlation']:.4f}, MSE={combined_metrics['mse']:.4f}, n={combined_metrics['n_samples']}")
        print(f"{'=' * 80}")
        
        # Save results
        test1_file, test2_file, summary_file = save_dual_test_results(
            predictions1, targets1, predictions2, targets2,
            test_df1, test_df2, metrics1, metrics2, combined_metrics,
            args.output_dir, model_info
        )
        
        print("EVALUATION COMPLETED")
        
        return 0
        
    except Exception as e:
        print(f"Evaluation failed: {str(e)}")
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())