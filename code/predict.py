import os
import sys
import argparse
import traceback
import pandas as pd
import numpy as np
import torch
import warnings
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_trained_model(model_path, device, cache_dir):
    """Load trained model"""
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
    }

    return model, model_info


def parse_chains(chain_str):
    """Parse chain string like 'A,B' or 'A_B'"""
    if pd.isna(chain_str) or chain_str == '':
        return []
    chains = []
    for group in chain_str.split('_'):
        chains.extend([c.strip() for c in group.split(',') if c.strip()])
    return chains


def predict(model, df, pdb_dir, device, cache):
    """Run predictions on all entries in dataframe"""
    model.feature_extractor.eval()
    model.predictor.eval()

    results = []

    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Predicting"):
            pdb_id = row['pdb']
            result = {
                'pdb': pdb_id,
                'ligand': row['ligand'],
                'receptor': row['receptor'],
                'predicted_dG': np.nan,
                'status': 'failed'
            }

            try:
                pdb_file = os.path.join(pdb_dir, row['pdb_path'].lstrip('./'))

                if not os.path.exists(pdb_file):
                    result['status'] = f'pdb_not_found: {pdb_file}'
                    results.append(result)
                    continue

                ligand_chains = parse_chains(row['ligand'])
                receptor_chains = parse_chains(row['receptor'])

                if not ligand_chains or not receptor_chains:
                    result['status'] = 'invalid_chains'
                    results.append(result)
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

                if not topo_data:
                    result['status'] = 'no_topology_cache'
                    results.append(result)
                    continue

                if esm2_features is None:
                    result['status'] = 'no_esm2_cache'
                    results.append(result)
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
                    result['status'] = 'invalid_esm2_format'
                    results.append(result)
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

                result['predicted_dG'] = round(pred_dG.item(), 4)
                result['status'] = 'success'

            except Exception as e:
                result['status'] = f'error: {str(e)}'

            results.append(result)

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description='Protein Binding Affinity Prediction')

    parser.add_argument('--csv', required=True,
                        help='Input CSV file (columns: pdb, pdb_path, ligand, receptor)')
    parser.add_argument('--model_path', required=True,
                        help='Path to best_model.pt')
    parser.add_argument('--pdb_dir', required=True,
                        help='Base directory containing PDB files')
    parser.add_argument('--cache_dir', required=True,
                        help='Cache directory (feature)')
    parser.add_argument('--output', default=None,
                        help='Output CSV path (default: predictions.csv in pdb_dir)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU usage')

    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(args.pdb_dir, 'predictions.csv')

    print("=" * 70)
    print("PROTEIN BINDING AFFINITY PREDICTION")
    print("=" * 70)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Device: {device}")

    try:
        # Load CSV
        df = pd.read_csv(args.csv)
        print(f"Loaded {len(df)} entries from CSV")

        # Check required columns
        required_cols = ['pdb', 'pdb_path', 'ligand', 'receptor']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            print(f"Missing required columns: {missing}")
            return 1

        # Load model
        model, model_info = load_trained_model(args.model_path, device, args.cache_dir)

        # Initialize cache
        from cache import Cache
        cache = Cache(cache_dir=args.cache_dir, readonly=True)

        # Run predictions
        results_df = predict(model, df, args.pdb_dir, device, cache)

        # Save results
        results_df.to_csv(args.output, index=False)

        # Print summary
        total = len(results_df)
        success = (results_df['status'] == 'success').sum()
        failed = total - success

        print(f"\n{'=' * 70}")
        print("PREDICTION SUMMARY")
        print(f"{'=' * 70}")
        print(f"  Total: {total}, Success: {success}, Failed: {failed}, Rate: {success / total * 100:.1f}%")

        if success > 0:
            preds = results_df.loc[results_df['status'] == 'success', 'predicted_dG']
            print(f"  dG range: [{preds.min():.2f}, {preds.max():.2f}], mean: {preds.mean():.2f}")

        # Print failed details
        if failed > 0:
            failed_df = results_df[results_df['status'] != 'success']
            for _, row in failed_df.iterrows():
                print(f"  FAILED {row['pdb']}: {row['status']}")

        print(f"\nResults saved to: {args.output}")
        print(f"{'=' * 70}")

        return 0

    except Exception as e:
        print(f"Prediction failed: {str(e)}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

# python predict.py --csv ../PDB/predict.csv --model_path ../model/best_model.pt --pdb_dir ../PDB --cache_dir ../feature