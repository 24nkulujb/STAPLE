import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import json
import argparse
import traceback
from tqdm import tqdm
from scipy import stats
import warnings
import io
import contextlib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_optimizer(model, learning_rate, weight_decay):
    added_param_ids = set()
    param_groups = []
    
    params_with_decay = []
    for name, param in model.predictor.named_parameters():
        if param.requires_grad and 'norm' not in name.lower() and 'bn' not in name.lower():
            param_id = id(param)
            if param_id not in added_param_ids:
                params_with_decay.append(param)
                added_param_ids.add(param_id)
    
    if params_with_decay:
        param_groups.append({
            'params': params_with_decay,
            'weight_decay': weight_decay
        })
    
    params_no_decay = []
    for name, param in model.predictor.named_parameters():
        if param.requires_grad and ('norm' in name.lower() or 'bn' in name.lower()):
            param_id = id(param)
            if param_id not in added_param_ids:
                params_no_decay.append(param)
                added_param_ids.add(param_id)
    
    if params_no_decay:
        param_groups.append({
            'params': params_no_decay,
            'weight_decay': 0.0
        })
    
    total_params = sum(p.numel() for p in model.predictor.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    print(f"Parameter groups: {len(param_groups)}")
    
    optimizer = optim.Adam(param_groups, lr=learning_rate)
    return optimizer


def parse_chains(chain_str):
    if pd.isna(chain_str) or chain_str == '':
        return []
    chains = []
    for group in chain_str.split('_'):
        chains.extend([c.strip() for c in group.split(',') if c.strip()])
    return chains


def prepare_batch(df, batch_indices, pdb_dir):
    batch = []
    for idx in batch_indices:
        row = df.iloc[idx]
        pdb_file = os.path.join(pdb_dir, row['pdb_path'].lstrip('./'))
        ligand_chains = parse_chains(row['ligand'])
        receptor_chains = parse_chains(row['receptor'])
        
        if os.path.exists(pdb_file) and ligand_chains and receptor_chains:
            batch.append({
                'pdb_file': pdb_file,
                'ligand_chains': ligand_chains,
                'receptor_chains': receptor_chains,
                'dG': float(row['dG']),
                'pdb_id': row['pdb']
            })
    return batch


def process_batch(model, batch, device, cache, is_training=True):
    """Process batch using cached features"""
    if not batch:
        return None, None
    
    predictions = []
    targets = []
    
    for sample in batch:
        try:
            # Load topology from cache
            topo_data = cache.get_topology(
                sample['pdb_file'],
                sample['ligand_chains'],
                sample['receptor_chains'],
                thresholds=[2.0, 2.5, 3.0, 3.5, 4.0]
            )
            
            # Load ESM2 features from cache
            esm2_features = cache.get_esm2_features(
                sample['pdb_file'],
                sample['ligand_chains'],
                sample['receptor_chains'],
                patch_size=128
            )
            
            # Skip if either is missing
            if not topo_data or esm2_features is None:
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
            
            predictions.append(pred_dG)
            
            target_dG = torch.tensor(sample['dG'], dtype=torch.float32, device=device)
            if target_dG.dim() == 0:
                target_dG = target_dG.unsqueeze(0)
            
            targets.append(target_dG)
            
        except Exception as e:
            continue
    
    if predictions:
        pred_tensor = torch.cat(predictions, dim=0)
        target_tensor = torch.cat(targets, dim=0)
        return pred_tensor, target_tensor
    
    return None, None


def train_epoch(model, train_df, pdb_dir, batch_size, optimizer, criterion, device, epoch, cache):
    model.feature_extractor.train()
    model.predictor.train()
    
    indices = np.random.permutation(len(train_df))
    batch_indices = [indices[i:i+batch_size] for i in range(0, len(indices), batch_size)]
    
    total_loss = 0
    successful_batches = 0
    all_predictions = []
    all_targets = []
    
    pbar = tqdm(batch_indices, desc=f"Train Epoch {epoch+1}")
    
    for batch_idx_pos, batch_idx in enumerate(pbar):
        try:
            batch = prepare_batch(train_df, batch_idx, pdb_dir)
            if not batch:
                continue
            
            batch_predictions, batch_targets = process_batch(model, batch, device, cache, is_training=True)
            
            if batch_predictions is not None and batch_targets is not None:
                optimizer.zero_grad()
                
                loss = criterion(batch_predictions, batch_targets)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.feature_extractor.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                total_loss += loss.item()
                successful_batches += 1
                
                all_predictions.extend(batch_predictions.detach().cpu().numpy())
                all_targets.extend(batch_targets.detach().cpu().numpy())
                
        except Exception as e:
            continue
        
        if successful_batches > 0:
            avg_loss = total_loss / successful_batches
            correlation = 0.0
            if len(all_predictions) > 1:
                try:
                    correlation, _ = stats.pearsonr(all_predictions, all_targets)
                    if np.isnan(correlation):
                        correlation = 0.0
                except:
                    correlation = 0.0
            
            pbar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'Corr': f'{correlation:.3f}',
                'Success': f'{successful_batches}/{batch_idx_pos + 1}'
            })
    
    pbar.close()
    
    avg_loss = total_loss / max(1, successful_batches)
    correlation = 0.0
    if len(all_predictions) > 1:
        try:
            correlation, _ = stats.pearsonr(all_predictions, all_targets)
            if np.isnan(correlation):
                correlation = 0.0
        except:
            correlation = 0.0
    
    return {
        'loss': avg_loss,
        'correlation': correlation,
        'successful_batches': successful_batches,
        'total_batches': len(batch_indices)  
    }


def validate(model, val_df, pdb_dir, batch_size, criterion, device, cache, dataset_name="Validation"):
    model.feature_extractor.eval()
    model.predictor.eval()
    
    indices = np.arange(len(val_df))
    batch_indices = [indices[i:i+batch_size] for i in range(0, len(indices), batch_size)]
    
    total_loss = 0
    successful_batches = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_idx in tqdm(batch_indices, desc=f"{dataset_name}"):
            try:
                batch = prepare_batch(val_df, batch_idx, pdb_dir)
                if not batch:
                    continue
                
                batch_predictions, batch_targets = process_batch(model, batch, device, cache, is_training=False)
                
                if batch_predictions is not None and batch_targets is not None:
                    loss = criterion(batch_predictions, batch_targets)
                    
                    total_loss += loss.item()
                    successful_batches += 1
                    
                    all_predictions.extend(batch_predictions.cpu().numpy())
                    all_targets.extend(batch_targets.cpu().numpy())
                    
            except Exception as e:
                continue
    
    avg_loss = total_loss / max(1, successful_batches)
    
    correlation = r2 = mae = 0.0
    if len(all_predictions) > 1:
        try:
            correlation, _ = stats.pearsonr(all_predictions, all_targets)
            if np.isnan(correlation):
                correlation = 0.0
            
            from sklearn.metrics import r2_score
            r2 = r2_score(all_targets, all_predictions)
            
            errors = np.array(all_predictions) - np.array(all_targets)
            mae = np.mean(np.abs(errors))
            
        except:
            correlation = r2 = mae = 0.0
    
    return {
        'loss': avg_loss,
        'correlation': correlation,
        'mae': mae,
        'r2': r2,
        'successful_batches': successful_batches,
        'total_batches': len(batch_indices)
    }


def convert_numpy_to_python(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_to_python(item) for item in obj)
    elif isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    elif isinstance(obj, np.ndarray) and obj.ndim == 0:
        return obj.item()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def save_model_pytorch26_compatible(model, filepath, epoch, metrics, config, optimizer=None, history=None):
    save_data = {
        'epoch': int(epoch),
        'feature_extractor_state_dict': model.feature_extractor.state_dict(),
        'predictor_state_dict': model.predictor.state_dict(),
        'metrics': convert_numpy_to_python(metrics),
        'model_config': convert_numpy_to_python(config),
        'pytorch_version': torch.__version__,
        'save_format': 'pytorch_2.6_compatible',
        'numpy_converted': True
    }
    
    if optimizer is not None:
        save_data['optimizer_state_dict'] = optimizer.state_dict()
    
    if history is not None:
        save_data.update(convert_numpy_to_python(history))
    
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            torch.save(save_data, filepath)
    except Exception as e:
        raise


def initialize_model(device, cache_dir, dropout_rate=0.2):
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
        distance_thresholds=tuple(simplex_thresholds)
    ).to(device)
    
    esm2_model = None
    try:
        from esm2_feature import ESM2ProteinRepresentationModule
        
        with contextlib.redirect_stdout(io.StringIO()):
            esm2_model = ESM2ProteinRepresentationModule(
                esm_model_name="facebook/esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device
            ).to(device)
        
    except Exception as e:
        esm2_model = None
    
    # Initialize predictor with 2-layer MLP
    with contextlib.redirect_stdout(io.StringIO()):
        predictor = ProteinAffinityPredictor(
            feature_extractor=feature_extractor,
            hidden_dims=[512, 256],
            esm2_model=esm2_model,
            dropout_rate=dropout_rate
        ).to(device)
    
    cache = Cache(cache_dir=cache_dir, readonly=True)
    
    model = ProteinInteractionModel(
        interface_detector=interface_detector,
        simplex_builder=simplex_builder,
        feature_extractor=feature_extractor,
        predictor=predictor,
        esm2_feature_extractor=esm2_model,
        interface_cache=cache
    )
    
    return model


def load_split_data(data_splits_dir):
    train_file = os.path.join(data_splits_dir, 'train.csv')
    val_file = os.path.join(data_splits_dir, 'val.csv')
    
    for file_path, name in [(train_file, 'train'), (val_file, 'validation')]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"{name.capitalize()} file not found: {file_path}")
    
    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)
    
    print(f"Loaded: Train={len(train_df)}, Val={len(val_df)}")
    
    return train_df, val_df


def create_training_plots(train_history, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-white')
    sns.set_palette("husl")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    ax1 = axes[0]  
    epochs = range(1, len(train_history['train_losses']) + 1)
    ax1.plot(epochs, train_history['train_losses'], 'b-', label='Training', linewidth=2)
    ax1.plot(epochs, train_history['val_losses'], 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Training and Validation MSE Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(epochs, train_history['train_corrs'], 'b-', label='Training', linewidth=2)
    ax2.plot(epochs, train_history['val_corrs'], 'r-', label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Correlation')
    ax2.set_title('Training and Validation Correlation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'training_curves.pdf'), bbox_inches='tight')
    plt.close()


def train_model(args):
    device = torch.device('cuda:3')
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    
    try:
        torch.cuda.set_device(3)
    except Exception as e:
        raise RuntimeError(f"cuda:3 not available: {str(e)}")
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    train_df, val_df = load_split_data(args.data_splits_dir)
    
    # Initialize cache
    from cache import Cache
    cache = Cache(cache_dir=args.cache_dir, readonly=True)
    
    model = initialize_model(device, args.cache_dir, args.dropout_rate)
    
    optimizer = setup_optimizer(
        model, 
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.7, patience=5, min_lr=1e-6
    )
    criterion = nn.MSELoss()
    
    print(f"Training config: batch_size={args.batch_size}, lr={args.learning_rate}, wd={args.weight_decay}")
    print(f"Loss function: MSE | Early stopping criterion: Validation MSE Loss")
    
    best_val_loss = float('inf')
    best_epoch = 0
    patience = 15
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    train_corrs = []
    val_corrs = []
    
    start_time = time.time()
    
    print(f"\nStarting training for {args.epochs} epochs (early stop patience={patience})...")
    print("=" * 80)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 60)
        
        train_metrics = train_epoch(
            model, train_df, args.pdb_dir, args.batch_size, 
            optimizer, criterion, device, epoch, cache
        )
        
        val_metrics = validate(
            model, val_df, args.pdb_dir, args.batch_size, 
            criterion, device, cache, "Validation"
        )
        
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_metrics['loss'])
        new_lr = optimizer.param_groups[0]['lr']
        
        train_losses.append(train_metrics['loss'])
        val_losses.append(val_metrics['loss'])
        train_corrs.append(train_metrics['correlation'])
        val_corrs.append(val_metrics['correlation'])
        
        print(f"\nResults:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Corr: {train_metrics['correlation']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Corr: {val_metrics['correlation']:.4f}, MAE: {val_metrics['mae']:.4f}")
        print(f"  LR: {current_lr:.2e}")
        
        if new_lr != current_lr:
            print(f"  LR reduced to: {new_lr:.2e}")
        
        improved = False
        
        # Check if validation loss improved
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_epoch = epoch
            patience_counter = 0
            improved = True
            
            print(f"  NEW BEST val MSE loss: {best_val_loss:.4f}")
            
            model_path = os.path.join(args.output_dir, 'best_model.pt')
            save_model_pytorch26_compatible(
                model, model_path, epoch,
                {'val_loss': best_val_loss, 'val_corr': val_metrics['correlation']},
                {'dropout': args.dropout_rate, 'lr': args.learning_rate, 'wd': args.weight_decay},
                optimizer=optimizer
            )
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses, 
        'train_corrs': train_corrs,
        'val_corrs': val_corrs,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        'training_time': training_time,
        'final_epoch': epoch + 1
    }
    
    results = {
        'dataset_info': {
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'total_samples': len(train_df) + len(val_df)
        },
        'training_results': {
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'training_time_minutes': training_time / 60,
            'total_epochs': epoch + 1
        },
        'model_config': {
            'architecture': '1232D->512->256->1',
            'topology_dim': '720D',
            'esm2_dim': '512D',
            'activation': 'ReLU',
            'normalization': 'BatchNorm1d',
            'dropout': args.dropout_rate,
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'batch_size': args.batch_size,
            'interface_cutoff': 8.0,
            'distance_thresholds': [2.0, 2.5, 3.0, 3.5, 4.0],
            'mlp_layers': 2,
            'loss_function': 'MSE',
            'early_stopping_criterion': 'Validation MSE Loss'
        }
    }
    
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(convert_numpy_to_python(history), f, indent=2)
    
    with open(os.path.join(args.output_dir, 'training_results.json'), 'w') as f:
        json.dump(convert_numpy_to_python(results), f, indent=2)
    
    create_training_plots(history, args.output_dir)
    
    print(f"\n{'=' * 80}")
    print("TRAINING COMPLETED")
    print(f"{'=' * 80}")
    print(f"Time: {training_time/60:.2f} minutes")
    print(f"Best Epoch: {best_epoch + 1}, Val MSE Loss: {best_val_loss:.4f}")
    print(f"{'=' * 80}\n")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Train Protein-Protein Affinity Prediction Model')
    
    parser.add_argument('--data-splits-dir', default=os.path.join(PROJECT_ROOT, 'data_splits'))
    parser.add_argument('--pdb-dir', default=PROJECT_ROOT)
    parser.add_argument('--cache-dir', default=os.path.join(PROJECT_ROOT, 'feature'))
    parser.add_argument('--output-dir', default=os.path.join(PROJECT_ROOT, 'training_results'))
    
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--dropout-rate', type=float, default=0.2)
    
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'=' * 80}")
    print("TRAINING CONFIG")
    print(f"{'=' * 80}")
    print(f"  batch_size={args.batch_size}, lr={args.learning_rate}, wd={args.weight_decay}")
    print(f"  dropout={args.dropout_rate}, epochs={args.epochs}, seed={args.seed}")
    print(f"  device=cuda:3, output_dir={args.output_dir}")
    print(f"  MLP architecture: 2-layer (512->256->1)")
    print(f"  Loss: MSE | Early stopping: Validation MSE Loss")
    print(f"{'=' * 80}\n")
    
    try:
        results = train_model(args)
        return 0
    except Exception as e:
        print(f"\nTraining failed: {str(e)}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())