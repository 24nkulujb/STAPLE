import lmdb
import pickle
import hashlib
import numpy as np
import pandas as pd
import os
import traceback
from tqdm import tqdm
import torch
import gc

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



class Cache:
    """LMDB cache for topology and ESM2 features"""
    
    CHUNK_SIZE = 512 * 1024  # 512 KB
    
    def __init__(self, cache_dir='./feature', readonly=False):
        self.cache_dir = cache_dir
        self.readonly = readonly
        
        if not readonly:
            os.makedirs(cache_dir, exist_ok=True)
        
        map_size = 500 * 1024 * 1024 * 1024  # 500GB
        
        self.env = lmdb.open(
            cache_dir,
            map_size=map_size,
            max_dbs=2,
            readonly=readonly,
            lock=False if readonly else True,
            readahead=True,
            meminit=False
        )
        
        self.topo_db = self.env.open_db(b'topology', create=not readonly)
        self.esm2_db = self.env.open_db(b'esm2', create=not readonly)
    
    def _get_key_hash(self, key):
        return hashlib.sha256(key.encode()).hexdigest()
    
    def generate_topo_key(self, pdb_file, ligand_chains, receptor_chains, thresholds):
        ligand_str = '_'.join(sorted(ligand_chains))
        receptor_str = '_'.join(sorted(receptor_chains))
        threshold_str = '_'.join([f"{t:.1f}" for t in sorted(thresholds)])
        return f"{pdb_file}|{ligand_str}|{receptor_str}|{threshold_str}"
    
    def generate_esm2_key(self, pdb_file, ligand_chains, receptor_chains, patch_size=128):
        ligand_str = '_'.join(sorted(ligand_chains))
        receptor_str = '_'.join(sorted(receptor_chains))
        return f"{pdb_file}|{ligand_str}|{receptor_str}|patch{patch_size}"
    
    def _serialize_array(self, arr):
        return pickle.dumps(arr)
    
    def _deserialize_array(self, data):
        return pickle.loads(data)
    
    def _serialize_topo_data(self, topo_data):
        """Serialize topology data"""
        serialized = {}
        for key, value in topo_data.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {'type': 'numpy.ndarray', 'data': self._serialize_array(value)}
            elif isinstance(value, dict):
                serialized[key] = self._serialize_topo_data(value)
            elif isinstance(value, set):
                serialized[key] = {'type': 'set', 'data': list(value)}
            elif isinstance(value, list) and len(value) > 0:
                if isinstance(value[0], tuple):
                    serialized[key] = {'type': 'tuple_list', 'data': value}
                elif isinstance(value[0], float):
                    serialized[key] = {'type': 'float_list', 'data': value}
                else:
                    serialized[key] = value
            else:
                serialized[key] = value
        return serialized
    
    def _deserialize_topo_data(self, serialized_data):
        """Deserialize topology data"""
        deserialized = {}
        for key, value in serialized_data.items():
            if isinstance(value, dict):
                if 'type' in value:
                    if value['type'] == 'numpy.ndarray':
                        deserialized[key] = self._deserialize_array(value['data'])
                    elif value['type'] == 'set':
                        deserialized[key] = set(value['data'])
                    elif value['type'] == 'float_list':
                        deserialized[key] = value['data']
                    elif value['type'] == 'tuple_list':
                        deserialized[key] = value['data']
                else:
                    deserialized[key] = self._deserialize_topo_data(value)
            else:
                deserialized[key] = value
        return deserialized
    
    def _split_into_chunks(self, data):
        """Split large data into chunks"""
        chunks = []
        for i in range(0, len(data), self.CHUNK_SIZE):
            chunks.append(data[i:i + self.CHUNK_SIZE])
        return chunks
    
    def _store_chunked_data(self, txn, base_key, data):
        """Store large data in chunks"""
        chunks = self._split_into_chunks(data)
        num_chunks = len(chunks)
        
        # Store metadata
        meta_key = base_key + b'_meta'
        meta_data = pickle.dumps({'num_chunks': num_chunks, 'total_size': len(data)})
        txn.put(meta_key, meta_data)
        
        # Store chunks
        for idx, chunk in enumerate(chunks):
            chunk_key = base_key + f'_chunk_{idx}'.encode()
            txn.put(chunk_key, chunk)
    
    def _load_chunked_data(self, txn, base_key):
        """Load chunked data"""
        meta_key = base_key + b'_meta'
        meta_data = txn.get(meta_key)
        if not meta_data:
            return None
        
        meta = pickle.loads(meta_data)
        num_chunks = meta['num_chunks']
        
        # Load and concatenate chunks
        chunks = []
        for idx in range(num_chunks):
            chunk_key = base_key + f'_chunk_{idx}'.encode()
            chunk = txn.get(chunk_key)
            if chunk is None:
                print(f"Warning: Missing chunk {idx}/{num_chunks} for key {base_key}")
                return None
            chunks.append(chunk)
        
        return b''.join(chunks)
    
    def cache_topology(self, pdb_file, ligand_chains, receptor_chains, topo_data, thresholds):
        """Cache topology data with chunked storage"""
        if self.readonly:
            return
        
        try:
            key = self.generate_topo_key(pdb_file, ligand_chains, receptor_chains, thresholds)
            key_hash = self._get_key_hash(key).encode()
            
            serialized_data = self._serialize_topo_data(topo_data)
            pickled_data = pickle.dumps(serialized_data)
            
            size_bytes = len(pickled_data)
            size_mb = size_bytes / (1024 * 1024)
            
            if size_mb >= 1.0:
                print(f"Topology pickle size: {size_mb:.2f} MB")
            
            num_chunks = (size_bytes + self.CHUNK_SIZE - 1) // self.CHUNK_SIZE
            if num_chunks > 1:
                print(f"   -> Will split into {num_chunks} chunks")
            
            with self.env.begin(db=self.topo_db, write=True) as txn:
                self._store_chunked_data(txn, key_hash, pickled_data)
                
        except Exception as e:
            print(f"Error caching topology: {str(e)}")
            traceback.print_exc()
    
    def cache_esm2_features(self, pdb_file, ligand_chains, receptor_chains, esm2_features, patch_size=128):
        """Cache ESM2 features"""
        if self.readonly:
            return esm2_features
        
        try:
            key = self.generate_esm2_key(pdb_file, ligand_chains, receptor_chains, patch_size)
            key_hash = self._get_key_hash(key).encode()
            serialized_data = self._serialize_array(esm2_features)
            
            with self.env.begin(db=self.esm2_db, write=True) as txn:
                if len(serialized_data) < self.CHUNK_SIZE:
                    txn.put(key_hash, serialized_data)
                else:
                    self._store_chunked_data(txn, key_hash, serialized_data)
            
            return esm2_features
        except Exception as e:
            print(f"Error caching ESM2 features: {str(e)}")
            return esm2_features
    
    def get_topology(self, pdb_file, ligand_chains, receptor_chains, thresholds=None, compute_func=None):
        """Get topology data from cache or compute"""
        try:
            if thresholds is None:
                thresholds = [2.0, 2.5, 3.0, 3.5, 4.0]
            
            key = self.generate_topo_key(pdb_file, ligand_chains, receptor_chains, thresholds)
            key_hash = self._get_key_hash(key).encode()
            
            with self.env.begin(db=self.topo_db, write=False) as txn:
                cached_data = self._load_chunked_data(txn, key_hash)
                if cached_data is not None:
                    try:
                        serializable_data = pickle.loads(cached_data)
                        topo_data = self._deserialize_topo_data(serializable_data)
                        return topo_data
                    except Exception as e:
                        print(f"Error unpickling cached topology: {e}")
            
            if compute_func is not None and not self.readonly:
                topo_data = compute_func()
                if topo_data:
                    self.cache_topology(pdb_file, ligand_chains, receptor_chains, topo_data, thresholds)
                return topo_data
            elif compute_func is not None and self.readonly:
                return compute_func()
            
            return {}
        except Exception as e:
            print(f"Error getting topology from cache: {str(e)}")
            if compute_func is not None:
                try:
                    return compute_func()
                except Exception as inner_e:
                    print(f"Error in compute function: {str(inner_e)}")
            return {}
    
    def get_esm2_features(self, pdb_file, ligand_chains, receptor_chains, patch_size=128, compute_func=None):
        """Get ESM2 features from cache or compute"""
        try:
            key = self.generate_esm2_key(pdb_file, ligand_chains, receptor_chains, patch_size)
            key_hash = self._get_key_hash(key).encode()
            
            with self.env.begin(db=self.esm2_db, write=False) as txn:
                # Try direct read
                cached_data = txn.get(key_hash)
                if cached_data is not None:
                    try:
                        esm2_features = self._deserialize_array(cached_data)
                        return esm2_features
                    except Exception as e:
                        print(f"Error deserializing ESM2 features: {e}")
                
                # Try chunked read
                cached_data = self._load_chunked_data(txn, key_hash)
                if cached_data:
                    esm2_features = self._deserialize_array(cached_data)
                    return esm2_features
            
            if compute_func is not None and not self.readonly:
                esm2_features = compute_func()
                if esm2_features is not None:
                    self.cache_esm2_features(pdb_file, ligand_chains, receptor_chains, esm2_features, patch_size)
                return esm2_features
            elif compute_func is not None and self.readonly:
                return compute_func()
            
            return None
        except Exception as e:
            print(f"Error getting ESM2 features from cache: {str(e)}")
            if compute_func is not None:
                try:
                    return compute_func()
                except Exception as inner_e:
                    print(f"Error in ESM2 compute function: {str(inner_e)}")
            return None
    
    def print_stats(self):
        """Print cache statistics"""
        topo_count = 0
        esm2_count = 0
        
        with self.env.begin(db=self.topo_db) as txn:
            cursor = txn.cursor()
            topo_count = sum(1 for _ in cursor)
        
        with self.env.begin(db=self.esm2_db) as txn:
            cursor = txn.cursor()
            esm2_count = sum(1 for _ in cursor)
        
        mode = "READONLY" if self.readonly else "WRITE"
        print(f"\n{'='*60}")
        print(f"Cache Statistics ({mode} mode):")
        print(f"{'='*60}")
        print(f"  Cache directory: {self.cache_dir}")
        print(f"  Topology entries: {topo_count}")
        print(f"  ESM2 entries: {esm2_count}")
        print(f"  Total entries: {topo_count + esm2_count}")
        print(f"{'='*60}")
    
    def estimate_cache_size(self):
        """Estimate cache size"""
        sizes = {
            'topo_size_mb': 0.0,
            'esm2_size_mb': 0.0,
            'total_size_mb': 0.0
        }
        
        try:
            data_file = os.path.join(self.cache_dir, 'data.mdb')
            if os.path.exists(data_file):
                total_size = os.path.getsize(data_file) / (1024 * 1024)
                sizes['total_size_mb'] = total_size
                
                with self.env.begin(db=self.topo_db) as txn:
                    topo_count = sum(1 for _ in txn.cursor())
                with self.env.begin(db=self.esm2_db) as txn:
                    esm2_count = sum(1 for _ in txn.cursor())
                
                total_entries = topo_count + esm2_count
                
                if total_entries > 0:
                    sizes['topo_size_mb'] = (topo_count / total_entries) * total_size
                    sizes['esm2_size_mb'] = (esm2_count / total_entries) * total_size
        except Exception as e:
            print(f"Error estimating cache size: {e}")
        
        return sizes


def get_optimal_device():
    """Get optimal device"""
    if torch.cuda.is_available():
        return torch.device('cuda:3')
    else:
        return torch.device('cpu')


def print_gpu_info(device):
    """Print GPU information"""
    print("\n" + "="*80)
    if device.type == 'cuda':
        print("GPU ACCELERATION ENABLED")
        print("="*80)
        gpu_id = device.index if device.index is not None else 0
        print(f"GPU Device: {torch.cuda.get_device_name(gpu_id)}")
        
        gpu_properties = torch.cuda.get_device_properties(gpu_id)
        total_memory = gpu_properties.total_memory / 1024**3
        print(f"GPU Memory: {total_memory:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
            reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
            print(f"Current Memory Usage:")
            print(f"   Allocated: {allocated:.2f} GB")
            print(f"   Reserved: {reserved:.2f} GB")
            print(f"   Free: {total_memory - reserved:.2f} GB")
        
        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            print(f"\nAvailable GPUs: {gpu_count}")
            for i in range(gpu_count):
                name = torch.cuda.get_device_name(i)
                mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
                status = "(Current)" if i == gpu_id else ""
                print(f"   GPU {i}: {name} ({mem:.1f} GB) {status}")
    else:
        print("CPU MODE - GPU NOT AVAILABLE")
        print("="*80)
        print("No CUDA-capable GPU detected")
        print("Running on CPU (slower performance)")
    print("="*80 + "\n")


def cleanup_gpu_memory():
    """Clean up GPU memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def monitor_gpu_memory(stage=""):
    """Monitor GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        
        if stage:
            print(f"\nGPU Memory [{stage}]:")
        else:
            print(f"\nGPU Memory:")
        print(f"   Allocated: {allocated:.2f} GB")
        print(f"   Reserved: {reserved:.2f} GB")
        print(f"   Peak Allocated: {max_allocated:.2f} GB")


def optimize_for_gpu(device):
    """Optimize settings for GPU"""
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        if torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("TF32 acceleration enabled (Ampere+ GPU detected)")


def main():
    import argparse
    
    # Check ESM2 availability
    try:
        import torch
        from esm2_feature import ESM2ProteinRepresentationModule
        esm2_available = True
    except ImportError:
        print("Warning: ESM2 not available. ESM2 features will not be cached.")
        esm2_available = False
    
    parser = argparse.ArgumentParser(description='Pre-calculate and cache topology and ESM2 features')
    parser.add_argument('--csv', default=os.path.join(PROJECT_ROOT, 'benchmark_final.csv'))
    parser.add_argument('--test1-csv', default=os.path.join(PROJECT_ROOT, 'data_splits', 'test1.csv'))
    parser.add_argument('--base-dir', default=PROJECT_ROOT)
    parser.add_argument('--cache-dir', default=os.path.join(PROJECT_ROOT, 'feature'))
    parser.add_argument('--interface-cutoff', type=float, default=8.0)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[2.0, 2.5, 3.0, 3.5, 4.0])
    parser.add_argument('--patch-size', type=int, default=128)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--skip-esm2', action='store_true')
    parser.add_argument('--readonly', action='store_true')
    args = parser.parse_args()
    
    # Device setup
    if args.device == 'auto':
        if esm2_available:
            device = get_optimal_device()
        else:
            device = torch.device('cpu')
    elif args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print_gpu_info(device)
    
    if device.type == 'cuda':
        optimize_for_gpu(device)
    
    print("="*80)
    print("SIMPLIFIED CACHE MODULE - TOPOLOGY + ESM2 ONLY")
    print("="*80)
    print(f"CSV file: {args.csv}")
    print(f"Base directory: {args.base_dir}")
    print(f"Cache directory: {args.cache_dir}")
    print(f"Interface cutoff: {args.interface_cutoff} Ãƒâ€¦")
    print(f"Distance thresholds: {args.thresholds} Ãƒâ€¦")
    print(f"Patch size: {args.patch_size}")
    print(f"Skip ESM2: {args.skip_esm2}")
    print(f"Device: {device}")
    print(f"Chunk size: {Cache.CHUNK_SIZE // 1024} KB")
    print("="*80)
    
    cache = Cache(cache_dir=args.cache_dir, readonly=args.readonly)
    
    if args.readonly:
        print("\nCache opened in readonly mode - testing access...")
        cache.print_stats()
        size_info = cache.estimate_cache_size()
        print("\nCache Size Estimates:")
        print(f"Topology cache: {size_info['topo_size_mb']:.2f} MB")
        print(f"ESM2 features cache: {size_info['esm2_size_mb']:.2f} MB")
        print(f"Total cache size: {size_info['total_size_mb']:.2f} MB")
        return
    
    from interface_detector import InterfaceDetector
    from simplicial_complex import SimplexBuilder
    
    detector = InterfaceDetector(interface_cutoff=args.interface_cutoff)
    builder = SimplexBuilder(distance_thresholds=args.thresholds)
    
    # Initialize ESM2
    esm2_extractor = None
    if esm2_available and not args.skip_esm2:
        try:
            print(f"\nInitializing ESM2 feature extractor on {device}...")
            esm2_extractor = ESM2ProteinRepresentationModule(
                esm_model_name="esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device
            ).to(device)
            print("ESM2 feature extractor initialized")
            
            if device.type == 'cuda':
                monitor_gpu_memory("After ESM2 Initialization")
        except Exception as e:
            print(f"Error initializing ESM2: {str(e)}")
            traceback.print_exc()
            esm2_extractor = None
    
    # Process benchmark_final.csv
    print(f"\n{'='*60}")
    print(f"PROCESSING BENCHMARK_FINAL.CSV")
    print(f"{'='*60}")
    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df)} entries")
    
    success_count = 0
    topo_count = 0
    esm2_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing benchmark entries"):
        try:
            pdb_id = row['pdb']
            pdb_path = os.path.join(args.base_dir, row['pdb_path'].lstrip('./'))
            
            if not os.path.exists(pdb_path):
                continue
            
            ligand_chains = [c.strip() for c in str(row['ligand']).split(',')]
            receptor_chains = [c.strip() for c in str(row['receptor']).split(',')]
            
            if not ligand_chains or not receptor_chains:
                continue
            
            interface_data = detector.detect_interface(pdb_path, ligand_chains, receptor_chains)
            
            if not interface_data:
                continue
            
            # Select patch to limit to patch_size residues
            patch_data = detector.select_patch(
                pdb_path, ligand_chains, receptor_chains,
                interface_residues=interface_data,
                patch_size=args.patch_size
            )
            
            if not patch_data:
                continue
            
            # Cache topology
            try:
                def compute_topology():
                    return builder.build_complex_from_interface(
                        pdb_path, patch_data, 
                        ligand_chains, receptor_chains
                    )
                
                topo_data = cache.get_topology(
                    pdb_path, ligand_chains, receptor_chains,
                    thresholds=args.thresholds,
                    compute_func=compute_topology
                )
                
                if topo_data:
                    topo_count += 1
                            
            except Exception as e:
                print(f"Error processing topology for {pdb_id}: {str(e)}")
                continue
            
            # Cache ESM2
            if esm2_extractor is not None and patch_data:
                try:
                    def compute_esm2_features():
                        return esm2_extractor.extract_features(
                            pdb_path, patch_data, ligand_chains, receptor_chains
                        )
                    
                    esm2_features = cache.get_esm2_features(
                        pdb_path, ligand_chains, receptor_chains,
                        patch_size=args.patch_size,
                        compute_func=compute_esm2_features
                    )
                    
                    if esm2_features is not None:
                        esm2_count += 1
                    
                    if device.type == 'cuda' and (idx + 1) % 50 == 0:
                        cleanup_gpu_memory()
                        
                except Exception as e:
                    if "CUDA out of memory" not in str(e):
                        print(f"Error extracting ESM2 for {pdb_id}: {str(e)}")
            
            success_count += 1
            
        except Exception as e:
            print(f"Error processing {pdb_id}: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print("BENCHMARK_FINAL.CSV SUMMARY")
    print("="*60)
    print(f"Successfully processed: {success_count}/{len(df)} PDBs")
    print(f"Topology features cached: {topo_count}")
    if esm2_extractor is not None:
        print(f"ESM2 features cached: {esm2_count}")
    print("="*60)
    
    # Process test1.csv
    if os.path.exists(args.test1_csv):
        print(f"\n{'='*60}")
        print(f"PROCESSING TEST1.CSV")
        print(f"{'='*60}")
        
        try:
            test1_df = pd.read_csv(args.test1_csv)
            print(f"Loaded test1.csv: {len(test1_df)} entries")
            
            test1_success = 0
            test1_topo = 0
            test1_esm2 = 0
            
            for idx, row in tqdm(test1_df.iterrows(), total=len(test1_df), desc="Processing test1 entries"):
                try:
                    pdb_id = row['pdb']
                    pdb_path = os.path.join(args.base_dir, row['pdb_path'].lstrip('./'))
                    
                    if not os.path.exists(pdb_path):
                        continue
                    
                    ligand_chains = [c.strip() for c in str(row['ligand']).split(',')]
                    receptor_chains = [c.strip() for c in str(row['receptor']).split(',')]
                    
                    if not ligand_chains or not receptor_chains:
                        continue
                    
                    interface_data = detector.detect_interface(pdb_path, ligand_chains, receptor_chains)
                    
                    if not interface_data:
                        continue
                    
                    # Select patch to limit to patch_size residues
                    patch_data = detector.select_patch(
                        pdb_path, ligand_chains, receptor_chains,
                        interface_residues=interface_data,
                        patch_size=args.patch_size
                    )
                    
                    if not patch_data:
                        continue
                    
                    # Cache topology
                    try:
                        def compute_topology():
                            return builder.build_complex_from_interface(
                                pdb_path, patch_data, 
                                ligand_chains, receptor_chains
                            )
                        
                        topo_data = cache.get_topology(
                            pdb_path, ligand_chains, receptor_chains,
                            thresholds=args.thresholds,
                            compute_func=compute_topology
                        )
                        
                        if topo_data:
                            test1_topo += 1
                                    
                    except Exception as e:
                        print(f"Error processing topology for test1 {pdb_id}: {str(e)}")
                        continue
                    
                    # Cache ESM2
                    if esm2_extractor is not None and patch_data:
                        try:
                            def compute_esm2_features():
                                return esm2_extractor.extract_features(
                                    pdb_path, patch_data, ligand_chains, receptor_chains
                                )
                            
                            esm2_features = cache.get_esm2_features(
                                pdb_path, ligand_chains, receptor_chains,
                                patch_size=args.patch_size,
                                compute_func=compute_esm2_features
                            )
                            
                            if esm2_features is not None:
                                test1_esm2 += 1
                            
                            if device.type == 'cuda' and (idx + 1) % 50 == 0:
                                cleanup_gpu_memory()
                                
                        except Exception as e:
                            if "CUDA out of memory" not in str(e):
                                print(f"Error extracting ESM2 for test1 {pdb_id}: {str(e)}")
                    
                    test1_success += 1
                    
                except Exception as e:
                    print(f"Error processing test1 {pdb_id}: {str(e)}")
                    continue
            
            print(f"\n{'='*60}")
            print("TEST1.CSV SUMMARY")
            print("="*60)
            print(f"Successfully processed: {test1_success}/{len(test1_df)} PDBs")
            print(f"Topology features cached: {test1_topo}")
            if esm2_extractor is not None:
                print(f"ESM2 features cached: {test1_esm2}")
            print("="*60)
            
            success_count += test1_success
            topo_count += test1_topo
            esm2_count += test1_esm2
            
        except Exception as e:
            print(f"Error processing test1.csv: {str(e)}")
            traceback.print_exc()
    else:
        print(f"\nWarning: test1.csv not found at {args.test1_csv}")
    
    # Final summary
    print("\n" + "="*60)
    print("OVERALL PROCESSING SUMMARY")
    print("="*60)
    print(f"Total successfully processed: {success_count} PDBs")
    print(f"Total topology features cached: {topo_count}")
    if esm2_extractor is not None:
        print(f"Total ESM2 features cached: {esm2_count}")
    print("="*60)
    
    if device.type == 'cuda':
        monitor_gpu_memory("Final")
    
    cache.print_stats()
    
    size_info = cache.estimate_cache_size()
    print("\nCache Size Estimates:")
    print(f"Topology cache: {size_info['topo_size_mb']:.2f} MB")
    print(f"ESM2 features cache: {size_info['esm2_size_mb']:.2f} MB")
    print(f"Total cache size: {size_info['total_size_mb']:.2f} MB")
    
    if device.type == 'cuda':
        cleanup_gpu_memory()
        print("\nGPU memory cleaned up")


if __name__ == "__main__":
    main()