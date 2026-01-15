import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tqdm import trange


class SpatialMetrics:
    def __init__(self,
                 coordinates_test: pd.DataFrame,
                 labels_test: pd.DataFrame,
                 aligned_features_test: pd.DataFrame,
                 output_dir: Path,
                 degree=4,
                 rep_time=1000,
                 seed=0,
                 compute_metrics=True,
                 use_clustering=True,
                 clustering_method='leiden'):
        """
        Initialize SpatialMetrics class.
        
        Parameters
        ----------
        coordinates_test : pd.DataFrame
            Spatial coordinates for test data
        labels_test : pd.DataFrame
            Labels for test data
        aligned_features_test : pd.DataFrame
            Aligned features for test data
        output_dir : Path
            Directory to save the metrics results
        degree : int, optional
            Number of neighbors for spatial entropy calculation, by default 4
        rep_time : int, optional
            Number of repetitions for spatial coherence score, by default 1000
        seed : int, optional
            Random seed for reproducibility, by default 0
        compute_metrics : bool, optional
            Whether to compute metrics, by default True
        use_clustering : bool, optional
            Whether to replace labels with clustering results, by default False
        clustering_method : str, optional
            Clustering method to use ('leiden'), by default 'leiden'
        """
        self.coordinates_test = coordinates_test
        # Handle NaN values in labels - convert to string "nan" to avoid mixed type errors
        labels_clean = labels_test.fillna("nan").astype(str)
        self.labels_test = labels_clean.values
        self.aligned_features_test = aligned_features_test
        self.output_dir = output_dir
        self.degree = degree
        self.rep_time = rep_time
        self.seed = seed
        self.compute_metrics = compute_metrics
        self.use_clustering = use_clustering
        self.clustering_method = clustering_method
        self.metrics = {}

        # Clustering functionality implemented - use use_clustering=True to replace labels with clustering results
        if self.use_clustering:
            self._perform_clustering()

    def _perform_clustering(self):
        """
        Perform clustering to replace labels_test with clustering results.
        Maintains the same number of clusters as the original labels.
        """
        print(f"Performing {self.clustering_method} clustering...")

        # Create AnnData object from features
        adata = ad.AnnData(X=self.aligned_features_test.values)
        adata.obs_names = self.aligned_features_test.index

        # Get target number of clusters from original labels
        n_clusters = len(np.unique(self.labels_test))
        print(f"Target number of clusters: {n_clusters}")

        if self.clustering_method == 'leiden':
            self._leiden_clustering(adata, n_clusters)
        else:
            raise ValueError(f"Unsupported clustering method: {self.clustering_method}. Use 'leiden'")

        # Replace labels with clustering results
        cluster_labels = adata.obs['leiden_clusters'].values
        self.labels_test = cluster_labels
        print("Replaced labels with leiden clustering results")

    def _leiden_clustering(self, adata, n_clusters):
        """
        Perform Leiden clustering with automatic resolution tuning.
        """
        # Compute neighbors
        sc.pp.neighbors(adata, n_neighbors=15, random_state=self.seed)

        # Search for resolution that gives target number of clusters
        resolution = self._search_resolution(adata, n_clusters, method='leiden')

        # Perform clustering
        sc.tl.leiden(adata, resolution=resolution, random_state=self.seed, key_added='leiden_clusters')

        # Ensure we have the right number of clusters
        actual_clusters = len(adata.obs['leiden_clusters'].unique())
        print(f"Leiden clustering: {actual_clusters} clusters (target: {n_clusters})")



    def _search_resolution(self, adata, n_clusters, method='leiden', start=0.09, end=3.0, tolerance=0.01):
        """
        Binary search for resolution parameter that gives target number of clusters.
        """
        print("Binary searching for resolution parameter...")

        def get_cluster_count(resolution):
            """Helper function to get cluster count for a given resolution."""
            if method == 'leiden':
                sc.tl.leiden(adata, resolution=resolution, random_state=self.seed, flavor="igraph",key_added='temp_leiden')
                return len(adata.obs['temp_leiden'].unique())
            else:
                sc.tl.louvain(adata, resolution=resolution, random_state=self.seed, key_added='temp_louvain')
                return len(adata.obs['temp_louvain'].unique())

        # Binary search
        left, right = start, end
        best_res = end
        best_diff = float('inf')

        while right - left > tolerance:
            mid = (left + right) / 2
            cluster_count = get_cluster_count(mid)
            print(f"Resolution: {mid:.4f} → {cluster_count} clusters (target: {n_clusters})")

            if cluster_count == n_clusters:
                print(f"Found exact resolution: {mid}")
                return mid

            # Track the closest match
            diff = abs(cluster_count - n_clusters)
            if diff < best_diff:
                best_diff = diff
                best_res = mid

            # Adjust search range
            if cluster_count < n_clusters:
                left = mid
            else:
                right = mid

        print(f"Found closest resolution: {best_res} (clusters: {get_cluster_count(best_res)})")
        return best_res

    def _get_spatial_entropy(self, C, C_sum):
        """Calculate spatial entropy from confusion matrix"""
        H = 0
        for i in range(len(C)):
            for j in range(len(C)):
                z = C[i, j]
                if z != 0:
                    H += -(z / C_sum) * np.log(z / C_sum)
        return H

    def spatial_entropy(self, k_neighbors, labels, degree=4):
        """
        Calculates spatial entropy of graph
        """
        S = np.broadcast_to(labels[:, None], (len(labels), degree))
        N = labels[k_neighbors]
        cluster_names = np.unique(labels)
        cluster_nums = len(cluster_names)
        C = np.zeros((cluster_nums, cluster_nums))
        for i in range(cluster_nums):
            for j in range(cluster_nums):
                C[i, j] = np.sum((S==cluster_names[i]) & (N==cluster_names[j]))
        C_sum = C.sum()

        return self._get_spatial_entropy(C, C_sum)

    def spatial_coherence_score(self, coords, labels):
        """
        Calculate spatial coherence score (SCS)
        
        Returns
        -------
        float
            SCS score
        """
        neigh = NearestNeighbors(n_neighbors=self.degree, metric='euclidean').fit(coords)
        k_neighbors = neigh.kneighbors(n_neighbors=self.degree, return_distance=False)
        true_entropy = self.spatial_entropy(k_neighbors, labels, degree=self.degree)
        entropies = []
        rng = np.random.default_rng(self.seed)
        shuffled_labels = labels.copy()
        for _ in trange(self.rep_time):
            rng.shuffle(shuffled_labels)
            entropies.append(self.spatial_entropy(k_neighbors, shuffled_labels, degree=self.degree))

        scs_score = (true_entropy - np.mean(entropies)) / np.std(entropies)
        return scs_score

    def chaos_score(self, coords, labels):
        """
        Calculate the CHAOS score for spatial coordinates and labels.
        
        Returns
        -------
        float
            CHAOS score
        """
        X = StandardScaler().fit_transform(coords)
        cluster_labels = np.unique(labels)

        dist_val = 0.
        count = 0

        for k in cluster_labels:
            cluster_coords = X[labels == k, :]

            if len(cluster_coords) <= 2:
                continue
            else:
                count += len(cluster_coords)

            nbrs = NearestNeighbors(n_neighbors=1).fit(cluster_coords)
            distances, _ = nbrs.kneighbors()

            dist_val = dist_val + np.sum(distances)

        return dist_val / count if count > 0 else 0.0

    def pas_score(self, coords, labels, k=6):
        """
        Calculate the PAS score for spatial coordinates and labels.
        
        Parameters
        ----------
        k : int, optional
            Number of nearest neighbors to consider, by default 6
            
        Returns
        -------
        float
            PAS score
        """
        nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
        indices = nbrs.kneighbors(return_distance=False)

        return ((labels.reshape(-1, 1) != labels[indices]).sum(1) > k / 2).mean()

    def asw_score(self, coords, labels):
        """
        Calculate the Spatial ASW (Average Silhouette Width) score.
        
        Returns
        -------
        float
            ASW score
        """
        # Check if we have at least 2 unique labels
        unique_labels = len(set(labels))
        if unique_labels < 2:
            # Return 0 when there's only one cluster (no meaningful silhouette score)
            return 0.0

        d = squareform(pdist(coords))
        return silhouette_score(X=d, labels=labels, metric='precomputed')

    def morans_i(self, coords, features, k_neighbors=6):
        """
        Calculate Moran's I spatial autocorrelation statistic for vector-valued features.
        
        Moran's I measures spatial autocorrelation of the aligned features using vector operations.
        Values range from -1 to +1:
        - +1: Perfect positive spatial autocorrelation (clustering)
        - 0: No spatial autocorrelation (random distribution)
        - -1: Perfect negative spatial autocorrelation (dispersion)
        
        Parameters
        ----------
        k_neighbors : int, optional
            Number of nearest neighbors to consider, by default 6
            
        Returns
        -------
        float
            Moran's I statistic
        """
        # Use aligned features for Moran's I calculation
        features = features.values  # Shape: (n_samples, n_features)

        # Calculate spatial weights matrix using k-nearest neighbors
        nbrs = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(coords)
        distances, indices = nbrs.kneighbors()

        # Remove self-connections (first neighbor is the point itself)
        indices = indices[:, 1:]
        distances = distances[:, 1:]

        # Create spatial weights matrix using inverse square distance
        n = len(features)
        W = np.zeros((n, n))
        for i in range(n):
            for j_idx, dist in zip(indices[i], distances[i]):
                if dist > 0:  # Avoid division by zero
                    W[i, j_idx] = 1.0 / (dist ** 2)

        # Calculate mean vector across all samples
        x_mean = np.mean(features, axis=0)  # Shape: (n_features,)

        # Center the features
        x_centered = features - x_mean  # Shape: (n_samples, n_features)

        # Calculate numerator: sum(W_ij * dot(x_centered[i], x_centered[j]))
        numerator = 0
        for i in range(n):
            for j in range(n):
                # Dot product between centered feature vectors
                dot_product = np.dot(x_centered[i], x_centered[j])
                numerator += W[i, j] * dot_product

        # Calculate denominator: sum(dot(x_centered[i], x_centered[i]))
        denominator = 0
        for i in range(n):
            # Dot product of vector with itself (squared norm)
            denominator += np.dot(x_centered[i], x_centered[i])

        # Calculate Moran's I
        if denominator != 0:
            moran_i = (n / (2 * np.sum(W))) * (numerator / denominator)
        else:
            moran_i = 0.0

        return moran_i

    def get_clustering_results(self):
        """
        Get the clustering results that replaced the original labels.
        
        Returns
        -------
        numpy.ndarray
            Clustering labels if clustering was performed, otherwise original labels
        """
        if self.use_clustering:
            return self.labels_test
        else:
            print("No clustering performed. Returning original labels.")
            return self.labels_test

    def run(self):
        """
        Run all spatial metrics computations per sample and save averaged results as JSON.
        
        If use_clustering=True, metrics will be computed on clustering results instead of original labels.
        
        Returns
        -------
        dict
            Dictionary containing all computed metrics averaged across samples
        """
        if not self.compute_metrics:
            return self.metrics

        # Get unique sample IDs from test data
        sample_ids_test = set()
        for i, idx in enumerate(self.coordinates_test.index):
            sample_id = idx.split(".")[0]
            sample_ids_test.add(sample_id)

        # Initialize lists to store metrics per sample
        scs_scores = []
        chaos_scores = []
        pas_scores = []
        asw_scores = []
        morans_i_scores = []

        print(f"Computing spatial metrics for {len(sample_ids_test)} samples...")

        # Compute metrics for each sample
        for sample_id in sample_ids_test:
            # Filter data for this sample
            test_mask = [idx.split(".")[0] == sample_id for idx in self.coordinates_test.index]

            # Get sample-specific data
            coords_test_sample = self.coordinates_test.iloc[test_mask]
            labels_test_sample = self.labels_test[test_mask]
            features_test_sample = self.aligned_features_test.iloc[test_mask]

            # Skip if sample has too few spots
            if len(coords_test_sample) < 10:  # Minimum spots needed for meaningful spatial analysis
                print(f"Skipping sample {sample_id}: only {len(coords_test_sample)} spots")
                continue

            # Compute SCS for this sample
            scs_score = self.spatial_coherence_score(coords_test_sample, labels_test_sample)
            scs_scores.append(scs_score)

            # Compute CHAOS score for this sample
            chaos_score = self.chaos_score(coords_test_sample, labels_test_sample)
            chaos_scores.append(chaos_score)

            # Compute PAS score for this sample
            pas_score = self.pas_score(coords_test_sample, labels_test_sample)
            pas_scores.append(pas_score)

            # Compute ASW score for this sample
            asw_score = self.asw_score(coords_test_sample, labels_test_sample)
            asw_scores.append(asw_score)

            # Compute Moran's I for this sample
            morans_i = self.morans_i(coords_test_sample, features_test_sample)
            morans_i_scores.append(morans_i)



        # Average metrics across all samples
        self.metrics['spatial_coherence_score'] = float(np.mean(scs_scores)) if scs_scores else np.nan
        self.metrics['chaos_score'] = float(np.mean(chaos_scores)) if chaos_scores else np.nan
        self.metrics['pas_score'] = float(np.mean(pas_scores)) if pas_scores else np.nan
        self.metrics['asw_score'] = float(np.mean(asw_scores)) if asw_scores else np.nan
        self.metrics['morans_i'] = float(np.mean(morans_i_scores)) if morans_i_scores else np.nan


        # Save metrics to JSON file
        try:
            with open(self.output_dir / 'spatial_metrics.json', 'w') as f:
                json.dump(self.metrics, f, indent=2)
        except Exception as e:
            print(f"Error saving metrics to JSON: {e}")

        return self.metrics
