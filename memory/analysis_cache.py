"""
Analysis cache for the EDA agent.
"""

import hashlib
import pandas as pd
from typing import Any, Optional

class AnalysisCache:
    """
    Caches analysis results to avoid recomputation.
    """
    
    def __init__(self):
        """
        Initialize the analysis cache.
        """
        self.cache = {}
    
    def generate_dataset_hash(self, df: pd.DataFrame) -> str:
        """
        Generate a hash for a dataset to use as a cache key.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            str: Dataset hash
        """
        # Create a hash based on dataset shape and column names
        hash_input = f"{df.shape}_{list(df.columns)}_{df.dtypes.to_string()}"
        return hashlib.md5(hash_input.encode()).hexdigest()
    
    def cache_result(self, dataset_hash: str, analysis_key: str, result: Any):
        """
        Cache an analysis result.
        
        Args:
            dataset_hash (str): Dataset hash
            analysis_key (str): Key identifying the analysis
            result (Any): Analysis result
        """
        if dataset_hash not in self.cache:
            self.cache[dataset_hash] = {}
        self.cache[dataset_hash][analysis_key] = result
    
    def get_cached_result(self, dataset_hash: str, analysis_key: str) -> Optional[Any]:
        """
        Retrieve a cached analysis result.
        
        Args:
            dataset_hash (str): Dataset hash
            analysis_key (str): Key identifying the analysis
            
        Returns:
            Optional[Any]: Cached result or None if not found
        """
        if dataset_hash in self.cache and analysis_key in self.cache[dataset_hash]:
            return self.cache[dataset_hash][analysis_key]
        return None

# Global instance
analysis_cache = AnalysisCache()