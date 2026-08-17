import numpy as np

class DRLExecutionEngine:
    def __init__(self, min_lot_size: float = 0.05, max_cardinality: int = 5):
        self.min_lot_size = min_lot_size
        self.max_cardinality = max_cardinality

    def apply_execution_policy(self, raw_weights: np.ndarray) -> np.ndarray:
        """
        Enforces lot-size thresholding and cardinality constraints on optimal portfolio weights.
        """
        # 1. Apply minimum lot-size mask (eliminate negligible allocations)
        cleaned = np.where(raw_weights < self.min_lot_size, 0.0, raw_weights)
        
        # 2. Enforce Cardinality Constraint (keep top K assets)
        if np.count_nonzero(cleaned) > self.max_cardinality:
            top_indices = np.argsort(cleaned)[-self.max_cardinality:]
            mask = np.zeros_like(cleaned, dtype=bool)
            mask[top_indices] = True
            cleaned[~mask] = 0.0
            
        # 3. Renormalize weights to sum to 1.0
        total_weight = np.sum(cleaned)
        if total_weight > 0:
            return cleaned / total_weight
        else:
            # Fallback to equal weighting if all weights cleared
            n = len(raw_weights)
            return np.ones(n) / n