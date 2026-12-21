from __future__ import annotations
import numpy as np

def probability_to_risk_score(probability):
    """Convert default probability in [0,1] to integer score in [0,100]."""
    values=np.asarray(probability,dtype=float)
    if np.any(~np.isfinite(values)) or np.any((values<0)|(values>1)):
        raise ValueError("Default probabilities must be finite values between 0 and 1.")
    scores=np.rint(values*100).astype(int)
    return int(scores) if scores.ndim==0 else scores

def risk_band(score):
    """Provisional descriptive bands; validate against policy/loss before use."""
    s=int(score)
    if not 0 <= s <= 100: raise ValueError("Risk score must be between 0 and 100.")
    if s <= 33: return "Low"
    if s <= 66: return "Medium"
    return "High"
