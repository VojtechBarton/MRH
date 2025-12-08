"""
Configuration file for MRH (Multiresolution Hierarchical) Peak Detection Pipeline.

This module contains all configurable parameters for the mass spectrometry
data processing pipeline.
"""
import os
from typing import List, Tuple

# ==============================================================================
# PREPROCESSING PARAMETERS
# ==============================================================================

# Noise filtering parameters
NOISE_MODEL = 'constant_quantile'  # Options: 'constant', 'constant_quantile'
NOISE_QUANTILE = 0.2  # For constant_quantile model (0.0 - 1.0)
NOISE_THRESHOLD = 1000.0  # For constant model (absolute intensity value)

# ==============================================================================
# DECOMPOSITION PARAMETERS (Multiresolution Tree)
# ==============================================================================

# Resolution levels for m/z dimension (powers of 10)
# Higher values = finer resolution
RES_MZ: List[int] = [0, 2, 4]

# Resolution levels for retention time dimension (powers of 10)  
# Currently all zeros - may need adjustment based on data
RES_RT: List[int] = [0, 0, 0]

# Minimum gap between regions at each level (in grid units)
# Smaller values = more sensitive to small features
MIN_GAP: List[int] = [1, 2, 8]

# Validation
assert len(RES_MZ) == len(RES_RT) == len(MIN_GAP), \
    "RES_MZ, RES_RT, and MIN_GAP must have the same length"

# ==============================================================================
# PEAK PICKING PARAMETERS  
# ==============================================================================

# Target level for peak extraction (index into resolution arrays)
PEAK_LEVEL = 2
assert 0 <= PEAK_LEVEL < len(RES_MZ), f"PEAK_LEVEL must be between 0 and {len(RES_MZ)-1}"

# Derived parameters for convenience
MZ_RESOLUTION = RES_MZ[PEAK_LEVEL]
RT_RESOLUTION = RES_RT[PEAK_LEVEL]

# ==============================================================================
# SCORING PARAMETERS
# ==============================================================================

# Tolerance for peak quality scoring (mz_tolerance, rt_tolerance)
# Used to define neighborhood around peak for quality assessment
SCORE_TOLERANCE: Tuple[float, float] = (0.001, 5.0)  # (m/z units, RT units)

# Minimum peak area (number of data points) for valid ROI
MIN_ROI_SIZE = 50

# ==============================================================================
# OUTPUT PARAMETERS
# ==============================================================================

# Output directory (None = current working directory)
OUTPUT_DIR = None

# Output file names
TREE_FILENAME = 'MRH_tree.pkl'  # Fixed extension
PEAKS_FILENAME = 'MRH_peaks.csv'

# Derived output paths
def get_output_path(filename: str) -> str:
    """Get full output path for a filename."""
    if OUTPUT_DIR:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        return os.path.join(OUTPUT_DIR, filename)
    return filename

# ==============================================================================
# PERFORMANCE PARAMETERS
# ==============================================================================

# Maximum number of CPU cores to use for parallel processing
MAX_CORES = 10

# Memory management
CHUNK_SIZE = 10000  # For processing large datasets in chunks

# ==============================================================================
# LOGGING PARAMETERS  
# ==============================================================================

LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR
LOG_FILE = 'mrh_processing.log'

# ==============================================================================
# BACKWARDS COMPATIBILITY (deprecated - use constants above)
# ==============================================================================

# Legacy names for backwards compatibility
noise_model = NOISE_MODEL
noise_q = NOISE_QUANTILE
res_mz = RES_MZ
res_rt = RES_RT
min_gap = MIN_GAP
lv = PEAK_LEVEL
mz_lv = MZ_RESOLUTION
rt_lv = RT_RESOLUTION
d = SCORE_TOLERANCE
tree_name = get_output_path(TREE_FILENAME)
peaks_name = get_output_path(PEAKS_FILENAME)
