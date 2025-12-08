import logging
import pandas as pd
import numpy as np
import scipy.interpolate as sinterp
import scipy.ndimage as ndi
import cv2

import config
from decomposition import *
from skimage.segmentation import watershed


#
# PEAK PICKING PART
#
def interpolate_grid(Z, method='linear') -> np.ndarray:
    """Return interpolated image for watershed segmentation.

    Args:
        Z: Array from summary function of Gridder class
        method: Interpolation method ('linear', 'nearest', 'cubic')

    Returns:
        np.ndarray: Interpolated grid (image) of data
        
    Raises:
        ValueError: If input array is invalid
    """
    if Z is None or Z.size == 0:
        raise ValueError("Input array Z cannot be empty or None")
        
    indices = np.where(Z > 0)
    if len(indices[0]) == 0:
        # Return original array if no positive values found
        return Z
        
    val = Z[indices]
    
    try:
        grid = sinterp.griddata(indices,
                                val,
                                np.indices(Z.shape).T,
                                method=method,
                                fill_value=0)
        
        result = grid.T
        # Ensure no NaN values
        if np.any(np.isnan(result)):
            result = np.nan_to_num(result, nan=0.0)
            
        return result
        
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning(f"Interpolation failed with method '{method}': {str(e)}. Returning original array.")
        return Z


def watershed_v1(Z):
    """Apply watershed segmentation to find peaks in 2D data.

    Args:
        Z: 2D numpy array representing intensity image

    Returns:
        tuple: (labels, peaks, lab_ind) where:
            - labels: labeled regions from watershed
            - peaks: list of peak coordinates (row, col)
            - lab_ind: list of label indices
            
    Raises:
        ValueError: If input array is invalid
    """
    logger = logging.getLogger(__name__)
    
    if Z is None or Z.size == 0:
        raise ValueError("Input array Z cannot be empty or None")
        
    if len(Z.shape) != 2:
        raise ValueError("Input array Z must be 2-dimensional")
    
    try:
        mask = (Z > 0).astype(np.uint8)
        distance = Z
        local_maxi = morph.h_maxima(distance, 5000000)
        markers = ndi.label(local_maxi)[0]
        labels = watershed(-distance, markers, mask=mask)

        peaks = []
        lab_ind = []

        for i in np.unique(labels):
            if i != 0:  # Skip background label
                mask0 = labels == i
                peaks_ind = np.unravel_index(np.argmax(Z * mask0, axis=None), Z.shape)
                peaks.append((peaks_ind[0], peaks_ind[1]))
                lab_ind.append(i)
        
        logger.debug(f"Watershed found {len(peaks)} peaks")
        return labels, peaks, lab_ind
        
    except Exception as e:
        logger.error(f"Error in watershed_v1: {str(e)}")
        raise


def score(x0, roi, d=config.d):
    """Calculate quality score for a peak based on local neighborhood.
    
    Args:
        x0: Peak data point (Series or dict with 'mz', 'rt', 'intensity')
        roi: Region of interest DataFrame with columns 'mz', 'rt', 'intensity'
        d: Tuple of (mz_tolerance, rt_tolerance) for neighborhood definition
        
    Returns:
        float: Quality score between 0 and 1
        
    Raises:
        ValueError: If inputs are invalid
    """
    logger = logging.getLogger(__name__)
    
    try:
        # Validate inputs
        if roi.empty:
            logger.warning("Empty ROI provided to score function")
            return 0.0
            
        required_cols = ['mz', 'rt', 'intensity']
        if not all(col in roi.columns for col in required_cols):
            raise ValueError(f"ROI must contain columns: {required_cols}")
        
        # Get peak properties
        if hasattr(x0, 'get'):  # dict-like
            peak_mz = x0.get('mz', 0)
            peak_rt = x0.get('rt', 0)
            peak_intensity = x0.get('intensity', 0)
        else:  # Series-like
            peak_mz = x0['mz']
            peak_rt = x0['rt'] 
            peak_intensity = x0['intensity']
        
        if peak_intensity <= 0:
            logger.warning("Peak has non-positive intensity")
            return 0.0
        
        # Find points with similar intensity (within 90% of peak)
        intensity_threshold = peak_intensity * 0.9
        N0 = roi[roi['intensity'] > intensity_threshold]
        
        if len(N0) == 0:
            return 0.0
        
        # Find points within spatial neighborhood
        mz_tolerance, rt_tolerance = d
        N1 = N0[
            (N0['mz'] > (peak_mz - mz_tolerance)) & 
            (N0['mz'] < (peak_mz + mz_tolerance)) &
            (N0['rt'] > (peak_rt - rt_tolerance)) & 
            (N0['rt'] < (peak_rt + rt_tolerance))
        ]
        
        # Calculate quality score
        Q = len(N1) / len(N0) if len(N0) > 0 else 0.0
        # Alternative: Q = N1['intensity'].sum() / N0['intensity'].sum()
        
        logger.debug(f"Peak score: {Q:.3f} ({len(N1)}/{len(N0)} points in neighborhood)")
        return Q
        
    except Exception as e:
        logger.error(f"Error calculating peak score: {str(e)}")
        return 0.0


def watershed_v2(X, mz_lv, rt_lv):
    """Apply watershed segmentation to extract peaks from mass spectrometry data.
    
    Args:
        X: DataFrame with columns 'mz', 'rt', 'intensity'
        mz_lv: m/z resolution level (power of 10)
        rt_lv: retention time resolution level (power of 10)
        
    Returns:
        tuple: (csv, csv_raw, peaks, peaksQ) containing peak information
    """
    logger = logging.getLogger(__name__)
    
    if X.empty:
        logger.warning("Empty input data for watershed_v2")
        empty_df = pd.DataFrame(columns=['mz', 'rt', 'intensity'])
        return empty_df, empty_df, [], []
    
    try:
        peaks = []
        peaksQ = []
        X0 = X.copy()
        
        grid = Gridder(mz_lv, rt_lv, X['mz'].min(), X['rt'].min(), X['mz'].max(), X['rt'].max())
        img = grid.summary(X, aggregator='max')
        
        # Initialize result DataFrames
        csv_data = []
        csv_raw_data = []

        # img2 = ndi.filters.median_filter(img, size=2, mode='constant')
        img2 = img

        if np.count_nonzero(img2) > 50:
            img3 = interpolate_grid(img2, 'linear')
            img4 = cv2.blur(img3, (5, 5), borderType=0)
            # img4[img3 == 0] = 0

            labels, peaks, lab_ind = watershed_v1(img4)

            for p, i in zip(peaks, lab_ind):
                a = p[0]
                b = p[1]
                
                # Build data for CSV
                csv_data.append({
                    'mz': grid.mz_grid[a] * (10**(-mz_lv)),
                    'rt': grid.rt_grid[b] * (10**(-rt_lv)), 
                    'intensity': img3[a, b]
                })

            # Create DataFrame from collected data
            csv = pd.DataFrame(csv_data) if csv_data else pd.DataFrame(columns=['mz', 'rt', 'intensity'])

            if csv.empty:
                # Fallback: use maximum intensity point
                ind = X['intensity'].idxmax()
                csv = pd.DataFrame({
                    'mz': [X.loc[ind, 'mz']],
                    'rt': [X.loc[ind, 'rt']], 
                    'intensity': [X.loc[ind, 'intensity']]
                })

            # Process each peak to find closest raw data point
            for _, row in csv.iterrows():
                d = np.sqrt(((X0['rt'] - row['rt'])**2) + ((X0['mz'] - row['mz'])**2))
                closest_idx = d.idxmin()
                csv_raw_data.append(X0.loc[closest_idx].to_dict())
                
                # Calculate score for this peak
                closest_row = X0.loc[closest_idx]
                peaksQ.append(score(closest_row, X0))

            csv_raw = pd.DataFrame(csv_raw_data) if csv_raw_data else pd.DataFrame(columns=['mz', 'rt', 'intensity'])
            
        else:
            # Not enough non-zero points
            csv = pd.DataFrame(columns=['mz', 'rt', 'intensity'])
            csv_raw = pd.DataFrame(columns=['mz', 'rt', 'intensity'])

        logger.debug(f"Watershed_v2 found {len(csv)} peaks")
        return csv, csv_raw, peaks, peaksQ
        
    except Exception as e:
        logger.error(f"Error in watershed_v2: {str(e)}")
        raise


def peak_picker_worker(Tree, mz, rt, lv, k=0, csv=None, csv_raw=None, peaks=None, peaksq=None):
    """Recursively extract peaks from tree nodes at specified level.
    
    Args:
        Tree: Node object from decomposition tree
        mz: List of m/z resolution levels
        rt: List of retention time resolution levels  
        lv: Target level for peak extraction
        k: Current recursion depth
        csv: Accumulated peak coordinates (created if None)
        csv_raw: Accumulated raw peak data (created if None)
        peaks: Accumulated peak lists (created if None)
        peaksq: Accumulated peak quality scores (created if None)
        
    Returns:
        tuple: (csv, csv_raw, peaks, peaksq) containing all extracted peak data
    """
    logger = logging.getLogger(__name__)
    
    # Initialize mutable defaults safely
    if csv is None:
        csv = pd.DataFrame(columns=['mz', 'rt', 'intensity'])
    if csv_raw is None:
        csv_raw = pd.DataFrame(columns=['mz', 'rt', 'intensity'])
    if peaks is None:
        peaks = []
    if peaksq is None:
        peaksq = []

    try:
        for n in Tree.childs:
            if lv == k:
                # We're at the target level - extract peaks
                X = n.get_data(aggregate=True, residual=True)
                if not X.empty:
                    csv0, csv_raw0, peaks0, peaksq0 = watershed_v2(X, mz[lv], rt[lv])
                    
                    # Concatenate results instead of using deprecated append
                    if not csv0.empty:
                        csv = pd.concat([csv, csv0], ignore_index=True)
                    if not csv_raw0.empty:
                        csv_raw = pd.concat([csv_raw, csv_raw0], ignore_index=True)
                    
                    peaks.extend(peaks0)
                    peaksq.extend(peaksq0)
                    
                    logger.debug(f"Node {n.name}: Found {len(csv0)} peaks at level {lv}")
            else:
                # Recurse deeper
                csv0, csv_raw0, peaks0, peaksq0 = peak_picker_worker(
                    n, mz, rt, lv, k+1, 
                    pd.DataFrame(columns=['mz', 'rt', 'intensity']),
                    pd.DataFrame(columns=['mz', 'rt', 'intensity']),
                    [], []
                )
                
                # Concatenate results
                if not csv0.empty:
                    csv = pd.concat([csv, csv0], ignore_index=True)
                if not csv_raw0.empty:
                    csv_raw = pd.concat([csv_raw, csv_raw0], ignore_index=True)
                
                peaks.extend(peaks0)
                peaksq.extend(peaksq0)

        return csv, csv_raw, peaks, peaksq
        
    except Exception as e:
        logger.error(f"Error in peak_picker_worker at level {k}: {str(e)}")
        raise


def peak_picker(Tree, mz, rt, lv):
    """Extract peaks from multiresolution tree at specified level.
    
    Args:
        Tree: Root node of the decomposition tree
        mz: List of m/z resolution levels
        rt: List of retention time resolution levels
        lv: Level index for peak extraction
        
    Returns:
        pd.DataFrame: DataFrame with peak data including scores
        
    Raises:
        ValueError: If parameters are invalid
        IndexError: If lv is out of range
    """
    logger = logging.getLogger(__name__)
    
    # Validate inputs
    if Tree is None:
        raise ValueError("Tree cannot be None")
    if not isinstance(lv, int) or lv < 0:
        raise ValueError("Level (lv) must be a non-negative integer")
    if lv >= len(mz) or lv >= len(rt):
        raise IndexError(f"Level {lv} is out of range for resolution arrays")
    
    logger.info(f"Starting peak picking at level {lv} (res_mz={mz[lv]}, res_rt={rt[lv]})")
    
    try:
        csv, csv_raw, peaks, peaksq = peak_picker_worker(Tree, mz, rt, lv)
        
        # Add scores to the raw peak data
        if not csv_raw.empty and len(peaksq) == len(csv_raw):
            csv_raw = csv_raw.copy()  # Avoid modifying original
            csv_raw['score'] = peaksq
        elif not csv_raw.empty:
            logger.warning(f"Score length mismatch: {len(peaksq)} scores for {len(csv_raw)} peaks")
            # Fill with default scores if mismatch
            csv_raw = csv_raw.copy()
            csv_raw['score'] = [0.0] * len(csv_raw)
        
        logger.info(f"Peak picking completed: found {len(csv_raw)} peaks")
        return csv_raw
        
    except Exception as e:
        logger.error(f"Error in peak_picker: {str(e)}")
        raise
