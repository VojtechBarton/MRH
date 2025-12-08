import pandas as pd
import numpy as np
import logging
import config

#
# MZML_DATA_PROCESSING
#
def mzml_data_processing(mzml_file):
    """
    Process mzML file and extract spectra data.
    
    Args:
        mzml_file (str): Path to the mzML file
        
    Returns:
        pd.DataFrame: DataFrame containing spectra with columns 
                     ['index', 'ms_level', 'rt', 'mz', 'intensity']
    """
    import pymzml
    
    logger = logging.getLogger(__name__)
    logger.info(f"Reading mzML file: {mzml_file}")
    
    try:
        run = pymzml.run.Reader(mzml_file)
        spectrum_count = run.get_spectrum_count()
        logger.info(f"Found {spectrum_count} spectra in file")
        
        # Pre-allocate lists for better performance
        data_lists = {
            "index": [],
            "ms_level": [],
            "rt": [],
            "mz": [],
            "intensity": []
        }
        
        for i in range(spectrum_count):
            spc = run.next()
            if i % 100 == 0:  # Log progress every 100 spectra
                logger.debug(f"Processing spectrum {i+1}/{spectrum_count}")
            
            # Get spectrum data
            mz_array = spc.mz
            intensity_array = spc.i
            rt = spc.scan_time_in_minutes() / 60  # Convert to hours
            ms_level = spc.ms_level
            spectrum_index = spc.index
            
            # Extend lists with spectrum data
            n_peaks = len(mz_array)
            data_lists["index"].extend([spectrum_index] * n_peaks)
            data_lists["ms_level"].extend([ms_level] * n_peaks)
            data_lists["rt"].extend([rt] * n_peaks)
            data_lists["mz"].extend(mz_array)
            data_lists["intensity"].extend(intensity_array)
        
        # Create DataFrame from lists (much faster than appending)
        spectra = pd.DataFrame(data_lists)
        logger.info(f"Created DataFrame with {len(spectra)} data points")
        
        return spectra
        
    except Exception as e:
        logger.error(f"Error processing mzML file: {str(e)}")
        raise


#
# ZERO_INTENSITY_REMOVAL
#
def zero_intensity_removal(spectra: pd.DataFrame,
                           in_situ=True) -> pd.DataFrame:
    """Remove zero intensity points from spectra to process.

    Args:
        spectra: A Pandas DataFrame with columns 'rt', 'mz' and 'intensity'
        in_situ (bool): Should filtering happen in provided DataFrame,
            or should a new DataFrame be created?

    Returns:
        pd.DataFrame: DataFrame with zero intensity points removed
    """
    logger = logging.getLogger(__name__)
    
    initial_count = len(spectra)
    logger.debug(f"Initial data points: {initial_count}")
    
    if in_situ:
        # Filter in place for memory efficiency
        mask = spectra['intensity'] != 0
        filtered_spectra = spectra[mask].reset_index(drop=True)
    else:
        # Create a copy
        mask = spectra['intensity'] != 0
        filtered_spectra = spectra[mask].copy().reset_index(drop=True)
    
    final_count = len(filtered_spectra)
    removed_count = initial_count - final_count
    logger.info(f"Removed {removed_count} zero-intensity points ({removed_count/initial_count*100:.1f}%)")
    
    return filtered_spectra


#
# NOISE_FILTERING_SIMPLE
#
def noise_filtering_simple(spectra: pd.DataFrame,
                           noise_model='constant_quantile',
                           in_situ=True,
                           **kwargs) -> pd.DataFrame:
    """Implement various simple strategies for noise filtering.

    Args:
        spectra: A Pandas DataFrame with columns 'rt', 'mz' and 'intensity'
        noise_model: Noise filtering strategy
            'constant_quantile': noise level is the 'q' quantile of intensity values
            'constant': noise level is fixed to 'threshold'
        in_situ (bool): Should filtering happen in provided DataFrame,
            or should a new DataFrame be created?
        **kwargs: Variable arguments:
            q: float (0,1) for quantile estimation of noise
            threshold: float, fixed noise level

    Returns:
        pd.DataFrame: DataFrame with noise removed

    Raises:
        ValueError: If noise_model is unknown or required parameters missing

    Example:
        noise_filtering_simple(S, noise_model='constant', threshold=1.0)
        noise_filtering_simple(S, noise_model='constant_quantile', q=0.2)
    """
    logger = logging.getLogger(__name__)
    
    # Validate inputs
    if spectra.empty:
        logger.warning("Empty spectra DataFrame provided")
        return spectra.copy() if not in_situ else spectra
        
    noise_model = noise_model.lower()
    valid_models = ['constant', 'constant_quantile']
    if noise_model not in valid_models:
        raise ValueError(f'Unknown noise model: {noise_model}. Valid options: {valid_models}')

    initial_count = len(spectra)
    logger.debug(f"Initial data points for noise filtering: {initial_count}")

    if in_situ:
        X = spectra
    else:
        X = spectra.copy()

    if noise_model == 'constant':
        if 'threshold' not in kwargs:
            raise ValueError("Parameter 'threshold' is required for 'constant' noise model")
        
        threshold = kwargs['threshold']
        if not isinstance(threshold, (int, float)) or threshold < 0:
            raise ValueError("Threshold must be a non-negative number")
            
        logger.info(f"Applying constant noise filtering with threshold: {threshold}")
        mask = X['intensity'] > threshold
        X_filtered = X[mask].reset_index(drop=True)

    elif noise_model == 'constant_quantile':
        if 'q' not in kwargs:
            raise ValueError("Parameter 'q' is required for 'constant_quantile' noise model")
        
        q = kwargs['q']
        if not isinstance(q, (int, float)) or not (0 <= q <= 1):
            raise ValueError("Quantile 'q' must be a number between 0 and 1")
            
        threshold = X['intensity'].quantile(q=q)
        logger.info(f"Applying quantile noise filtering (q={q}), threshold: {threshold:.4f}")
        mask = X['intensity'] > threshold
        X_filtered = X[mask].reset_index(drop=True)
    
    final_count = len(X_filtered)
    removed_count = initial_count - final_count
    logger.info(f"Noise filtering removed {removed_count} points ({removed_count/initial_count*100:.1f}%)")
    
    return X_filtered