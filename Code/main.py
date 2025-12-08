import sys
import pickle
import os
import argparse
import logging

import preprocessing
import decomposition
import peak_picking
import config


def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('mrh_processing.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )


def process(mzml_file):
    """
    Process an mzML file through the MRH pipeline.
    
    Args:
        mzml_file (str): Path to the mzML file to process
        
    Returns:
        bool: True if processing completed successfully, False otherwise
    """
    logger = logging.getLogger(__name__)
    
    try:
        logger.info(f"Starting processing of {mzml_file}")
        
        # Validate input file
        if not os.path.exists(mzml_file):
            logger.error(f"Input file does not exist: {mzml_file}")
            return False
            
        if not mzml_file.lower().endswith('.mzml'):
            logger.warning(f"File does not have .mzml extension: {mzml_file}")
        
        # Processing steps
        logger.info("Step 1: Processing mzML data")
        spectra = preprocessing.mzml_data_processing(mzml_file)
        
        logger.info("Step 2: Removing zero intensities")
        spectra = preprocessing.zero_intensity_removal(spectra)
        
        logger.info("Step 3: Noise filtering")
        spectra = preprocessing.noise_filtering_simple(spectra, noise_model=config.noise_model, q=config.noise_q)

        logger.info("Step 4: Creating decomposition tree")
        tree = decomposition.create_Tree(spectra, res_mz=config.res_mz, res_rt=config.res_rt, min_gap=config.min_gap)
        
        logger.info("Step 5: Peak picking")
        peaks = peak_picking.peak_picker(tree, config.res_mz, config.res_rt, config.lv)

        # Save outputs
        logger.info(f"Saving tree to {config.tree_name}")
        with open(config.tree_name, 'wb') as f:
            pickle.dump(tree, f)

        logger.info(f"Saving peaks to {config.peaks_name}")
        peaks.to_csv(config.peaks_name, index=False)
        
        logger.info("Processing completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error during processing: {str(e)}")
        return False


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='MRH Mass Spectrometry Data Processing Pipeline')
    parser.add_argument('mzml_file', help='Path to the mzML file to process')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Process the file
    success = process(args.mzml_file)
    
    if not success:
        sys.exit(1)


if __name__ == '__main__':
    main()

