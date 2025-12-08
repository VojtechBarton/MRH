#!/usr/bin/env python3
"""
Enhanced CLI interface for MRH Peak Detection Pipeline.

Provides comprehensive command-line options for mass spectrometry data processing
with parameter validation and configuration management.
"""

import argparse
import logging
import sys
import os
from pathlib import Path
from typing import List, Optional

import config
import main


def create_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description='MRH (Multiresolution Hierarchical) Mass Spectrometry Peak Detection Pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="""
Examples:
  %(prog)s data.mzML                           # Basic processing
  %(prog)s data.mzML --verbose                 # With detailed logging
  %(prog)s data.mzML --level 3                 # Use level 3 for peak picking
  %(prog)s data.mzML --noise-q 0.1             # Custom noise threshold
  %(prog)s data.mzML --output-dir results/     # Custom output directory
        """)
    
    # Required arguments
    parser.add_argument('mzml_file', 
                       help='Path to the mzML file to process')
    
    # Processing options
    processing = parser.add_argument_group('Processing Options')
    processing.add_argument('--level', '-l', 
                          type=int, 
                          default=config.PEAK_LEVEL,
                          help='Resolution level for peak picking (0-based index)')
    processing.add_argument('--noise-model', 
                          choices=['constant', 'constant_quantile'],
                          default=config.NOISE_MODEL,
                          help='Noise filtering model')
    processing.add_argument('--noise-q', 
                          type=float, 
                          default=config.NOISE_QUANTILE,
                          help='Noise quantile for constant_quantile model (0.0-1.0)')
    processing.add_argument('--noise-threshold',
                          type=float,
                          default=config.NOISE_THRESHOLD,
                          help='Noise threshold for constant model')
    processing.add_argument('--min-roi-size',
                          type=int,
                          default=config.MIN_ROI_SIZE,
                          help='Minimum ROI size (number of data points)')
    
    # Resolution parameters
    resolution = parser.add_argument_group('Resolution Parameters')
    resolution.add_argument('--res-mz', 
                          nargs='+', 
                          type=int,
                          default=config.RES_MZ,
                          help='M/Z resolution levels (powers of 10)')
    resolution.add_argument('--res-rt',
                          nargs='+',
                          type=int,
                          default=config.RES_RT,
                          help='Retention time resolution levels (powers of 10)')
    resolution.add_argument('--min-gap',
                          nargs='+',
                          type=int,
                          default=config.MIN_GAP,
                          help='Minimum gaps between regions at each level')
    
    # Output options
    output = parser.add_argument_group('Output Options')
    output.add_argument('--output-dir', '-o',
                       help='Output directory for results')
    output.add_argument('--tree-name',
                       default=config.TREE_FILENAME,
                       help='Output filename for tree structure')
    output.add_argument('--peaks-name',
                       default=config.PEAKS_FILENAME,
                       help='Output filename for peaks')
    output.add_argument('--save-tree', 
                       action='store_true',
                       default=True,
                       help='Save the decomposition tree')
    output.add_argument('--no-save-tree',
                       dest='save_tree',
                       action='store_false',
                       help='Do not save the decomposition tree')
    
    # Performance options
    performance = parser.add_argument_group('Performance Options')
    performance.add_argument('--max-cores',
                           type=int,
                           default=config.MAX_CORES,
                           help='Maximum number of CPU cores to use')
    performance.add_argument('--chunk-size',
                           type=int,
                           default=config.CHUNK_SIZE,
                           help='Chunk size for processing large datasets')
    
    # Logging options
    logging_group = parser.add_argument_group('Logging Options')
    logging_group.add_argument('--verbose', '-v',
                             action='store_true',
                             help='Enable verbose logging')
    logging_group.add_argument('--quiet', '-q',
                             action='store_true',
                             help='Enable quiet mode (errors only)')
    logging_group.add_argument('--log-file',
                             default=config.LOG_FILE,
                             help='Log file path')
    
    # Validation options
    validation = parser.add_argument_group('Validation Options')
    validation.add_argument('--validate-only',
                          action='store_true',
                          help='Only validate inputs without processing')
    validation.add_argument('--check-deps',
                          action='store_true',
                          help='Check for required dependencies')
    
    return parser


def validate_arguments(args: argparse.Namespace) -> bool:
    """Validate command-line arguments."""
    logger = logging.getLogger(__name__)
    
    # Check input file
    if not os.path.exists(args.mzml_file):
        logger.error(f"Input file does not exist: {args.mzml_file}")
        return False
        
    if not args.mzml_file.lower().endswith('.mzml'):
        logger.warning(f"File does not have .mzml extension: {args.mzml_file}")
    
    # Validate resolution parameters
    if len(args.res_mz) != len(args.res_rt) or len(args.res_mz) != len(args.min_gap):
        logger.error("res_mz, res_rt, and min_gap must have the same length")
        return False
    
    # Validate level
    if not (0 <= args.level < len(args.res_mz)):
        logger.error(f"Level must be between 0 and {len(args.res_mz)-1}")
        return False
    
    # Validate noise parameters
    if args.noise_model == 'constant_quantile':
        if not (0.0 <= args.noise_q <= 1.0):
            logger.error("Noise quantile must be between 0.0 and 1.0")
            return False
    elif args.noise_model == 'constant':
        if args.noise_threshold < 0:
            logger.error("Noise threshold must be non-negative")
            return False
    
    # Validate output directory
    if args.output_dir:
        try:
            os.makedirs(args.output_dir, exist_ok=True)
        except Exception as e:
            logger.error(f"Cannot create output directory: {e}")
            return False
    
    return True


def check_dependencies() -> bool:
    """Check for required dependencies."""
    missing_deps = []
    
    try:
        import pymzml
    except ImportError:
        missing_deps.append('pymzml')
        
    try:
        import skimage
    except ImportError:
        missing_deps.append('scikit-image')
        
    try:
        import cv2
    except ImportError:
        missing_deps.append('opencv-python')
        
    try:
        import scipy
    except ImportError:
        missing_deps.append('scipy')
        
    try:
        import pandas
    except ImportError:
        missing_deps.append('pandas')
        
    try:
        import numpy
    except ImportError:
        missing_deps.append('numpy')
    
    if missing_deps:
        print("Missing required dependencies:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\nInstall with: pip install " + " ".join(missing_deps))
        return False
        
    return True


def setup_logging_from_args(args: argparse.Namespace):
    """Set up logging based on command-line arguments."""
    if args.quiet:
        level = logging.ERROR
    elif args.verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO
        
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(args.log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )


def update_config_from_args(args: argparse.Namespace):
    """Update config module with command-line arguments."""
    # Update config variables
    config.NOISE_MODEL = args.noise_model
    config.NOISE_QUANTILE = args.noise_q
    config.NOISE_THRESHOLD = args.noise_threshold
    config.RES_MZ = args.res_mz
    config.RES_RT = args.res_rt
    config.MIN_GAP = args.min_gap
    config.PEAK_LEVEL = args.level
    config.MIN_ROI_SIZE = args.min_roi_size
    config.MAX_CORES = args.max_cores
    config.CHUNK_SIZE = args.chunk_size
    
    # Update output paths
    if args.output_dir:
        config.OUTPUT_DIR = args.output_dir
    
    # Update legacy variables for backwards compatibility
    config.noise_model = args.noise_model
    config.noise_q = args.noise_q
    config.res_mz = args.res_mz
    config.res_rt = args.res_rt
    config.min_gap = args.min_gap
    config.lv = args.level
    config.mz_lv = args.res_mz[args.level]
    config.rt_lv = args.res_rt[args.level]
    config.tree_name = config.get_output_path(args.tree_name)
    config.peaks_name = config.get_output_path(args.peaks_name)


def main_cli():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Set up logging first
    setup_logging_from_args(args)
    logger = logging.getLogger(__name__)
    
    # Check dependencies if requested
    if args.check_deps:
        if check_dependencies():
            print("All dependencies are available.")
            return 0
        else:
            return 1
    
    # Validate arguments
    if not validate_arguments(args):
        return 1
    
    # Check dependencies
    if not check_dependencies():
        logger.error("Missing required dependencies. Use --check-deps to see details.")
        return 1
    
    # Update configuration
    update_config_from_args(args)
    
    if args.validate_only:
        logger.info("Validation completed successfully.")
        return 0
    
    # Process the file
    logger.info(f"Starting MRH pipeline with parameters:")
    logger.info(f"  Input file: {args.mzml_file}")
    logger.info(f"  Output directory: {args.output_dir or 'current directory'}")
    logger.info(f"  Peak level: {args.level}")
    logger.info(f"  Noise model: {args.noise_model}")
    logger.info(f"  Resolution levels: MZ={args.res_mz}, RT={args.res_rt}")
    
    try:
        success = main.process(args.mzml_file)
        if success:
            logger.info("Processing completed successfully!")
            return 0
        else:
            logger.error("Processing failed!")
            return 1
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user.")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main_cli())
