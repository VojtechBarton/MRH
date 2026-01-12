# MRH - Multiresolution Hierarchical Peak Detection

A Python package for advanced mass spectrometry data processing using multiresolution hierarchical decomposition for peak detection and analysis.

## Overview

MRH (Multiresolution Hierarchical) is a sophisticated peak detection pipeline designed for mass spectrometry data analysis. It uses a novel multiresolution tree decomposition approach to identify regions of interest (ROIs) and extract high-quality peaks from complex mass spectrometry datasets.

### Key Features

- **Multiresolution Analysis**: Hierarchical decomposition of mass spectrometry data at multiple resolution levels
- **Advanced Peak Detection**: Sophisticated algorithms for identifying and scoring peaks
- **Noise Filtering**: Multiple noise reduction strategies including quantile-based filtering
- **Parallel Processing**: Optimized for performance with multi-core processing support
- **Flexible Configuration**: Highly configurable parameters for different data types and analysis requirements
- **Comprehensive Output**: Detailed peak lists, quality scores, and hierarchical tree structures

## Installation

### Prerequisites

- Python 3.8 or higher
- Required packages (see `requirements.txt`)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Key Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scipy**: Scientific computing and statistics
- **scikit-image**: Image processing for ROI detection
- **pymzml**: Mass spectrometry data reading
- **opencv-python**: Computer vision algorithms
- **joblib**: Parallel processing

## Quick Start

### Testing Data

Reference mzML files for experimentation and validation are available on Zenodo: https://zenodo.org/records/4521878 (DOI: 10.5281/zenodo.4521877). Download the archive, extract it locally, and point the example commands below to the mzML path.

### Basic Usage

```python
import sys
sys.path.append('./Code')
import main

# Process an mzML file
success = main.process('your_data.mzML')
```

### Command Line Interface

```bash
python Code/main.py your_data.mzML
```

With verbose output:
```bash
python Code/main.py your_data.mzML --verbose
```

## Detailed Usage

### 1. Configuration

Edit `Code/config.py` to customize processing parameters:

```python
# Resolution levels (powers of 10)
RES_MZ = [0, 2, 3]  # m/z resolution levels
RES_RT = [0, 0, 0]  # retention time resolution levels
MIN_GAP = [2, 4, 8] # minimum gaps between regions

# Noise filtering
NOISE_MODEL = 'constant_quantile'
NOISE_QUANTILE = 0.2

# Peak detection level
PEAK_LEVEL = 2
```

### 2. Processing Pipeline

The MRH pipeline consists of five main steps:

1. **mzML Data Processing**: Read and parse mass spectrometry data
2. **Zero Intensity Removal**: Remove zero and negative intensity values
3. **Noise Filtering**: Apply noise reduction algorithms
4. **Tree Decomposition**: Create multiresolution hierarchical tree
5. **Peak Picking**: Extract peaks from the decomposed tree

### 3. Programmatic Usage

```python
import pandas as pd
import pickle
from Code import preprocessing, decomposition, peak_picking, config

# Load and preprocess data
spectra = preprocessing.mzml_data_processing('data.mzML')
spectra = preprocessing.zero_intensity_removal(spectra)
spectra = preprocessing.noise_filtering_simple(
    spectra, 
    noise_model=config.NOISE_MODEL, 
    q=config.NOISE_QUANTILE
)

# Create multiresolution tree
tree = decomposition.create_Tree(
    spectra, 
    res_mz=config.RES_MZ, 
    res_rt=config.RES_RT, 
    min_gap=config.MIN_GAP
)

# Extract peaks
peaks = peak_picking.peak_picker(
    tree, 
    config.RES_MZ, 
    config.RES_RT, 
    config.PEAK_LEVEL
)

# Save results
with open('MRH_tree.pkl', 'wb') as f:
    pickle.dump(tree, f)
peaks.to_csv('MRH_peaks.csv', index=False)
```

## Algorithm Details

### Multiresolution Tree Decomposition

The core algorithm builds a hierarchical tree structure where:

- **Root Node**: Contains the entire dataset
- **Internal Nodes**: Represent regions of interest at different resolutions
- **Leaf Nodes**: Contain the finest-resolution peak candidates

Each level in the tree uses different resolution parameters:
- Higher `res_mz` values provide finer m/z resolution
- Higher `res_rt` values provide finer retention time resolution
- `min_gap` controls the minimum separation between regions

### ROI Detection

Regions of Interest (ROIs) are detected using:

1. **Gridding**: Data is projected onto a regular 2D grid (m/z × RT)
2. **Morphological Operations**: Binary dilation and closing to fill gaps
3. **Connected Components**: Identification of connected regions
4. **Feature Extraction**: Calculation of geometric and intensity features

### Peak Scoring

Peaks are scored based on multiple criteria:
- **Intensity features**: Maximum intensity, total intensity
- **Shape features**: Eccentricity, solidity, convex area
- **Local context**: Neighborhood analysis around peak candidates

## Output Files

### 1. MRH_tree.pkl
A pickled Python object containing the complete multiresolution tree structure with:
- Hierarchical node organization
- Data points for each ROI
- Geometric features and masks
- Parent-child relationships

### 2. MRH_peaks.csv
A CSV file with detected peaks containing:
- m/z and retention time coordinates
- Intensity measurements
- Quality scores
- ROI identifiers and features

### 3. mrh_processing.log
Processing log with detailed information about:
- Pipeline execution steps
- Parameter values used
- Performance metrics
- Error messages and warnings

## Configuration Parameters

### Resolution Parameters
- `RES_MZ`: List of m/z resolution powers of 10 for each tree level
- `RES_RT`: List of retention time resolution powers of 10 for each tree level
- `MIN_GAP`: List of minimum gaps between regions for each level

### Noise Filtering
- `NOISE_MODEL`: 'constant' or 'constant_quantile'
- `NOISE_QUANTILE`: Quantile threshold for noise filtering (0.0-1.0)
- `NOISE_THRESHOLD`: Absolute intensity threshold for constant model

### Peak Detection
- `PEAK_LEVEL`: Tree level used for final peak extraction
- `MIN_ROI_SIZE`: Minimum number of data points for valid ROI
- `SCORE_TOLERANCE`: Tolerance for peak quality scoring

### Performance
- `MAX_CORES`: Maximum number of CPU cores for parallel processing
- `CHUNK_SIZE`: Size of data chunks for memory management

## Troubleshooting

### Common Issues

1. **Memory Errors**: 
   - Reduce `CHUNK_SIZE` in config
   - Use fewer resolution levels
   - Process smaller data subsets

2. **No Peaks Detected**:
   - Adjust `NOISE_QUANTILE` (try lower values)
   - Modify resolution parameters
   - Check `MIN_ROI_SIZE` threshold

3. **Slow Processing**:
   - Increase `MAX_CORES` for parallel processing
   - Reduce the number of resolution levels
   - Use coarser resolution parameters

### Debugging

Enable verbose logging:
```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

Or use the command line flag:
```bash
python Code/main.py your_data.mzML --verbose
```

## Contributing

We welcome contributions! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code follows PEP 8 style guidelines
5. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8

# Run tests
pytest

# Format code
black Code/

# Check code style
flake8 Code/
```

## License

This project is licensed under the GNU General Public License v3.0 License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use MRH in your research, please cite:

```
[Citation information to be added]
```

## Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the troubleshooting section above
- Review the configuration documentation

## Changelog

### Version History
- **Latest**: Enhanced scikit-image compatibility, improved error handling
- **Previous**: Initial release with core functionality

---

**Note**: This package is under active development. Please check for updates regularly and report any issues you encounter.
