"""
MRH (Multiresolution Hierarchical) Peak Detection Pipeline

A Python package for mass spectrometry peak detection using multiresolution
hierarchical decomposition and watershed segmentation.
"""

__version__ = "1.0.0"
__author__ = "MRH Development Team"
__email__ = "contact@example.com"

# Package-level imports for convenience
try:
    from . import config
    from . import preprocessing  
    from . import decomposition
    from . import peak_picking
    from . import main
    
    # Main processing function
    from .main import process
    
    __all__ = [
        'config',
        'preprocessing', 
        'decomposition',
        'peak_picking',
        'main',
        'process'
    ]
    
except ImportError:
    # Handle case where package is not properly installed
    pass
