# MRH Visualizer

Interactive PyQt5-based visualizer for exploring MRH (Multiresolution Hierarchical) peak detection results.

## Features

- **Interactive Navigation**: Click to zoom into regions, scroll to navigate levels
- **Tree Hierarchy**: Navigate up/down through the multiresolution tree structure  
- **Data Visualization**: Scatter plots with intensity-based coloring
- **Region Boundaries**: Visual representation of child regions
- **Coordinate Search**: Jump to specific m/z and retention time coordinates

## Requirements

```bash
pip install PyQt5 matplotlib numpy
```

## Usage

### Command Line
```bash
python vizualizer.py <tree_file.pkl>
```

Example:
```bash
python vizualizer.py ../Code/MRH_tree.pkl
```

### Programmatic Usage
```python
from vizualizer import Visualizer

# Launch visualizer
viz = Visualizer("path/to/tree_file.pkl")
```

## Controls

### Mouse Interactions
- **Left Click**: Navigate to child region containing the clicked point
- **Scroll Up**: Zoom into region (same as left click)
- **Scroll Down**: Navigate to parent region (zoom out)

### GUI Controls
- **Level Up Button**: Navigate to parent node in tree hierarchy
- **m/z Input Field**: Enter target mass-to-charge ratio
- **rt Input Field**: Enter target retention time  
- **GOTO Button**: Navigate to region containing the specified coordinates

## File Formats

The visualizer accepts MRH tree files in pickle format:
- `.pkl` files (recommended)
- `.pk1` files (legacy format)

## Data Structure

The visualizer expects tree nodes with the following methods:
- `get_data(aggregate=True, residual=True)`: Get node data
- `parent`: Reference to parent node
- `childs`: List of child nodes
- `is_value_inside(rt, mz)`: Check if coordinates are within node

## Error Handling

The application includes comprehensive error handling:
- Input validation for coordinates
- File format checking
- Graceful handling of missing data
- User-friendly error messages

## Troubleshooting

### Import Errors
Make sure the MRH Code directory is in your Python path:
```python
import sys
sys.path.append('../Code')
```

### Qt Backend Issues
If you encounter Qt backend issues:
```python
import matplotlib
matplotlib.use('Qt5Agg')  # or 'TkAgg' as fallback
```

### Missing Dependencies
Install all required packages:
```bash
pip install PyQt5 matplotlib numpy scipy pandas
```

## Architecture

The visualizer consists of:
- **Visualizer Class**: Main application logic
- **MplCanvas Class**: Matplotlib integration with Qt
- **UI Setup**: PyQt5 widget configuration
- **Event Handlers**: Mouse and button interactions

## Development

To extend the visualizer:
1. Add new UI elements in `setupUi()`
2. Connect events in the initialization
3. Implement handler methods
4. Update the plotting logic in `plot_roi()`

## License

See the main MRH project license.
