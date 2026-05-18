import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Code')))
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt5.QtWidgets import QMessageBox, QLabel, QApplication, QMainWindow
from PyQt5 import QtCore, QtWidgets

# Import the MRH modules (adjust path as needed)
try:
    import pickle
    # Try to import from parent directory
    sys.path.append('../Code')
    from decomposition import Node
except ImportError as e:
    print(f"Warning: Could not import MRH modules: {e}")
    print("Make sure the Code directory is in the Python path")

matplotlib.use('Qt5Agg')

class MplCanvas(FigureCanvas):

    def __init__(self, width=8, height=8, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MplCanvas, self).__init__(self.fig)


# noinspection PyAttributeOutsideInit,DuplicatedCode
class Visualizer:
    """Interactive visualizer for MRH (Multiresolution Hierarchical) tree data.
    
    Provides a PyQt5-based GUI for exploring mass spectrometry data processed
    with the MRH pipeline. Users can navigate through different resolution levels
    and zoom into regions of interest.
    """
    
    def __init__(self, path: str):
        """Initialize the visualizer with a pickled tree file.
        
        Args:
            path: Path to the .pkl file containing the MRH tree
        """
        self.logger = logging.getLogger(__name__)
        
        # Initialize instance variables
        self.path: Optional[Path] = None
        self.tree = None
        self.node = None
        self.window: Optional[QMainWindow] = None
        self.canvas: Optional[MplCanvas] = None
        
        # UI components (will be set in setupUi)
        self.centralwidget = None
        self.mz_text = None
        self.rt_text = None
        self.level_up = None
        self.goto_button = None
        self.label_mz = None
        self.label_rt = None
        
        # Navigation arrays (for future use)
        self.left_arr = None
        self.right_arr = None
        self.down_arr = None
        self.up_arr = None
        
        # Visualization state
        self.first_inst = True
        self.min_intensity = 0
        self.max_intensity = 1
        
    def _initialize_app(self, path: str):
        """Initialize the PyQt application and load data."""
        try:
            # Validate and load the data file
            self.path = Path(path)
            if not self.path.is_file():
                raise ValueError(f"File does not exist: {path}")
                
            # Check file extension (support both .pkl and .pk1)
            if self.path.suffix not in ['.pkl', '.pk1']:
                raise ValueError(f"Expected .pkl or .pk1 file, got {self.path.suffix}")

            # Create Qt application
            self.app = QApplication(sys.argv)
            self.canvas = MplCanvas()
            self.window = QMainWindow()
            
            # Set up the UI
            self.setupUi(window=self.window)
            
            # Load the tree data
            self.logger.info(f"Loading tree from {path}")
            with open(path, "rb") as f:
                self.tree = pickle.load(f)
            
            if self.tree is None:
                raise ValueError("Failed to load tree data from file")
            
            # Initialize visualization
            self.node = self.tree
            data = self.node.get_data(aggregate=True, residual=True)
            
            if data is not None and not data.empty:
                intensities = data['intensity'].values
                self.min_intensity = float(np.min(intensities))
                self.max_intensity = float(np.max(intensities))
                self.logger.info(f"Intensity range: {self.min_intensity:.2e} - {self.max_intensity:.2e}")
            else:
                self.logger.warning("No data found in root node")
                self.min_intensity = 0
                self.max_intensity = 1
            
            # Show the window and start visualization
            self.window.show()
            self.plot_roi()
            
            # Start the Qt event loop
            sys.exit(self.app.exec_())
            
        except Exception as e:
            self.logger.error(f"Failed to initialize visualizer: {e}")
            if hasattr(self, 'app'):
                QMessageBox.critical(None, "Initialization Error", str(e))
            raise

    def level_up_button_pressed(self):
        """Navigate to parent node in the tree hierarchy."""
        try:
            if (self.node is not None and 
                hasattr(self.node, 'parent') and 
                self.node.parent is not None and 
                self.node != self.tree):
                
                self.node = self.node.parent
                self.plot_roi()
                self.logger.debug("Moved up one level in tree hierarchy")
            else:
                self._show_info_message("Already at top level", "Navigation Info")
                
        except Exception as e:
            self.logger.error(f"Error navigating up: {e}")
            self._show_error_message(f"Navigation error: {e}")

    def find_child(self, mz: float, rt: float):
        """Find child node containing the given mz/rt coordinates.
        
        Args:
            mz: Mass-to-charge ratio
            rt: Retention time
            
        Returns:
            Child node containing the point, or None if not found
        """
        try:
            if not hasattr(self.node, 'childs') or not self.node.childs:
                return None
                
            for child in self.node.childs:
                # Check if child has the required method
                if hasattr(child, 'is_value_inside'):
                    if child.is_value_inside(rt, mz):
                        return child
                elif hasattr(child, 'is_value_inside_datapoints'):
                    if child.is_value_inside_datapoints(rt, mz):
                        return child
                else:
                    # Fallback: check boundaries manually
                    if hasattr(child, 'boundaries'):
                        rt_min, rt_max, mz_min, mz_max = child.boundaries
                        if rt_min <= rt <= rt_max and mz_min <= mz <= mz_max:
                            return child
                            
            return None
            
        except Exception as e:
            self.logger.error(f"Error finding child: {e}")
            return None

    def goto_button_pressed(self):
        mz = self.mz_text.text()
        rt = self.rt_text.text()

        try:
            mz = float(mz)
            rt = float(rt)
        except:
            msgBox = QMessageBox()
            msgBox.setIcon(QMessageBox.Critical)
            msgBox.setText("Entered values must be floats")
            msgBox.setWindowTitle("Input error")
            msgBox.setStandardButtons(QMessageBox.Ok)
            msgBox.exec()
            return

        found_child = self.find_child(rt, mz)
        if found_child is None:
            msgBox = QMessageBox()
            msgBox.setIcon(QMessageBox.Information)
            msgBox.setText("Region containing given point is empty")
            msgBox.setWindowTitle("Input error")
            msgBox.setStandardButtons(QMessageBox.Ok)
            msgBox.exec()
        else:
            self.node = found_child
            self.plot_roi()

    def on_plot_click(self, event):
        mz = event.xdata
        rt = event.ydata
        node = self.find_child(mz, rt)
        if node is not None:
            self.node = node
            self.plot_roi()

    def on_mouse_zoom(self, event):
        """Handle mouse scroll events for zooming."""
        try:
            if event.step > 0:  # Scroll up - zoom in
                self.on_plot_click(event)
            elif event.step < 0:  # Scroll down - zoom out
                if (self.node is not None and 
                    hasattr(self.node, 'parent') and 
                    self.node.parent is not None):
                    self.node = self.node.parent
                    self.plot_roi()
                    
        except Exception as e:
            self.logger.error(f"Error handling mouse zoom: {e}")

    def setupUi(self, window):
        window.setObjectName("window")
        window.setEnabled(True)
        window.resize(1100, 800)
        window.setContextMenuPolicy(QtCore.Qt.NoContextMenu)
        window.setWindowOpacity(1.0)
        window.setAutoFillBackground(False)
        window.setAnimated(True)
        self.centralwidget = QtWidgets.QWidget(window)
        self.centralwidget.setObjectName("centralwidget")
        self.horizontalLayout = QtWidgets.QHBoxLayout(self.centralwidget)
        self.horizontalLayout.setObjectName("horizontalLayout")
        self.gridLayout_2 = QtWidgets.QGridLayout()
        self.gridLayout_2.setContentsMargins(0, -1, -1, -1)
        self.gridLayout_2.setObjectName("gridLayout_2")
        self.gridLayout_2.addWidget(self.canvas)
        self.widget = QtWidgets.QWidget(self.centralwidget)
        self.widget.setObjectName("widget")
        self.gridLayout_2.addWidget(self.widget, 0, 0, 1, 1)
        self.horizontalLayout.addLayout(self.gridLayout_2)
        spacerItem = QtWidgets.QSpacerItem(20, 700, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.horizontalLayout.addItem(spacerItem)
        self.verticalLayout = QtWidgets.QVBoxLayout()
        self.verticalLayout.setSizeConstraint(QtWidgets.QLayout.SetFixedSize)
        self.verticalLayout.setContentsMargins(0, 10, -1, 600)
        self.verticalLayout.setSpacing(10)
        self.verticalLayout.setObjectName("verticalLayout")
        self.gridLayout_3 = QtWidgets.QGridLayout()
        self.gridLayout_3.setObjectName("gridLayout_3")
        self.level_up = QtWidgets.QPushButton(self.centralwidget)
        self.level_up.setObjectName("Level up")
        self.level_up.clicked.connect(self.level_up_button_pressed)
        self.gridLayout_3.addWidget(self.level_up, 3, 1, 1, 1)
        self.verticalLayout.addLayout(self.gridLayout_3)
        self.mz_text = QtWidgets.QLineEdit(self.centralwidget)
        self.label_mz = QLabel('mz')
        self.mz_text.setObjectName("mz_text")
        self.verticalLayout.addWidget(self.label_mz)
        self.verticalLayout.addWidget(self.mz_text)
        self.rt_text = QtWidgets.QLineEdit(self.centralwidget)
        self.rt_text.setObjectName("rt_text")
        self.goto_button = QtWidgets.QPushButton(self.centralwidget)
        self.goto_button.setObjectName("goto_button")
        self.goto_button.clicked.connect(self.goto_button_pressed)
        self.label_rt = QLabel('rt')
        self.verticalLayout.addWidget(self.label_rt)
        self.verticalLayout.addWidget(self.rt_text)
        self.verticalLayout.addWidget(self.goto_button)
        self.horizontalLayout.addLayout(self.verticalLayout)
        window.setCentralWidget(self.centralwidget)

        self.retranslateUi(window)
        QtCore.QMetaObject.connectSlotsByName(window)

    def retranslateUi(self, window):
        _translate = QtCore.QCoreApplication.translate
        window.setWindowTitle(_translate("window", "Mass Spectrometry Vizualizer"))
        self.level_up.setText(_translate("window", "Level up"))
        self.label_mz.setText(_translate("window", "rt"))
        self.label_rt.setText(_translate("window", "mz"))
        self.goto_button.setText(_translate("window", "GOTO"))

    def plot_roi(self):
        """Plot the current region of interest with intensity data and child boundaries."""
        try:
            if self.node is None:
                self.logger.warning("No node to plot")
                return

            # Get data for current node
            data = self.node.get_data(aggregate=True, residual=True)
            
            if data is None or data.empty:
                self.logger.warning("No data available for current node")
                self.canvas.axes.cla()
                self.canvas.axes.text(0.5, 0.5, 'No data available', 
                                    horizontalalignment='center', 
                                    verticalalignment='center',
                                    transform=self.canvas.axes.transAxes)
                self.canvas.draw()
                return

            # Extract coordinates and intensities
            # Assuming data has columns: ['index', 'ms_level', 'rt', 'mz', 'intensity']
            # or adjust based on actual data structure
            if 'mz' in data.columns and 'rt' in data.columns and 'intensity' in data.columns:
                mzs = data['mz'].values
                rts = data['rt'].values
                intensities = data['intensity'].values
            else:
                # Fallback for different column structure
                values = data.values
                if values.shape[1] >= 3:
                    rts = values[:, 0]  # First column: RT
                    mzs = values[:, 1]  # Second column: MZ  
                    intensities = values[:, 2]  # Third column: intensity
                else:
                    self.logger.error(f"Unexpected data shape: {values.shape}")
                    return

            # Clear the plot
            self.canvas.axes.cla()
            
            # Create scatter plot
            scatter = self.canvas.axes.scatter(
                mzs, rts, s=30, c=intensities, 
                norm=Normalize(self.min_intensity, self.max_intensity),
                alpha=0.7
            )
            
            # Draw child boundaries if they exist
            if hasattr(self.node, 'childs') and self.node.childs:
                for child in self.node.childs:
                    try:
                        child_data = child.get_data(aggregate=True, residual=False)
                        if child_data is not None and not child_data.empty:
                            if 'mz' in child_data.columns and 'rt' in child_data.columns:
                                mzs_child = child_data['mz'].values
                                rts_child = child_data['rt'].values
                            else:
                                child_values = child_data.values
                                rts_child = child_values[:, 0]
                                mzs_child = child_values[:, 1]
                            
                            if len(mzs_child) > 0 and len(rts_child) > 0:
                                self.canvas.axes.add_patch(Rectangle(
                                    xy=(mzs_child.min(), rts_child.min()),
                                    width=mzs_child.max() - mzs_child.min(),
                                    height=rts_child.max() - rts_child.min(),
                                    linewidth=1, fill=False, color='red', alpha=0.8
                                ))
                    except Exception as e:
                        self.logger.debug(f"Could not draw boundary for child: {e}")

            # Configure plot
            self.canvas.axes.ticklabel_format(useOffset=False)
            self.canvas.axes.grid(True, alpha=0.3)
            
            # Add colorbar on first plot
            if self.first_inst:
                try:
                    clb = self.canvas.fig.colorbar(scatter, ax=self.canvas.axes)
                    clb.ax.set_title('Intensity', pad=15.0)
                    self.first_inst = False
                except Exception as e:
                    self.logger.warning(f"Could not create colorbar: {e}")

            # Connect mouse events
            self.canvas.mpl_connect('button_press_event', self.on_plot_click)
            self.canvas.mpl_connect('scroll_event', self.on_mouse_zoom)

            # Set labels
            self.canvas.axes.set_xlabel("m/z [m/Q]")
            self.canvas.axes.set_ylabel("rt [s]")
            
            # Set title with node information
            if hasattr(self.node, 'name'):
                self.canvas.axes.set_title(f"Node: {self.node.name}")
            
            # Refresh the plot
            self.canvas.draw()
            
            self.logger.debug(f"Plotted {len(intensities)} data points")
            
        except Exception as e:
            self.logger.error(f"Error plotting ROI: {e}")
            # Show error on plot
            self.canvas.axes.cla()
            self.canvas.axes.text(0.5, 0.5, f'Plot error: {str(e)}', 
                                horizontalalignment='center', 
                                verticalalignment='center',
                                transform=self.canvas.axes.transAxes)
            self.canvas.draw()

    def __init__(self, path: str):

        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError("Argument is not a file.")
        if self.path.suffix not in ['.pkl', '.pk1']:
            raise ValueError(f"Expected .pkl or .pk1 file, got {self.path.suffix}")

        app = QtWidgets.QApplication(sys.argv)
        self.canvas = MplCanvas()

        self.window = QtWidgets.QMainWindow()
        self.setupUi(window=self.window)
        self.tree = pickle.load(open(path, "rb"))

        self.window.show()
        self.node = self.tree
        intensities = self.node.get_data(aggregate=True, residual=True).values[:, 2]
        self.min_intensity = intensities.min()
        self.max_intensity = intensities.max()
        self.plot_roi()
        sys.exit(app.exec_())


def main(file: str):
    """Main entry point for the visualizer application.
    
    Args:
        file: Path to the .pkl or .pk1 file containing the MRH tree
    """
    try:
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Create and run the visualizer
        Visualizer(file)
        
    except Exception as e:
        print(f"Error starting visualizer: {e}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python vizualizer.py <tree_file.pkl>")
        print("Example: python vizualizer.py MRH_tree.pkl")
        sys.exit(1)
        
    file_path = sys.argv[1]
    main(file_path)
