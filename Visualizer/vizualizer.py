import sys

from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

import MRH_tree
import pickle
import matplotlib

from PyQt5.QtWidgets import QMessageBox, QLabel
from PyQt5 import QtCore, QtWidgets
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

matplotlib.use('Qt5Agg')


class MplCanvas(FigureCanvas):

    def __init__(self, width=8, height=8, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MplCanvas, self).__init__(self.fig)


# noinspection PyAttributeOutsideInit,DuplicatedCode
class Vizualizer:
    path: Path = None
    tree: MRH_tree = None
    window = None
    left_arr = None
    right_arr = None
    down_arr = None
    up_arr = None

    first_inst = True
    figure = None

    def level_up_button_pressed(self):
        if self.node.parent is not None and isinstance(self.node.parent, MRH_tree.Node) and self.node != self.tree:
            self.node = self.node.parent
            self.plot_roi()
        else:
            msgBox = QMessageBox()
            msgBox.setIcon(QMessageBox.Information)
            msgBox.setText("Already at top level")
            msgBox.setWindowTitle("Input error")
            msgBox.setStandardButtons(QMessageBox.Ok)
            msgBox.exec()

    def find_child(self, mz, rt):
        found_child = None
        for child in self.node.childs:
            if child.is_value_inside_datapoints(rt, mz):
                found_child = child
                break
        return found_child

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
        if event.step > 0:
            self.on_plot_click(event)
        if event.step < 0:
            if self.node.parent is not None and isinstance(self.node.parent, MRH_tree.Node):
                self.node = self.node.parent
                self.plot_roi()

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
        data = self.node.get_data(aggregate=True, residual=True)
        mzs = data.values[:, 1]
        rts = data.values[:, 0]
        intensities = data.values[:, 2]
        self.canvas.axes.cla()
        scatter = self.canvas.axes.scatter(mzs, rts, s=30, c=intensities, norm=Normalize(self.min_intensity, self.max_intensity))
        for child in self.node.childs:
            child_data = child.get_data(aggregate=True, residual=False)
            if len(child_data) == 0:
                continue
            mzs_child = child_data.values[:, 1]
            rts_child = child_data.values[:, 0]
            self.canvas.axes.add_patch(Rectangle(
                xy=(mzs_child.min(), rts_child.min()), width=mzs_child.max() - mzs_child.min(),
                height=rts_child.max() - rts_child.min(),
                linewidth=1, fill=False, color='red'))
            self.canvas.axes.ticklabel_format(useOffset=False)

        self.canvas.axes.grid()

        if self.first_inst:
            clb = self.canvas.fig.colorbar(scatter)
            clb.ax.set_title('Intensity', pad=15.0)
            #clb.ax.ticklabel_format(useMathText=False)
            self.first_inst = False

        self.canvas.mpl_connect('button_press_event', self.on_plot_click)
        self.canvas.mpl_connect('scroll_event', self.on_mouse_zoom)

        self.canvas.axes.set_xlabel("rt [s]")
        self.canvas.axes.set_ylabel("mz [m/Q]")
        self.canvas.draw()

    def __init__(self, path: str):

        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError("Argument is not a file.")
        if not self.path.suffix != "pk1":
            raise ValueError("Expected .pk1 file, not " + self.path.suffix + ".")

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


def main(file):
    Vizualizer(file)


if __name__ == "__main__":
    file = sys.argv[1]
    main(file)
