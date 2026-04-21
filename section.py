import sys
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QDialog, QLabel, QHBoxLayout
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider
from skimage import measure


class CubeSelector(QDialog):
    def __init__(self, parent=None, data=None, filePath="em_emd_3574-cell_l4.npy", isoLevel=0.001, stepSize=2):
        super().__init__(parent)
        self.setWindowTitle("3D Cube Selector")
        self.setGeometry(100, 100, 1000, 1000)
        
        # file path
        self.filePath = filePath
        
        # volume and isosurface setting
        self.volumeData = None
        self.isosurface = None
        self.isovalue = isoLevel  # Fixed isovalue
        # mesh simplification
        self.stepSize = stepSize
        
        # matplotlib figure
        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        
        self.createControlLayout()
        
        # layout
        layout = QVBoxLayout()
        layout.addLayout(self.controlLayout)
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        
        # load volume data
        self.loadVolumeData(data)
        
        # init plot area
        self.init3DPlot()
        
        # init section
        self.initSliders()
        self.connectSliders()
        
        # init cube outline
        self.initCube()
        
        self.updatePlot()
        
        self.figure.tight_layout()
        self.figure.subplots_adjust(bottom=0.3)
        
        # aabb result
        self.aabb = None
    
    def createControlLayout(self):
        self.controlLayout = QHBoxLayout()
        
        # confirm button
        self.confirmButton = QPushButton("Confirm Selection")
        self.confirmButton.clicked.connect(self.onConfirmClick)
        
        self.controlLayout.addStretch()
        self.controlLayout.addWidget(self.confirmButton)
    
    def onConfirmClick(self):
        self.aabb = {
            'xmin': self.cubex[0],
            'xmax': self.cubex[1],
            'ymin': self.cubey[0],
            'ymax': self.cubey[1],
            'zmin': self.cubez[0],
            'zmax': self.cubez[1]
        }
        self.accept()
    
    def getBoundingBox(self):
        # Return the stored bounding box
        return self.aabb
    
    def loadVolumeData(self, data):
        try:
            if data is None or data.any() == None:
                self.volumeData = np.load(self.filePath)
            # downsampling
            else:
                self.volumeData = data

            # self.volumeData = self.volumeData[::self.stepSize, ::self.stepSize, ::self.stepSize]
            self.computeIsosurface()
            print(f"Loaded volume data with shape: {self.volumeData.shape}")
        except Exception as e:
            print(f"Error loading volume data: {e}")
    
    def computeIsosurface(self):
        if self.volumeData is None:
            return
        try:
            # marching cubes
            verts, faces, _, _ = measure.marching_cubes(self.volumeData, level = self.isovalue, allow_degenerate = False, step_size = self.stepSize)
            # meshing
            self.isosurface = (verts, faces)
            print(f"Isosurface computed with {len(faces)} faces")
        except Exception as e:
            print(f"Error computing isosurface: {e}")
            self.isosurface = None
        
    def drawIsosurface(self):
        if self.isosurface is None or self.volumeData is None:
            return
        
        verts, faces = self.isosurface
        
        # vertices in section
        in_cube = (
            (verts[:, 0] >= self.cubex[0]) & (verts[:, 0] <= self.cubex[1]) &
            (verts[:, 1] >= self.cubey[0]) & (verts[:, 1] <= self.cubey[1]) &
            (verts[:, 2] >= self.cubez[0]) & (verts[:, 2] <= self.cubez[1])
        )
        
        # faces in section (at least one point in section)
        faceInCube = np.any(in_cube[faces], axis=1)
  
        faceColors = np.zeros((len(faces), 4))  # RGBA数组
        faceColors[faceInCube] = [0.5, 0.0, 0.5, 0.3]
        faceColors[~faceInCube] = [0.3, 0.5, 0.3, 0.1]
        
        # plot iosufrace
        mesh = self.ax.plot_trisurf(verts[:, 0], verts[:, 1], verts[:, 2], triangles=faces, color='gray', alpha=0.4, linewidth=0.1)
        
        # face color
        mesh.set_facecolor(faceColors)
        self.isosurface_artists.append(mesh)
    
    def init3DPlot(self):
        # init axis
        self.ax = self.figure.add_subplot(111, projection='3d')
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        
        # remove grid
        self.ax.grid(False)
        
        # axis range
        if self.volumeData is not None:
            shape = self.volumeData.shape
            self.ax.set_xlim(0, shape[0])
            self.ax.set_ylim(0, shape[1])
            self.ax.set_zlim(0, shape[2])
        else:
            self.ax.set_xlim(0, 10)
            self.ax.set_ylim(0, 10)
            self.ax.set_zlim(0, 10)
        
        self.isosurface_artists = []
    
    def initSliders(self):
        # init section
        sliderHeight    = 0.03
        sliderWidth     = 0.65
        leftMargin      = 0.15
        bottomStart     = 0.05
        
        vspace          = 0.04
        
        self.axSliderXmin = self.figure.add_axes([leftMargin, bottomStart + 5 * vspace, sliderWidth, sliderHeight])
        self.axSliderXmax = self.figure.add_axes([leftMargin, bottomStart + 4 * vspace, sliderWidth, sliderHeight])
        self.axSliderYmin = self.figure.add_axes([leftMargin, bottomStart + 3 * vspace, sliderWidth, sliderHeight])
        self.axSliderYmax = self.figure.add_axes([leftMargin, bottomStart + 2 * vspace, sliderWidth, sliderHeight])
        self.axSliderZmin = self.figure.add_axes([leftMargin, bottomStart + vspace, sliderWidth, sliderHeight])
        self.axSliderZmax = self.figure.add_axes([leftMargin, bottomStart, sliderWidth, sliderHeight])
        
        if self.volumeData is not None:
            shape = self.volumeData.shape
            xmax, ymax, zmax = shape
        else:
            xmax, ymax, zmax = 10, 10, 10
        
        self.sliderXmin = Slider(self.axSliderXmin, 'X min', 0, xmax, valinit=0.1 * xmax, valstep=0.1)
        self.sliderXmax = Slider(self.axSliderXmax, 'X max', 0, xmax, valinit=0.9 * xmax, valstep=0.1)
        self.sliderYmin = Slider(self.axSliderYmin, 'Y min', 0, ymax, valinit=0.1 * ymax, valstep=0.1)
        self.sliderYmax = Slider(self.axSliderYmax, 'Y max', 0, ymax, valinit=0.9 * ymax, valstep=0.1)
        self.sliderZmin = Slider(self.axSliderZmin, 'Z min', 0, zmax, valinit=0.1 * zmax, valstep=0.1)
        self.sliderZmax = Slider(self.axSliderZmax, 'Z max', 0, zmax, valinit=0.9 * zmax, valstep=0.1)
    
    def initCube(self):
        self.cubeArtists = []
        self.sliceArtists = []
        
        self.cubex = [self.sliderXmin.val, self.sliderXmax.val]
        self.cubey = [self.sliderYmin.val, self.sliderYmax.val]
        self.cubez = [self.sliderZmin.val, self.sliderZmax.val]
    
    def drawCube(self):
        # clear artists
        for artist in self.cubeArtists:
            artist.remove()
        self.cubeArtists = []
        
        # 8 cube vertices
        x = [self.cubex[0], self.cubex[1]]
        y = [self.cubey[0], self.cubey[1]]
        z = [self.cubez[0], self.cubez[1]]
        
        # 12 edges
        edges = [
            # bottom
            ((x[0], y[0], z[0]), (x[1], y[0], z[0])),
            ((x[0], y[0], z[0]), (x[0], y[1], z[0])),
            ((x[1], y[1], z[0]), (x[1], y[0], z[0])),
            ((x[1], y[1], z[0]), (x[0], y[1], z[0])),
            # top
            ((x[0], y[0], z[1]), (x[1], y[0], z[1])),
            ((x[0], y[0], z[1]), (x[0], y[1], z[1])),
            ((x[1], y[1], z[1]), (x[1], y[0], z[1])),
            ((x[1], y[1], z[1]), (x[0], y[1], z[1])),
            # vertical
            ((x[0], y[0], z[0]), (x[0], y[0], z[1])),
            ((x[1], y[0], z[0]), (x[1], y[0], z[1])),
            ((x[0], y[1], z[0]), (x[0], y[1], z[1])),
            ((x[1], y[1], z[0]), (x[1], y[1], z[1]))
        ]
        
        # draw edges
        for s, e in edges:
            line, = self.ax.plot3D(*zip(s, e), color="r", alpha=0.8, linewidth=1, zorder=10)
            self.cubeArtists.append(line)
            
    def drawSlices(self):
        # clear section
        for artist in self.sliceArtists:
            artist.remove()
        self.sliceArtists = []
        
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        zmin, zmax = self.ax.get_zlim()
    
        xx, yy = np.meshgrid(np.linspace(xmin, xmax, 5), np.linspace(zmin, zmax, 5))
        
        # x sections
        xminSlice = self.ax.plot_surface(np.ones_like(xx)*self.cubex[0], xx, yy, color='g', alpha=0.1)
        xmaxSlice = self.ax.plot_surface(np.ones_like(xx)*self.cubex[1], xx, yy, color='g', alpha=0.1)
        
        # y sections
        yminSlice = self.ax.plot_surface(xx, np.ones_like(yy)*self.cubey[0], yy, color='b', alpha=0.1)
        ymaxSlice = self.ax.plot_surface(xx, np.ones_like(yy)*self.cubey[1], yy, color='b', alpha=0.1)
        
        # z sections
        zminSlice = self.ax.plot_surface(xx, yy, np.ones_like(xx)*self.cubez[0], color='r', alpha=0.1)
        zmaxSlice = self.ax.plot_surface(xx, yy, np.ones_like(xx)*self.cubez[1], color='r', alpha=0.1)
        
        self.sliceArtists.extend([
            xminSlice, xmaxSlice, 
            yminSlice, ymaxSlice,
            zminSlice, zmaxSlice
        ])
    
    def connectSliders(self):
        self.sliderXmin.on_changed(self.updateXmin)
        self.sliderXmax.on_changed(self.updateXmax)
        self.sliderYmin.on_changed(self.updateYmin)
        self.sliderYmax.on_changed(self.updateYmax)
        self.sliderZmin.on_changed(self.updateZmin)
        self.sliderZmax.on_changed(self.updateZmax)
    
    def updateXmin(self, val):
        self.cubex[0] = min(val, self.cubex[1])
        self.updatePlot()
    
    def updateXmax(self, val):
        self.cubex[1] = max(val, self.cubex[0])
        self.updatePlot()
    
    def updateYmin(self, val):
        self.cubey[0] = min(val, self.cubey[1])
        self.updatePlot()
    
    def updateYmax(self, val):
        self.cubey[1] = max(val, self.cubey[0])
        self.updatePlot()
    
    def updateZmin(self, val):
        self.cubez[0] = min(val, self.cubez[1])
        self.updatePlot()
    
    def updateZmax(self, val):
        self.cubez[1] = max(val, self.cubez[0])
        self.updatePlot()
    
    def updatePlot(self):
        # clear isosurface
        for artist in self.isosurface_artists:
            artist.remove()
        self.isosurface_artists = []
        
        self.drawSlices()
        self.drawCube()
        self.drawIsosurface()
        
        # flush
        self.canvas.draw()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Cube Selector Demo")
        self.setGeometry(100, 100, 800, 800)
        
        self.button = QPushButton("Open 3D Cube Selector", self)
        self.button.clicked.connect(self.openCubeSelector)
        
        centraWidget = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(self.button)
        centraWidget.setLayout(layout)
        self.setCentralWidget(centraWidget)
    
    def openCubeSelector(self):
        self.cubeSelector = CubeSelector(self)
        if self.cubeSelector.exec() == QDialog.DialogCode.Accepted:
            aabb = self.cubeSelector.getBoundingBox()
            print("Returned bounding box:", aabb)



if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())