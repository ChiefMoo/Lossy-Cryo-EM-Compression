import sys
import numpy as np
import vtk
import os
import re
import subprocess
from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QSlider, QButtonGroup, QRadioButton, QGroupBox, QStackedWidget, QMessageBox, QDialog
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from fsc import plotFSCSingle
from eval import cal_psnr, cal_ssim
from section import CubeSelector
from fsccalc import calculateFSC, resizeVolume
from vtkmodules.util import numpy_support
from pathlib import Path


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle('cryoEM data visualization')
        self.setGeometry(100, 100, 1500, 900)
        self.filterValue = 0.0
        self.methodNames = ['Raw', 'BinaryCIF', 'SZ', 'ZFP', 'Tthresh', 'Neurcomp', 'Ours']
        self.methodId = 0
        self.proteinMethodParamName = ''
        self.methodParamMapper = [
            # BCIF
            [1, 2, 3],
            # SZ
            [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
            # ZFP
            [1, 2, 3, 4, 5, 6],
            # Tthresh
            [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
            # Neurcomp
            [50, 100, 200, 400, 800, 1500],
            # Ours
            [50, 100, 200, 400, 800, 1500]
        ]

        self.initVTK()
        self.initSubwidget()
        self.initLayout()
        self.initStyle()
        
        self.interactor.Initialize()

    def initLayout(self):
        # layout configuration
        self.mainLayout     = QHBoxLayout()
        self.buttonLayout   = QHBoxLayout()
        self.leftLayout     = QVBoxLayout()
        self.controlLayout  = QVBoxLayout()
        self.radioLayout    = QVBoxLayout()
        self.metricLayout   = QVBoxLayout()
        self.figureLayout   = QVBoxLayout()

        # button bundle         [left-right]
        self.buttonLayout.addWidget(self.fileButton)
        self.buttonLayout.addWidget(self.onDemandButton)

        # radio bundle
        for radioButton in self.methodButtons:
            self.radioLayout.addWidget(radioButton)

        # metrices bundle
        self.metricLayout.addWidget(self.PSNRLabel)
        self.metricLayout.addWidget(self.SSIMLabel)

        # gui bundle
        self.controlLayout.addWidget(self.label)
        self.controlLayout.addLayout(self.buttonLayout)
        self.controlLayout.addWidget(self.filterLabel)
        self.controlLayout.addWidget(self.filterSlider)
        self.controlLayout.addLayout(self.radioLayout)
        self.controlLayout.addWidget(self.paramLabel)
        self.controlLayout.addWidget(self.stackedSilider)
        self.controlLayout.addLayout(self.metricLayout)

        # controller            [left-top]
        self.controlGroup.setLayout(self.controlLayout)
        self.leftLayout.addWidget(self.controlGroup)
        
        # canvas                left-bottom]
        self.figureLayout.addWidget(self.canvas)
        self.figureGroup.setLayout(self.figureLayout)
        self.leftLayout.addWidget(self.figureGroup)
        
        # controller + canvas   [left]
        self.mainLayout.addLayout(self.leftLayout, stretch = 1)
        # vtk renderer          [right]
        self.mainLayout.addWidget(self.vtkWidget, stretch = 2)
        self.setLayout(self.mainLayout)

    def initVTK(self):
        self.vtkWidget      = QVTKRenderWindowInteractor(self)
        self.renderer       = vtk.vtkRenderer()
        self.interactor     = self.vtkWidget.GetRenderWindow().GetInteractor()
        self.vtkWidget.GetRenderWindow().AddRenderer(self.renderer)
        # set clearcolor to white
        self.renderer.SetBackground(1.0, 1.0, 1.0)

    def initStyle(self):
        self.backgrounColor = QColor("#f0f0f0")
        self.groupColor     = QColor("#f0f0f0")
        # background color for plot area
        self.figure.set_facecolor(self.groupColor.getRgbF())
        self.figure.set_edgecolor(self.groupColor.getRgbF())
    
    def initSubwidget(self):
        # control group area
        self.controlGroup   = QGroupBox()
        self.label          = QLabel("file name")
        self.onDemandButton = QPushButton("decompress")
        self.fileButton     = QPushButton("open file")
        self.filterLabel    = QLabel(f"Isosurface Value: {self.filterValue}")
        self.filterSlider   = QSlider(Qt.Orientation.Horizontal)
        self.stackedSilider = QStackedWidget()
        self.OursSlider     = QSlider(Qt.Orientation.Horizontal)
        self.BCIFSlider     = QSlider(Qt.Orientation.Horizontal)
        self.SZSlider       = QSlider(Qt.Orientation.Horizontal)
        self.TthreshSlider  = QSlider(Qt.Orientation.Horizontal)
        self.ZFPSlider      = QSlider(Qt.Orientation.Horizontal)
        self.NeurcompSlider = QSlider(Qt.Orientation.Horizontal)
        self.paramLabel     = QLabel("param")
        self.PSNRLabel      = QLabel("PSNR:")
        self.SSIMLabel      = QLabel("SSIM:")

        self.stackedSilider.setVisible(False)
        # self.paramLabel.setVisible(False)
        # self.PSNRLabel.setVisible(False)
        # self.SSIMLabel.setVisible(False)

        # filter threshold
        self.filterSlider.setMinimum(0)
        self.filterSlider.setMaximum(100)
        self.filterSlider.setValue(0)

        # BCIF downsampling rate
        self.BCIFSlider.setMinimum(0)
        self.BCIFSlider.setMaximum(len(self.methodParamMapper[0]) - 1)
        self.BCIFSlider.setValue(0)
        self.BCIFSlider.setPageStep(1)
        self.BCIFSlider.setSingleStep(1)

        # SZ relative bound ratio
        self.SZSlider.setMinimum(0)
        self.SZSlider.setMaximum(len(self.methodParamMapper[1]) - 1)
        self.SZSlider.setValue(0)
        self.SZSlider.setPageStep(1)
        self.SZSlider.setSingleStep(1)

        # ZFP fixed-precision parameters
        self.ZFPSlider.setMinimum(0)
        self.ZFPSlider.setMaximum(len(self.methodParamMapper[2]) - 1)
        self.ZFPSlider.setValue(0)
        self.ZFPSlider.setPageStep(1)
        self.ZFPSlider.setSingleStep(1)

        # Tthresh relative bound ratio
        self.TthreshSlider.setMinimum(0)
        self.TthreshSlider.setMaximum(len(self.methodParamMapper[3]) - 1)
        self.TthreshSlider.setValue(0)
        self.TthreshSlider.setPageStep(1)
        self.TthreshSlider.setSingleStep(1)

        # Neurcomp compression ratio
        self.NeurcompSlider.setMinimum(0)
        self.NeurcompSlider.setMaximum(len(self.methodParamMapper[4]) - 1)
        self.NeurcompSlider.setValue(0)
        self.NeurcompSlider.setPageStep(1)
        self.NeurcompSlider.setSingleStep(1)

        # Ours compression ratio
        self.OursSlider.setMinimum(0)
        self.OursSlider.setMaximum(len(self.methodParamMapper[5]) - 1)
        self.OursSlider.setValue(0)
        self.NeurcompSlider.setPageStep(1)
        self.NeurcompSlider.setSingleStep(1)

        self.stackedSilider.addWidget(self.BCIFSlider)
        self.stackedSilider.addWidget(self.SZSlider)
        self.stackedSilider.addWidget(self.ZFPSlider)
        self.stackedSilider.addWidget(self.TthreshSlider)
        self.stackedSilider.addWidget(self.NeurcompSlider)
        self.stackedSilider.addWidget(self.OursSlider)

        self.stackedSilider.setCurrentIndex(0)

        self.methodGroup    = QButtonGroup(self)
        self.methodButtons  = []
        for id in range(len(self.methodNames)):
            radioButton = QRadioButton(f"{self.methodNames[id]}")
            radioButton.setEnabled(False)
            self.methodGroup.addButton(radioButton, id)
            self.methodButtons.append(radioButton)
        self.methodButtons[0].setChecked(True)
 
        # figure group area
        self.figureGroup    = QGroupBox()
        self.figure         = Figure()
        self.canvas         = FigureCanvas(self.figure)
        self.filterSlider.valueChanged.connect(self.updateFilter)
        self.filterSlider.setEnabled(False)

        self.BCIFSlider.sliderReleased.connect(self.updateBCIF)
        # self.BCIFSlider.sliderReleased.connect(self.updateMetrics)
        self.BCIFSlider.valueChanged.connect(self.updateParamTextBCIF)
        self.BCIFSlider.sliderPressed.connect(self.updateParamTextBCIF)

        self.SZSlider.sliderReleased.connect(self.updateSZ)
        # self.SZSlider.sliderReleased.connect(self.updateMetrics)
        self.SZSlider.valueChanged.connect(self.updateParamTextSZ)
        self.SZSlider.sliderPressed.connect(self.updateParamTextSZ)

        self.ZFPSlider.sliderReleased.connect(self.updateZFP)
        # self.ZFPSlider.sliderReleased.connect(self.updateMetrics)
        self.ZFPSlider.valueChanged.connect(self.updateParamTextZFP)
        self.ZFPSlider.sliderPressed.connect(self.updateParamTextZFP)

        self.TthreshSlider.sliderReleased.connect(self.updateTthresh)
        # self.TthreshSlider.sliderReleased.connect(self.updateMetrics)
        self.TthreshSlider.valueChanged.connect(self.updateParamTextTthresh)
        self.TthreshSlider.sliderPressed.connect(self.updateParamTextTthresh)

        self.NeurcompSlider.sliderReleased.connect(self.updateNeurcomp)
        # self.NeurcompSlider.sliderReleased.connect(self.updateMetrics)
        self.NeurcompSlider.valueChanged.connect(self.updateParamTextNeurcomp)
        self.NeurcompSlider.sliderPressed.connect(self.updateParamTextNeurcomp)

        self.OursSlider.sliderReleased.connect(self.updateOurs)
        # self.OursSlider.sliderReleased.connect(self.updateMetrics)
        self.OursSlider.valueChanged.connect(self.updateParamTextOurs)
        self.OursSlider.sliderPressed.connect(self.updateParamTextOurs)

        self.onDemandButton.clicked.connect(self.decompress)
        self.onDemandButton.setEnabled(False)
        self.fileButton.clicked.connect(self.loadFolder)
        self.methodGroup.buttonClicked.connect(self.updateMethod)
    
    def decompress(self):
        if not os.path.exists(self.loadedFile):
            print('Groundtruth not exist')
            return None
        
        compressedPath = Path(self.loadedFile)
        parts = list(compressedPath.parts)
            
        for i, part in enumerate(parts):
            if part == "data":
                parts[i] = "compressed"

        if "Ours" in parts:
            parts.remove("Ours") 
            
        self.compressedFileDir  = str(Path(*parts[:-1]) / "compressed.7z")
        self.configFileDir      = str(Path(*parts[:-1]) / "config.json")
        self.outputFileDir      = str(Path(*parts[:-1]) / "block.npy")
        self.compressedGTDir    = str(Path(*parts[:-2]) / "gt.npy")

        if os.path.exists(self.compressedGTDir):
            self.loadGroundTruth(self.compressedGTDir)
            print('Compressed GT loaded')
            print('shape shape', self.groundTruthData.shape)

        self.cubeSelector = CubeSelector(self, self.groundTruthData, None, self.filterValue, 4)
        
        if self.cubeSelector.exec() == QDialog.DialogCode.Accepted:
            self.aabb = self.cubeSelector.getBoundingBox()
            print("Returned bounding box:", self.aabb)
            # execute decompress command

            aabbParam = [
                str(int(self.aabb['xmin'])),
                str(int(self.aabb['ymin'])),
                str(int(self.aabb['zmin'])),
                str(int(self.aabb['xmax'])),
                str(int(self.aabb['ymax'])),
                str(int(self.aabb['zmax']))
            ]
            command = [
                "python",
                r"./decompresser.py",
                "-f", self.compressedFileDir,
                "-c", self.configFileDir,
                "-b", *aabbParam,
                "-o", self.outputFileDir
            ]
            try:
                subprocess.run(command, check = True)
            except subprocess.CalledProcessError as e:
                print(f"Decompression failed: {e}")
            except Exception as e:
                print(f"Decompression Error: {e}")

            self.plotDecompressedData()

    def FSC(self):
        # calculate fsc
        fsc, resolution = calculateFSC(self.resizedRawData, self.groundTruthData)

        self.drawFSC(fsc, resolution)
    
    def drawFSC(self, fsc, resolution):
        # draw fsc
        axes    = self.figure.add_subplot(1, 1, 1)
        colors  = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        color   = colors[self.methodId % len(colors)]

        axes.plot(1.0 / resolution, fsc, color = color, alpha = 1.0)
        axes.set_title(f"Method: {self.methodNames[self.methodId]}")
        axes.set_xlabel("Spatial Frequency (1/Å)")
        axes.set_ylabel("FSC Value")
        axes.grid(True, linestyle='--', alpha = 0.7)
        axes.set_xlim(0, 0.5) 
        axes.set_ylim(-0.1, 1.1)
        plt.tight_layout(pad = 3.0)

    def plot(self):
        self.figure.clear()
        self.FSC()
        self.canvas.draw()
        print('FSC DONE')
        self.isosurface(self.data)
        print('ISO DONE')
    
    # call this after decompress()
    def plotDecompressedData(self):
        self.figure.clear()
        self.canvas.draw()
        self.PSNRLabel.setText(f'PSNR:')
        self.SSIMLabel.setText(f'SSIM:')

        # decompress data of selected area (aabb bounding box [self.aabb]) from corresponding compressed data [self.proteinMethodParamName]
        if os.path.exists(self.outputFileDir):
            self.decompressedRawData            = np.load(self.outputFileDir)
            # self.resizedDecompressedRawData     = resizeVolume(self.decompressedRawData, self.groundTruthData.shape, order = 1)
            # self.decompressedData               = self.np2VTKLarge(self.resizedDecompressedRawData)
            self.decompressedData               = self.np2VTKLarge(self.decompressedRawData)
            self.isosurface(self.decompressedData)


    def np2VTK(self, data):
        image = data.astype(np.float32)
        dim = data.shape
        image = vtk.vtkImageData()
        image.SetDimensions(dim[2], dim[1], dim[0])
        image.AllocateScalars(vtk.VTK_FLOAT, 1)

        # npy to vtkimage
        for z in range(dim[0]):
            for y in range(dim[1]):
                for x in range(dim[2]):
                    image.SetScalarComponentFromFloat(x, y, z, 0, data[z, y, x])

        return image
    
    def np2VTKLarge(self, data):
        data = data.astype(np.float32, copy = False)
    
        vtk_array = numpy_support.numpy_to_vtk(
            data.ravel(order = 'F'),
            deep = True,
            array_type=vtk.VTK_FLOAT
        )
        
        image = vtk.vtkImageData()
        image.SetDimensions(data.shape[2], data.shape[1], data.shape[0]) 
        image.GetPointData().SetScalars(vtk_array)
        
        return image
        
    def isosurface(self, data):
        self.renderer.RemoveAllViewProps()

        # filter
        self.contourFilter  = vtk.vtkContourFilter()
        self.contourFilter.SetInputData(data)
        # isosurface threshold
        self.contourFilter.SetValue(0, self.filterValue)
        
        # mapper and actor
        mapper              = vtk.vtkPolyDataMapper()
        actor               = vtk.vtkActor()

        actor.GetProperty().SetColor(0.8, 0.8, 0.95) 
        actor.GetProperty().SetOpacity(0.7) 
        
        mapper.ScalarVisibilityOff() 
        mapper.SetInputConnection(self.contourFilter.GetOutputPort())
        actor.SetMapper(mapper)

        mapper.SetLookupTable(None)

        self.renderer.AddActor(actor)

        self.renderer.RemoveAllLights()
        self.renderer.SetAmbient(1.0, 1.0, 1.0)
        self.renderer.ResetCamera()
        
        # render
        self.vtkWidget.GetRenderWindow().Render()


    def loadFolder(self):
        self.proteinName = QFileDialog.getExistingDirectory(None, "select protein", "./cryo-visualization/data", QFileDialog.Option.ShowDirsOnly)
        self.proteinMethodGTName        = self.proteinName + f'/gt'
        self.loadGroundTruth(self.filePath(self.proteinMethodGTName))
        for radio in self.methodButtons:
            radio.setEnabled(True)

        if self.methodId > 0:
            self.proteinMethodName      = self.proteinName + f'/{self.methodNames[self.methodId]}'

    def loadGroundTruth(self, file):
        if file:
            self.groundTruthData = np.load(file)
            print(file)

    def loadFile(self, file):
        if file:
            self.rawData            = np.load(file)
            self.resizedRawData     = resizeVolume(self.rawData, self.groundTruthData.shape, order = 1)
            self.data               = self.np2VTKLarge(self.rawData)
            self.filterSlider.setEnabled(True)
            self.label.setText(f"Loaded: {os.path.basename(self.loadedFile)}")
        
    def updateFilter(self):
        # [1, 100] to [0.0, 1.0]
        self.filterValue = self.filterSlider.value() / 100.0

        # update isosurface
        if self.contourFilter and self.data:
            self.contourFilter.SetValue(0, self.filterValue)
            self.filterLabel.setText(f"isosurface filter value: {self.filterValue:.5f}")

            # vupdate vtk renderer
            self.vtkWidget.GetRenderWindow().Render()

    def updateMethod(self, button):
        self.methodId = self.methodGroup.id(button)
        self.stackedSilider.setVisible(self.methodId > 0)
        self.paramLabel.setVisible(self.methodId > 0)
        self.PSNRLabel.setVisible(self.methodId > 0)
        self.SSIMLabel.setVisible(self.methodId > 0)
        self.stackedSilider.setCurrentIndex(np.max(self.methodId - 1, 0))
        self.onDemandButton.setEnabled(self.methodNames[self.methodId] == 'Ours')
        self.proteinMethodName      = self.proteinName + f'/{self.methodNames[self.methodId]}'
        print(f"Stacked Slider Count: {self.stackedSilider.count()}")
        print(f"Stacked Slider id: {self.stackedSilider.currentIndex()}")
        print(f"Selected Option: {self.methodNames[self.methodId]}")
        # self.rePlot()
 

    def filePath(self, folder):
        # print("is", folder, "a folder?")
        if not os.path.isdir(folder):
            return None
        npyFiles = [f for f in os.listdir(folder) if f.endswith('.npy')]
        if len(npyFiles) == 1:
            return folder + f'/{npyFiles[0]}'
        return None

    def updateMetrics(self):
        self.PSNRLabel.setText(f'PSNR: {cal_psnr(self.groundTruthData, self.resizedRawData)}')
        self.SSIMLabel.setText(f'SSIM: {cal_ssim(self.groundTruthData, self.resizedRawData)}')

    def rePlot(self):
        if (self.proteinMethodParamName != ''):
            self.loadedFile = self.proteinMethodParamName
            self.loadFile(self.proteinMethodParamName)
            self.plot()
            self.updateMetrics()
        print(self.proteinMethodParamName)


    def updateParamTextBCIF(self):
        self.BCIFParam = self.methodParamMapper[0][self.BCIFSlider.value()]
        self.paramLabel.setText(f'maximum downsampling level: {self.BCIFParam}')
    
    def updateBCIF(self):
        self.proteinMethodParamName = self.filePath(self.proteinMethodName + f'/{self.BCIFParam}')
        self.rePlot()
        
    def updateParamTextSZ(self):
        self.SZParam = self.methodParamMapper[1][self.SZSlider.value()]
        self.paramLabel.setText(f'relative bound ratio : {self.SZParam}')

    def updateSZ(self):
        self.proteinMethodParamName = self.filePath(self.proteinMethodName + f'/{self.SZParam}')
        self.rePlot()
        
    def updateParamTextZFP(self):
        self.ZFPParam = self.methodParamMapper[2][self.ZFPSlider.value()]
        self.paramLabel.setText(f'relative error bound of pow(2,-x) : {self.ZFPParam}')

    def updateZFP(self):
        self.proteinMethodParamName = self.filePath(self.proteinMethodName + f'/{self.ZFPParam}')
        self.rePlot()

    def updateParamTextTthresh(self):
        self.TthreshParam = self.methodParamMapper[3][self.TthreshSlider.value()]
        self.paramLabel.setText(f'relative bound ratio : {self.TthreshParam}')

    def updateTthresh(self):
        self.proteinMethodParamName = self.filePath(self.proteinMethodName + f'/{self.TthreshParam}')
        self.rePlot()

    def updateParamTextNeurcomp(self):
        self.NeurcompParam = self.methodParamMapper[4][self.NeurcompSlider.value()]
        self.paramLabel.setText(f'compression ratio: {self.NeurcompParam}')

    def updateNeurcomp(self):
        self.proteinMethodParamName = self.filePath(self.proteinMethodName + f'/{self.NeurcompParam}')
        self.rePlot()

    def updateParamTextOurs(self):
        self.OursParam = self.methodParamMapper[5][self.OursSlider.value()]
        self.paramLabel.setText(f'compression ratio: {self.OursParam}')


    def updateOurs(self):
        self.proteinMethodParamName = self.filePath(self.proteinMethodName + f'/{self.OursParam}')
        self.rePlot()


if __name__ == '__main__':
    # dp = np.load(r'D:\BaiduNetdiskDownload\cryo-visualization\cryo-visualization\compressed\0417\1500\block.npy')
    # dp = np.load(r'D:\BaiduNetdiskDownload\cryo-visualization\cryo-visualization\data\0417\ours\1500\0417.npy')
    # print(dp)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())