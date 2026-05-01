import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt
from scipy.interpolate import griddata


## Reference constants ##

gammaAir = 1.4
RAir = 287.0257588
Tinf = 300.0
Pinf = 101325.0
Lref = 1.0

rhoInf = Pinf / (RAir * Tinf)
aInf = np.sqrt(gammaAir * RAir * Tinf)

## Geometry constants ##
circleCentreX = -0.15
circleCentreY = -0.1

domainXMin = -1.0
domainXMax = 3.0
domainYMin = -0.1
domainYMax = 2.4


readPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\processed"   ### Change as needed when using script (between raw, interim, processed)
writePath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\models"   ### Change as needed when using script (between raw, interim, processed)

trainFilePath = readPath + "\\train_dataset_scaled.csv"
valFilePath = readPath + "\\val_dataset_scaled.csv"
testFilePath = readPath + "\\test_dataset_scaled.csv"

def getTorchDevice():
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    
    return device

def loadScaledDatasets(trainFilePath, valFilePath, testFilePath):
    
    trainData = pd.read_csv(trainFilePath)
    valData = pd.read_csv(valFilePath)
    testData = pd.read_csv(testFilePath)
    
    
    return trainData, valData, testData

def splitInputsAndTargets(data):
    
    requiredColumns = ['M_inf','noseArcRadius','x','y','p','T','rho','u','v']
    
    for columnName in requiredColumns:
        assert columnName in data.columns, f"Missing column: {columnName}"
    
    
    inputData = data[['M_inf','noseArcRadius','x','y']].copy()
    targetData = data[['p','T','rho','u','v']].copy()
    
    
    return inputData, targetData

def convertDataframesToTensors(inputData, targetData, device):
    
    inputArray = inputData.to_numpy(dtype = np.float32)
    targetArray = targetData.to_numpy(dtype = np.float32)
    
    
    inputTensor = torch.tensor(inputArray, dtype = torch.float32, device = device)
    targetTensor = torch.tensor(targetArray, dtype = torch.float32, device = device)
    
    
    return inputTensor, targetTensor

def preparePinnData(data, device):
    
    inputData, targetData = splitInputsAndTargets(data)
    
    inputTensor, targetTensor = convertDataframesToTensors(inputData, targetData, device)
    
    
    return inputData, targetData, inputTensor, targetTensor

def calculateUpperTangentGeometry(radius):
    
    centreDistance = np.sqrt(circleCentreX**2 + circleCentreY**2)
    
    if radius < 0.0:
        raise ValueError("Radius must be >= 0.0")
    
    if radius == 0.0:
        geometryDict = {
            "radius": radius,
            "upperTangentPoint": (circleCentreX, circleCentreY),
            "leftPoint": (circleCentreX, circleCentreY),
            "thetaUpperTangentRad": None,
            "thetaLeftRad": np.pi
        }
        
        return geometryDict
    
    if radius > centreDistance:
        raise ValueError("Radius too large for tangent construction")
    
    
    betaRad = np.arctan2(abs(circleCentreY), abs(circleCentreX))
    alphaRad = np.arccos(radius / centreDistance)
    
    thetaUpperTangentRad = betaRad + alphaRad
    thetaLeftRad = np.pi
    
    xUpperTangent = circleCentreX + radius * np.cos(thetaUpperTangentRad)
    yUpperTangent = circleCentreY + radius * np.sin(thetaUpperTangentRad)
    
    xLeftPoint = circleCentreX - radius
    yLeftPoint = circleCentreY
    
    
    geometryDict = {
        "radius": radius,
        "upperTangentPoint": (xUpperTangent, yUpperTangent),
        "leftPoint": (xLeftPoint, yLeftPoint),
        "thetaUpperTangentRad": thetaUpperTangentRad,
        "thetaLeftRad": thetaLeftRad
    }
    
    
    return geometryDict


def normalFromLineSegment(x0, y0, x1, y1):
    
    dx = x1 - x0
    dy = y1 - y0
    
    segmentLength = np.sqrt(dx**2 + dy**2)
    
    tx = dx / segmentLength
    ty = dy / segmentLength
    
    nx = -ty
    ny = tx
    
    
    return nx, ny


def sampleLineSegment(x0, y0, x1, y1, numPoints):
    
    s = np.random.rand(numPoints, 1)
    
    xPoints = x0 + s * (x1 - x0)
    yPoints = y0 + s * (y1 - y0)
    
    nx, ny = normalFromLineSegment(x0, y0, x1, y1)
    
    normalArray = np.hstack((
        np.full((numPoints, 1), nx, dtype = np.float32),
        np.full((numPoints, 1), ny, dtype = np.float32)
    ))
    
    pointArray = np.hstack((xPoints, yPoints)).astype(np.float32)
    
    
    return pointArray, normalArray


def sampleArcSegment(radius, numPoints):
    
    geometryDict = calculateUpperTangentGeometry(radius)
    
    thetaUpper = geometryDict["thetaUpperTangentRad"]
    thetaLeft = geometryDict["thetaLeftRad"]
    
    thetaValues = thetaUpper + np.random.rand(numPoints, 1) * (thetaLeft - thetaUpper)
    
    xPoints = circleCentreX + radius * np.cos(thetaValues)
    yPoints = circleCentreY + radius * np.sin(thetaValues)
    
    nx = (xPoints - circleCentreX) / radius
    ny = (yPoints - circleCentreY) / radius
    
    pointArray = np.hstack((xPoints, yPoints)).astype(np.float32)
    normalArray = np.hstack((nx, ny)).astype(np.float32)
    
    
    return pointArray, normalArray

def buildBoundaryInputTensor(M_infValue, noseRadiusValue, pointArray, device):
    
    numPoints = pointArray.shape[0]
    
    M_infColumn = np.full((numPoints, 1), M_infValue, dtype = np.float32)
    noseRadiusColumn = np.full((numPoints, 1), noseRadiusValue, dtype = np.float32)
    
    inputArray = np.hstack((M_infColumn, noseRadiusColumn, pointArray)).astype(np.float32)
    
    inputTensor = torch.tensor(inputArray, dtype = torch.float32, device = device)
    
    
    return inputTensor


def sampleInletBoundaryPoints(M_infValue, noseRadiusValue, numPoints, device):
    
    yPoints = np.random.uniform(domainYMin, domainYMax, size = (numPoints, 1))
    xPoints = np.full((numPoints, 1), domainXMin, dtype = np.float32)
    
    pointArray = np.hstack((xPoints, yPoints)).astype(np.float32)
    
    
    return buildBoundaryInputTensor(M_infValue, noseRadiusValue, pointArray, device)


def sampleFarfieldBoundaryPoints(M_infValue, noseRadiusValue, numPoints, device):
    
    xPoints = np.random.uniform(domainXMin, domainXMax, size = (numPoints, 1))
    yPoints = np.full((numPoints, 1), domainYMax, dtype = np.float32)
    
    pointArray = np.hstack((xPoints, yPoints)).astype(np.float32)
    
    
    return buildBoundaryInputTensor(M_infValue, noseRadiusValue, pointArray, device)


def sampleOutletBoundaryPoints(M_infValue, noseRadiusValue, numPoints, device):
    
    yPoints = np.random.uniform(domainYMin, domainYMax, size = (numPoints, 1))
    xPoints = np.full((numPoints, 1), domainXMax, dtype = np.float32)
    
    pointArray = np.hstack((xPoints, yPoints)).astype(np.float32)
    
    
    return buildBoundaryInputTensor(M_infValue, noseRadiusValue, pointArray, device)


def sampleSymmetryBoundaryPoints(M_infValue, noseRadiusValue, numPoints, device):
    
    xPoints = np.random.uniform(domainXMin, domainXMax, size = (numPoints, 1))
    yPoints = np.full((numPoints, 1), domainYMin, dtype = np.float32)
    
    pointArray = np.hstack((xPoints, yPoints)).astype(np.float32)
    
    
    return buildBoundaryInputTensor(M_infValue, noseRadiusValue, pointArray, device)


def sampleWallBoundaryPoints(M_infValue, noseRadiusValue, device):
    
    wallPointList = []
    wallNormalList = []
    
    
    ## Rear vertical wall ##
    pointArray, normalArray = sampleLineSegment(1.0, 0.0, 1.0, -0.1, 32)
    wallPointList.append(pointArray)
    wallNormalList.append(normalArray)
    
    
    ## Horizontal body ##
    pointArray, normalArray = sampleLineSegment(0.0, 0.0, 1.0, 0.0, 64)
    wallPointList.append(pointArray)
    wallNormalList.append(normalArray)
    
    
    if noseRadiusValue == 0.0:
        
        ## Sharp nose as a single straight segment ##
        pointArray, normalArray = sampleLineSegment(circleCentreX, circleCentreY, 0.0, 0.0, 96)
        wallPointList.append(pointArray)
        wallNormalList.append(normalArray)
    
    else:
        
        geometryDict = calculateUpperTangentGeometry(noseRadiusValue)
        
        xUpperTangent, yUpperTangent = geometryDict["upperTangentPoint"]
        
        ## Nose tangent ##
        pointArray, normalArray = sampleLineSegment(xUpperTangent, yUpperTangent, 0.0, 0.0, 64)
        wallPointList.append(pointArray)
        wallNormalList.append(normalArray)
        
        ## Nose arc ##
        pointArray, normalArray = sampleArcSegment(noseRadiusValue, 96)
        wallPointList.append(pointArray)
        wallNormalList.append(normalArray)
    
    
    wallPointArray = np.vstack(wallPointList).astype(np.float32)
    wallNormalArray = np.vstack(wallNormalList).astype(np.float32)
    
    wallInputTensor = buildBoundaryInputTensor(M_infValue, noseRadiusValue, wallPointArray, device)
    wallNormalTensor = torch.tensor(wallNormalArray, dtype = torch.float32, device = device)
    
    
    return wallInputTensor, wallNormalTensor

def getUpperSurfaceY(xValues, noseRadiusValue):
    
    xValues = np.asarray(xValues, dtype = np.float64)
    
    ySurface = np.full_like(xValues, np.nan, dtype = np.float64)
    
    
    ## Rear vertical wall and horizontal body ##
    bodyMask = (xValues >= 0.0) & (xValues <= 1.0)
    ySurface[bodyMask] = 0.0
    
    
    if noseRadiusValue == 0.0:
        
        ## Sharp nose straight segment from (-0.15, -0.1) to (0.0, 0.0)
        sharpMask = (xValues >= circleCentreX) & (xValues < 0.0)
        
        sharpSlope = (0.0 - circleCentreY) / (0.0 - circleCentreX)
        ySurface[sharpMask] = circleCentreY + sharpSlope * (xValues[sharpMask] - circleCentreX)
    
    
    else:
        
        geometryDict = calculateUpperTangentGeometry(noseRadiusValue)
        
        xUpperTangent, yUpperTangent = geometryDict["upperTangentPoint"]
        thetaUpper = geometryDict["thetaUpperTangentRad"]
        
        
        ## Tangent line from upper tangent point to origin ##
        tangentMask = (xValues >= xUpperTangent) & (xValues < 0.0)
        
        tangentSlope = yUpperTangent / xUpperTangent
        ySurface[tangentMask] = tangentSlope * xValues[tangentMask]
        
        
        ## Arc from leftmost point to tangent point ##
        xLeft = circleCentreX - noseRadiusValue
        arcMask = (xValues >= xLeft) & (xValues < xUpperTangent)
        
        xArc = xValues[arcMask]
        arcInside = (noseRadiusValue ** 2) - ((xArc - circleCentreX) ** 2)
        arcInside = np.maximum(arcInside, 0.0)
        
        ySurface[arcMask] = circleCentreY + np.sqrt(arcInside)
    
    
    return ySurface

def createGeometryMask(xGrid, yGrid, noseRadiusValue):
    
    ySurface = getUpperSurfaceY(xGrid, noseRadiusValue)
    
    solidMask = np.zeros_like(xGrid, dtype = bool)
    
    
    ## Solid exists only where upper surface is defined ##
    validSurfaceMask = ~np.isnan(ySurface)
    
    ## Solid region is between symmetry line y = -0.1 and upper surface ##
    solidMask[validSurfaceMask] = (
        (yGrid[validSurfaceMask] >= domainYMin)
        & (yGrid[validSurfaceMask] <= ySurface[validSurfaceMask])
    )
    
    
    return solidMask

def applyGeometryMask(fieldGrid, solidMask):
    
    maskedGrid = fieldGrid.copy()
    maskedGrid[solidMask] = np.nan
    
    
    return maskedGrid

def interpolateCfdPressureToGrid(
    cfdFilePath,
    xGrid,
    yGrid,
    pressureColumn = 'p',
    xColumn = 'x',
    yColumn = 'y',
    interpolationMethod = 'linear'
):
    
    cfdData = pd.read_csv(cfdFilePath)
    
    requiredColumns = [xColumn, yColumn, pressureColumn]
    
    for columnName in requiredColumns:
        assert columnName in cfdData.columns, f"Missing CFD column: {columnName}"
    
    
    xValues = cfdData[xColumn].to_numpy(dtype = np.float64)
    yValues = cfdData[yColumn].to_numpy(dtype = np.float64)
    pValues = cfdData[pressureColumn].to_numpy(dtype = np.float64)
    
    sourcePoints = np.column_stack((xValues, yValues))
    targetPoints = np.column_stack((xGrid.ravel(), yGrid.ravel()))
    
    pGrid = griddata(sourcePoints, pValues, targetPoints, method = interpolationMethod)
    
    if np.any(np.isnan(pGrid)):
        
        pGridNearest = griddata(sourcePoints, pValues, targetPoints, method = 'nearest')
        pGrid = np.where(np.isnan(pGrid), pGridNearest, pGrid)
    
    
    pGrid = pGrid.reshape(xGrid.shape)
    
    
    return pGrid

def comparePreBcAndPostBcPressureFields(
    cfdFilePath,
    preBcModelPath,
    postBcModelPath,
    device,
    M_infValue,
    noseRadiusValue,
    xMin,
    xMax,
    yMin,
    yMax,
    numX,
    numY,
    pressureColumn = 'p'
):
    
    xGrid, yGrid = createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY)
    
    
    ## CFD truth in dimensional pressure ##
    cfdGrid = interpolateCfdPressureToGrid(
        cfdFilePath,
        xGrid,
        yGrid,
        pressureColumn = pressureColumn
    )
    
    
    ## Pre-BC model in dimensional pressure ##
    preBcModel = loadTrainedModel(preBcModelPath, device)
    preBcGrid = reconstructDimensionalPressureField(
        preBcModel,
        device,
        M_infValue,
        noseRadiusValue,
        xGrid,
        yGrid
    )
    
    
    ## Post-BC model in dimensional pressure ##
    postBcModel = loadTrainedModel(postBcModelPath, device)
    postBcGrid = reconstructDimensionalPressureField(
        postBcModel,
        device,
        M_infValue,
        noseRadiusValue,
        xGrid,
        yGrid
    )
    
    
    plotThreePressureFields(
        xGrid,
        yGrid,
        cfdGrid,
        preBcGrid,
        postBcGrid,
        noseRadiusValue,
        plotTitlePrefix = f"M = {M_infValue}, r = {noseRadiusValue}"
    )
    
    
    return xGrid, yGrid, cfdGrid, preBcGrid, postBcGrid

def plotThreePressureFields(
    xGrid,
    yGrid,
    cfdGrid,
    preBcGrid,
    postBcGrid,
    noseRadiusValue,
    plotTitlePrefix = "Pressure Field Comparison"
):
    
    solidMask = createGeometryMask(xGrid, yGrid, noseRadiusValue)
    
    cfdGridMasked = applyGeometryMask(cfdGrid, solidMask)
    preBcGridMasked = applyGeometryMask(preBcGrid, solidMask)
    postBcGridMasked = applyGeometryMask(postBcGrid, solidMask)
    
    vMin = np.nanmin([cfdGridMasked, preBcGridMasked, postBcGridMasked])
    vMax = np.nanmax([cfdGridMasked, preBcGridMasked, postBcGridMasked])
    
    geometryOutline = getGeometryOutlinePoints(noseRadiusValue)
    
    
    fig, axes = plt.subplots(1, 3, figsize = (18, 5), constrained_layout = True)
    
    fieldList = [
        (cfdGridMasked, "CFD"),
        (preBcGridMasked, "Pre-BC Model"),
        (postBcGridMasked, "Post-BC Model")
    ]
    
    meshHandle = None
    
    for ax, (fieldGrid, fieldTitle) in zip(axes, fieldList):
        
        meshHandle = ax.pcolormesh(
            xGrid,
            yGrid,
            fieldGrid,
            shading = 'auto',
            vmin = vMin,
            vmax = vMax,
            cmap = 'jet'
        )
        
        #ax.plot(
            #geometryOutline[:, 0],
            #geometryOutline[:, 1],
            #color = 'black',
            #linewidth = 1.5
        #)
        
        ax.set_title(f"{plotTitlePrefix} | {fieldTitle}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect('equal')
    
    
    cbar = fig.colorbar(meshHandle, ax = axes.ravel().tolist(), shrink = 0.95)
    cbar.set_label("Static Pressure [Pa]")
    
    plt.show()
    
    
    return


def plotComparisonLineCut(
    xGrid,
    yGrid,
    cfdGrid,
    preBcGrid,
    postBcGrid,
    noseRadiusValue,
    cutDirection,
    cutValue,
    plotTitle = "Pressure Line Cut Comparison"
):
    
    solidMask = createGeometryMask(xGrid, yGrid, noseRadiusValue)
    
    cfdGridMasked = applyGeometryMask(cfdGrid, solidMask)
    preBcGridMasked = applyGeometryMask(preBcGrid, solidMask)
    postBcGridMasked = applyGeometryMask(postBcGrid, solidMask)
    
    
    plt.figure(figsize = (10, 4))
    
    
    if cutDirection == 'horizontal':
        
        rowIndex = np.argmin(np.abs(yGrid[:, 0] - cutValue))
        
        xValues = xGrid[rowIndex, :]
        
        plt.plot(xValues, cfdGridMasked[rowIndex, :], label = 'CFD', linewidth = 2.0)
        plt.plot(xValues, preBcGridMasked[rowIndex, :], label = 'Pre-BC Model', linewidth = 1.5)
        plt.plot(xValues, postBcGridMasked[rowIndex, :], label = 'Post-BC Model', linewidth = 1.5)
        
        plt.xlabel("x")
        plt.ylabel("Static Pressure [Pa]")
        plt.title(f"{plotTitle} | y = {yGrid[rowIndex, 0]:.5f}")
    
    
    elif cutDirection == 'vertical':
        
        colIndex = np.argmin(np.abs(xGrid[0, :] - cutValue))
        
        yValues = yGrid[:, colIndex]
        
        plt.plot(yValues, cfdGridMasked[:, colIndex], label = 'CFD', linewidth = 2.0)
        plt.plot(yValues, preBcGridMasked[:, colIndex], label = 'Pre-BC Model', linewidth = 1.5)
        plt.plot(yValues, postBcGridMasked[:, colIndex], label = 'Post-BC Model', linewidth = 1.5)
        
        plt.xlabel("y")
        plt.ylabel("Static Pressure [Pa]")
        plt.title(f"{plotTitle} | x = {xGrid[0, colIndex]:.5f}")
    
    
    else:
        
        raise ValueError("cutDirection must be 'horizontal' or 'vertical'")
    
    
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    
    return

def createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY):
    
    xValues = np.linspace(xMin, xMax, numX)
    yValues = np.linspace(yMin, yMax, numY)
    
    xGrid, yGrid = np.meshgrid(xValues, yValues)
    
    
    return xGrid, yGrid


def buildPredictionInputs(M_infValue, noseRadiusValue, xGrid, yGrid, device):
    
    xFlat = xGrid.reshape(-1, 1)
    yFlat = yGrid.reshape(-1, 1)
    
    numPoints = xFlat.shape[0]
    
    M_infColumn = np.full((numPoints, 1), M_infValue, dtype = np.float32)
    noseRadiusColumn = np.full((numPoints, 1), noseRadiusValue, dtype = np.float32)
    
    inputArray = np.hstack((M_infColumn, noseRadiusColumn, xFlat, yFlat)).astype(np.float32)
    
    inputTensor = torch.tensor(inputArray, dtype = torch.float32, device = device)
    
    
    return inputTensor


def reconstructPressureField(model, inputTensor, gridShape):
    
    model.eval()
    
    with torch.no_grad():
        
        predictions = model(inputTensor)
        pPred = predictions[:, 0].detach().cpu().numpy()
    
    
    pGrid = pPred.reshape(gridShape)
    
    
    return pGrid

def reconstructDimensionalPressureField(model, device, M_infValue, noseRadiusValue, xGrid, yGrid):
    
    inputTensor = buildPredictionInputs(M_infValue, noseRadiusValue, xGrid, yGrid, device)
    
    pScaledGrid = reconstructPressureField(model, inputTensor, xGrid.shape)
    
    pDimensionalGrid = convertScaledPressureToDimensional(pScaledGrid, M_infValue)
    
    
    return pDimensionalGrid

def convertScaledPressureToDimensional(pScaledGrid, M_infValue):
    
    U_infValue = M_infValue * aInf
    
    pDimensionalGrid = pScaledGrid * rhoInf * (U_infValue ** 2)
    
    
    return pDimensionalGrid

def getGeometryOutlinePoints(noseRadiusValue, numTangentPoints = 100, numArcPoints = 200):
    
    outlinePointList = []
    
    
    ## Rear vertical wall ##
    rearX = np.linspace(1.0, 1.0, 40)
    rearY = np.linspace(-0.1, 0.0, 40)
    outlinePointList.append(np.column_stack((rearX, rearY)))
    
    
    ## Horizontal body ##
    bodyX = np.linspace(0.0, 1.0, 120)
    bodyY = np.linspace(0.0, 0.0, 120)
    outlinePointList.append(np.column_stack((bodyX, bodyY)))
    
    
    if noseRadiusValue == 0.0:
        
        ## Sharp nose straight segment ##
        sharpX = np.linspace(circleCentreX, 0.0, 160)
        sharpY = np.linspace(circleCentreY, 0.0, 160)
        outlinePointList.append(np.column_stack((sharpX, sharpY)))
    
    else:
        
        geometryDict = calculateUpperTangentGeometry(noseRadiusValue)
        
        xUpperTangent, yUpperTangent = geometryDict["upperTangentPoint"]
        thetaUpper = geometryDict["thetaUpperTangentRad"]
        thetaLeft = geometryDict["thetaLeftRad"]
        
        
        ## Tangent line from tangent point to origin ##
        tangentX = np.linspace(xUpperTangent, 0.0, numTangentPoints)
        tangentY = np.linspace(yUpperTangent, 0.0, numTangentPoints)
        outlinePointList.append(np.column_stack((tangentX, tangentY)))
        
        
        ## Arc from leftmost point to tangent point ##
        thetaValues = np.linspace(thetaLeft, thetaUpper, numArcPoints)
        arcX = circleCentreX + noseRadiusValue * np.cos(thetaValues)
        arcY = circleCentreY + noseRadiusValue * np.sin(thetaValues)
        outlinePointList.append(np.column_stack((arcX, arcY)))
    
    
    outlinePoints = np.vstack(outlinePointList)
    
    
    return outlinePoints


class PinnModel(nn.Module):
    
    def __init__(self, inputSize = 4, outputSize = 5, hiddenSize = 128, numHiddenLayers = 6):
        
        super().__init__()
        
        self.inputLayer = nn.Linear(inputSize, hiddenSize)
        
        self.hiddenLayers = nn.ModuleList([
            nn.Linear(hiddenSize, hiddenSize) for _ in range(numHiddenLayers)
        ])
        
        self.outputLayer = nn.Linear(hiddenSize, outputSize)
        
        self.activation = nn.Tanh()
    
    
    def forward(self, x):
        
        x = self.activation(self.inputLayer(x))
        
        for hiddenLayer in self.hiddenLayers:
            x = self.activation(hiddenLayer(x))
        
        x = self.outputLayer(x)
        
        
        return x

def initialiseModel(device):
    
    model = PinnModel(
        inputSize = 4,
        outputSize = 5,
        hiddenSize = 128,
        numHiddenLayers = 6
    ).to(device)
    
    
    return model

def initialiseLossFunction():
    
    lossFunction = torch.nn.MSELoss()
    
    
    return lossFunction

def initialiseOptimiser(model, learningRate):
    
    optimiser = torch.optim.Adam(model.parameters(), lr = learningRate)
    
    
    return optimiser

def loadTrainedModel(modelPath, device):
    
    model = initialiseModel(device)
    
    model.load_state_dict(torch.load(modelPath, map_location = device))
    
    model.eval()
    
    
    return model

def evaluateModelError(model, inputTensor, targetTensor):
    
    model.eval()
    
    with torch.no_grad():
        
        predictions = model(inputTensor)
        
        error = predictions - targetTensor
        
        mse = torch.mean(error**2, dim=0)
        
        print("\n## Per-variable MSE ##")
        print(f"p   MSE: {mse[0].item()}")
        print(f"T   MSE: {mse[1].item()}")
        print(f"rho MSE: {mse[2].item()}")
        print(f"u   MSE: {mse[3].item()}")
        print(f"v   MSE: {mse[4].item()}")

def unpackModelOutputs(predictions):
    
    p = predictions[:, 0:1]
    T = predictions[:, 1:2]
    rho = predictions[:, 2:3]
    u = predictions[:, 3:4]
    v = predictions[:, 4:5]
    
    
    return p, T, rho, u, v

def computeGradient(outputField, inputTensor):
    
    gradient = torch.autograd.grad(
        outputs = outputField,
        inputs = inputTensor,
        grad_outputs = torch.ones_like(outputField),
        create_graph = True,
        retain_graph = True
    )[0]
    
    
    return gradient

def computePhysicsResiduals(model, batchInputs):
    
    ## Enable gradients on the inputs for autograd ##
    batchInputsGrad = batchInputs.clone().detach().requires_grad_(True)
    
    
    ## Forward pass ##
    predictions = model(batchInputsGrad)
    
    p, T, rho, u, v = unpackModelOutputs(predictions)
    
    
    ## Inputs ##
    M_inf = batchInputsGrad[:, 0:1]
    
    
    ## Conservative-like flux terms ##
    rhoU = rho * u
    rhoV = rho * v
    
    rhoUU_plus_p = rho * (u ** 2) + p
    rhoUV = rho * u * v
    rhoVV_plus_p = rho * (v ** 2) + p
    
    
    ## Gradients ##
    gradRhoU = computeGradient(rhoU, batchInputsGrad)
    gradRhoV = computeGradient(rhoV, batchInputsGrad)
    
    gradRhoUU_plus_p = computeGradient(rhoUU_plus_p, batchInputsGrad)
    gradRhoUV = computeGradient(rhoUV, batchInputsGrad)
    gradRhoVV_plus_p = computeGradient(rhoVV_plus_p, batchInputsGrad)
    
    
    ## Extract x and y derivatives ##
    dRhoU_dx = gradRhoU[:, 2:3]
    dRhoV_dy = gradRhoV[:, 3:4]
    
    dRhoUU_plus_p_dx = gradRhoUU_plus_p[:, 2:3]
    dRhoUV_dy = gradRhoUV[:, 3:4]
    
    dRhoUV_dx = gradRhoUV[:, 2:3]
    dRhoVV_plus_p_dy = gradRhoVV_plus_p[:, 3:4]
    
    
    ## Residuals ##
    residualEOS = p - (rho * T) / (gammaAir * (M_inf ** 2))
    
    residualContinuity = dRhoU_dx + dRhoV_dy
    
    residualMomentumX = dRhoUU_plus_p_dx + dRhoUV_dy
    
    residualMomentumY = dRhoUV_dx + dRhoVV_plus_p_dy
    
    
    return residualEOS, residualContinuity, residualMomentumX, residualMomentumY

def computeFreestreamPressureTarget(M_infTensor):
    
    pTarget = 1.0 / (gammaAir * (M_infTensor ** 2))
    
    
    return pTarget


def computeFreestreamBoundaryLoss(model, boundaryInputs):
    
    predictions = model(boundaryInputs)
    
    pPred, TPred, rhoPred, uPred, vPred = unpackModelOutputs(predictions)
    
    M_inf = boundaryInputs[:, 0:1]
    
    pTarget = computeFreestreamPressureTarget(M_inf)
    TTarget = torch.ones_like(TPred)
    rhoTarget = torch.ones_like(rhoPred)
    uTarget = torch.ones_like(uPred)
    vTarget = torch.zeros_like(vPred)
    
    
    loss = (
        torch.mean((pPred - pTarget) ** 2)
        + torch.mean((TPred - TTarget) ** 2)
        + torch.mean((rhoPred - rhoTarget) ** 2)
        + torch.mean((uPred - uTarget) ** 2)
        + torch.mean((vPred - vTarget) ** 2)
    )
    
    
    return loss


def computeOutletBoundaryLoss(model, boundaryInputs):
    
    predictions = model(boundaryInputs)
    
    pPred, TPred, rhoPred, uPred, vPred = unpackModelOutputs(predictions)
    
    M_inf = boundaryInputs[:, 0:1]
    
    pTarget = computeFreestreamPressureTarget(M_inf)
    
    
    loss = torch.mean((pPred - pTarget) ** 2)
    
    
    return loss


def computeSymmetryBoundaryLoss(model, boundaryInputs):
    
    predictions = model(boundaryInputs)
    
    pPred, TPred, rhoPred, uPred, vPred = unpackModelOutputs(predictions)
    
    loss = torch.mean(vPred ** 2)
    
    
    return loss


def computeWallBoundaryLoss(model, wallInputs, wallNormals):
    
    predictions = model(wallInputs)
    
    pPred, TPred, rhoPred, uPred, vPred = unpackModelOutputs(predictions)
    
    nx = wallNormals[:, 0:1]
    ny = wallNormals[:, 1:2]
    
    normalVelocity = (uPred * nx) + (vPred * ny)
    
    loss = torch.mean(normalVelocity ** 2)
    
    
    return loss

def sampleBoundaryBatchesFromDataBatch(batchInputs, device):
    
    uniqueConditions = torch.unique(batchInputs[:, 0:2], dim = 0).detach().cpu().numpy()
    
    inletInputList = []
    farfieldInputList = []
    outletInputList = []
    symmetryInputList = []
    wallInputList = []
    wallNormalList = []
    
    
    for condition in uniqueConditions:
        
        M_infValue = float(condition[0])
        noseRadiusValue = float(condition[1])
        
        inletInputs = sampleInletBoundaryPoints(M_infValue, noseRadiusValue, 32, device)
        farfieldInputs = sampleFarfieldBoundaryPoints(M_infValue, noseRadiusValue, 32, device)
        outletInputs = sampleOutletBoundaryPoints(M_infValue, noseRadiusValue, 32, device)
        symmetryInputs = sampleSymmetryBoundaryPoints(M_infValue, noseRadiusValue, 32, device)
        wallInputs, wallNormals = sampleWallBoundaryPoints(M_infValue, noseRadiusValue, device)
        
        inletInputList.append(inletInputs)
        farfieldInputList.append(farfieldInputs)
        outletInputList.append(outletInputs)
        symmetryInputList.append(symmetryInputs)
        wallInputList.append(wallInputs)
        wallNormalList.append(wallNormals)
    
    
    inletInputTensor = torch.cat(inletInputList, dim = 0)
    farfieldInputTensor = torch.cat(farfieldInputList, dim = 0)
    outletInputTensor = torch.cat(outletInputList, dim = 0)
    symmetryInputTensor = torch.cat(symmetryInputList, dim = 0)
    wallInputTensor = torch.cat(wallInputList, dim = 0)
    wallNormalTensor = torch.cat(wallNormalList, dim = 0)
    
    
    return (
        inletInputTensor,
        farfieldInputTensor,
        outletInputTensor,
        symmetryInputTensor,
        wallInputTensor,
        wallNormalTensor
    )

def debugPhysicsResiduals(model, inputTensor, device, batchSize = 2048, useMomentum = False):
    
    model.eval()
    
    batchInputs = inputTensor[:batchSize].to(device)
    
    
    residualEOS, residualContinuity, residualMomentumX, residualMomentumY = computePhysicsResiduals(
        model,
        batchInputs
    )
    
    
    eosLoss = torch.mean(residualEOS ** 2)
    continuityLoss = torch.mean(residualContinuity ** 2)
    momentumXLoss = torch.mean(residualMomentumX ** 2)
    momentumYLoss = torch.mean(residualMomentumY ** 2)
    
    
    if useMomentum == False:
        totalPhysicsLoss = eosLoss + continuityLoss
    else:
        totalPhysicsLoss = eosLoss + continuityLoss + momentumXLoss + momentumYLoss
    
    
    print("\n## Physics Residual Debug Check ##")
    print(f"Batch shape: {batchInputs.shape}")
    print(f"Total physics loss: {totalPhysicsLoss.item()}")
    print(f"EOS loss: {eosLoss.item()}")
    print(f"Continuity loss: {continuityLoss.item()}")
    print(f"Momentum X loss: {momentumXLoss.item()}")
    print(f"Momentum Y loss: {momentumYLoss.item()}")
    
    
    return

def runTrainingEpoch(model, inputTensor, targetTensor, lossFunction, optimiser, batchSize):
    
    model.train()
    
    numSamples = inputTensor.shape[0]
    shuffledIndices = torch.randperm(numSamples, device = inputTensor.device)
    
    runningLoss = 0.0
    
    
    for startIndex in range(0, numSamples, batchSize):
        
        endIndex = min(startIndex + batchSize, numSamples)
        batchIndices = shuffledIndices[startIndex:endIndex]
        
        batchInputs = inputTensor[batchIndices]
        batchTargets = targetTensor[batchIndices]
        
        
        optimiser.zero_grad()
        
        predictions = model(batchInputs)
        loss = lossFunction(predictions, batchTargets)
        
        loss.backward()
        optimiser.step()
        
        
        currentBatchSize = batchInputs.size(0)
        runningLoss += loss.item() * currentBatchSize
    
    
    epochLoss = runningLoss / numSamples
    
    
    return epochLoss

def runValidationEpoch(model, inputTensor, targetTensor, lossFunction, batchSize):
    
    model.eval()
    
    numSamples = inputTensor.shape[0]
    runningLoss = 0.0
    
    
    with torch.no_grad():
        
        for startIndex in range(0, numSamples, batchSize):
            
            endIndex = min(startIndex + batchSize, numSamples)
            
            batchInputs = inputTensor[startIndex:endIndex]
            batchTargets = targetTensor[startIndex:endIndex]
            
            predictions = model(batchInputs)
            loss = lossFunction(predictions, batchTargets)
            
            
            currentBatchSize = batchInputs.size(0)
            runningLoss += loss.item() * currentBatchSize
    
    
    epochLoss = runningLoss / numSamples
    
    
    return epochLoss

def trainSupervisedModel(
    model,
    trainInputTensor,
    trainTargetTensor,
    valInputTensor,
    valTargetTensor,
    lossFunction,
    optimiser,
    batchSize,
    numEpochs,
    bestModelPath
):
    
    trainLossHistory = []
    valLossHistory = []
    
    bestValLoss = float("inf")
    
    
    for epoch in range(0, numEpochs):
        
        trainStartTime = time.perf_counter()
        
        trainLoss = runTrainingEpoch(
            model,
            trainInputTensor,
            trainTargetTensor,
            lossFunction,
            optimiser,
            batchSize
        )
        
        trainEndTime = time.perf_counter()
        
        
        valStartTime = time.perf_counter()
        
        valLoss = runValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            lossFunction,
            batchSize
        )
        
        valEndTime = time.perf_counter()
        
        
        trainLossHistory.append(trainLoss)
        valLossHistory.append(valLoss)
        
        
        if valLoss < bestValLoss:
            bestValLoss = valLoss
            torch.save(model.state_dict(), bestModelPath)
        
        
        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Loss = {trainLoss:.8f} | "
            f"Val Loss = {valLoss:.8f} | "
            f"Train Time = {trainEndTime - trainStartTime:.2f}s | "
            f"Val Time = {valEndTime - valStartTime:.2f}s"
        )
    
    
    return trainLossHistory, valLossHistory

def computeCombinedLoss(
    model,
    batchInputs,
    batchTargets,
    dataLossFunction,
    lambdaData,
    lambdaEOS,
    lambdaContinuity
):
    
    predictions = model(batchInputs)
    
    dataLoss = dataLossFunction(predictions, batchTargets)
    
    
    residualEOS, residualContinuity, residualMomentumX, residualMomentumY = computePhysicsResiduals(
        model,
        batchInputs
    )
    
    eosLoss = torch.mean(residualEOS ** 2)
    continuityLoss = torch.mean(residualContinuity ** 2)
    
    
    totalLoss = (
        (lambdaData * dataLoss)
        + (lambdaEOS * eosLoss)
        + (lambdaContinuity * continuityLoss)
    )
    
    
    return totalLoss, dataLoss, eosLoss, continuityLoss


def runPinnTrainingEpoch(
    model,
    inputTensor,
    targetTensor,
    dataLossFunction,
    optimiser,
    batchSize,
    lambdaData,
    lambdaEOS,
    lambdaContinuity
):
    
    model.train()
    
    numSamples = inputTensor.shape[0]
    shuffledIndices = torch.randperm(numSamples, device = inputTensor.device)
    
    
    runningTotalLoss = 0.0
    runningDataLoss = 0.0
    runningEOSLoss = 0.0
    runningContinuityLoss = 0.0
    
    
    for startIndex in range(0, numSamples, batchSize):
        
        endIndex = min(startIndex + batchSize, numSamples)
        batchIndices = shuffledIndices[startIndex:endIndex]
        
        batchInputs = inputTensor[batchIndices]
        batchTargets = targetTensor[batchIndices]
        
        
        optimiser.zero_grad()
        
        totalLoss, dataLoss, eosLoss, continuityLoss = computeCombinedLoss(
            model,
            batchInputs,
            batchTargets,
            dataLossFunction,
            lambdaData,
            lambdaEOS,
            lambdaContinuity
        )
        
        totalLoss.backward()
        optimiser.step()
        
        
        currentBatchSize = batchInputs.size(0)
        
        runningTotalLoss += totalLoss.item() * currentBatchSize
        runningDataLoss += dataLoss.item() * currentBatchSize
        runningEOSLoss += eosLoss.item() * currentBatchSize
        runningContinuityLoss += continuityLoss.item() * currentBatchSize
    
    
    epochTotalLoss = runningTotalLoss / numSamples
    epochDataLoss = runningDataLoss / numSamples
    epochEOSLoss = runningEOSLoss / numSamples
    epochContinuityLoss = runningContinuityLoss / numSamples
    
    
    return epochTotalLoss, epochDataLoss, epochEOSLoss, epochContinuityLoss


def runPinnValidationEpoch(model, inputTensor, targetTensor, dataLossFunction, batchSize):
    
    model.eval()
    
    numSamples = inputTensor.shape[0]
    runningDataLoss = 0.0
    
    
    with torch.no_grad():
        
        for startIndex in range(0, numSamples, batchSize):
            
            endIndex = min(startIndex + batchSize, numSamples)
            
            batchInputs = inputTensor[startIndex:endIndex]
            batchTargets = targetTensor[startIndex:endIndex]
            
            predictions = model(batchInputs)
            dataLoss = dataLossFunction(predictions, batchTargets)
            
            
            currentBatchSize = batchInputs.size(0)
            runningDataLoss += dataLoss.item() * currentBatchSize
    
    
    epochDataLoss = runningDataLoss / numSamples
    
    
    return epochDataLoss


def trainFirstPinnStage(
    model,
    trainInputTensor,
    trainTargetTensor,
    valInputTensor,
    valTargetTensor,
    dataLossFunction,
    optimiser,
    batchSize,
    numEpochs,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    bestModelPath
):
    
    trainTotalLossHistory = []
    trainDataLossHistory = []
    trainEOSLossHistory = []
    trainContinuityLossHistory = []
    valDataLossHistory = []
    
    bestValDataLoss = float("inf")
    
    
    for epoch in range(0, numEpochs):
        
        trainStartTime = time.perf_counter()
        
        trainTotalLoss, trainDataLoss, trainEOSLoss, trainContinuityLoss = runPinnTrainingEpoch(
            model,
            trainInputTensor,
            trainTargetTensor,
            dataLossFunction,
            optimiser,
            batchSize,
            lambdaData,
            lambdaEOS,
            lambdaContinuity
        )
        
        trainEndTime = time.perf_counter()
        
        
        valStartTime = time.perf_counter()
        
        valDataLoss = runPinnValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            batchSize
        )
        
        valEndTime = time.perf_counter()
        
        
        trainTotalLossHistory.append(trainTotalLoss)
        trainDataLossHistory.append(trainDataLoss)
        trainEOSLossHistory.append(trainEOSLoss)
        trainContinuityLossHistory.append(trainContinuityLoss)
        valDataLossHistory.append(valDataLoss)
        
        
        if valDataLoss < bestValDataLoss:
            bestValDataLoss = valDataLoss
            torch.save(model.state_dict(), bestModelPath)
        
        
        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Total = {trainTotalLoss:.8f} | "
            f"Train Data = {trainDataLoss:.8f} | "
            f"Train EOS = {trainEOSLoss:.8f} | "
            f"Train Cont = {trainContinuityLoss:.8f} | "
            f"Val Data = {valDataLoss:.8f} | "
            f"Train Time = {trainEndTime - trainStartTime:.2f}s | "
            f"Val Time = {valEndTime - valStartTime:.2f}s"
        )
    
    
    return (
        trainTotalLossHistory,
        trainDataLossHistory,
        trainEOSLossHistory,
        trainContinuityLossHistory,
        valDataLossHistory
    )

def computeCombinedLossStageTwo(
    model,
    batchInputs,
    batchTargets,
    dataLossFunction,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    lambdaMomentumX,
    lambdaMomentumY
):
    
    predictions = model(batchInputs)
    
    dataLoss = dataLossFunction(predictions, batchTargets)
    
    
    residualEOS, residualContinuity, residualMomentumX, residualMomentumY = computePhysicsResiduals(
        model,
        batchInputs
    )
    
    eosLoss = torch.mean(residualEOS ** 2)
    continuityLoss = torch.mean(residualContinuity ** 2)
    momentumXLoss = torch.mean(residualMomentumX ** 2)
    momentumYLoss = torch.mean(residualMomentumY ** 2)
    
    
    totalLoss = (
        (lambdaData * dataLoss)
        + (lambdaEOS * eosLoss)
        + (lambdaContinuity * continuityLoss)
        + (lambdaMomentumX * momentumXLoss)
        + (lambdaMomentumY * momentumYLoss)
    )
    
    
    return totalLoss, dataLoss, eosLoss, continuityLoss, momentumXLoss, momentumYLoss

def computeCombinedLossWithBC(
    model,
    batchInputs,
    batchTargets,
    dataLossFunction,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    lambdaMomentumX,
    lambdaMomentumY,
    lambdaInlet,
    lambdaFarfield,
    lambdaOutlet,
    lambdaSymmetry,
    lambdaWall,
    device
):
    
    predictions = model(batchInputs)
    
    dataLoss = dataLossFunction(predictions, batchTargets)
    
    
    residualEOS, residualContinuity, residualMomentumX, residualMomentumY = computePhysicsResiduals(
        model,
        batchInputs
    )
    
    eosLoss = torch.mean(residualEOS ** 2)
    continuityLoss = torch.mean(residualContinuity ** 2)
    momentumXLoss = torch.mean(residualMomentumX ** 2)
    momentumYLoss = torch.mean(residualMomentumY ** 2)
    
    
    (
        inletInputs,
        farfieldInputs,
        outletInputs,
        symmetryInputs,
        wallInputs,
        wallNormals
    ) = sampleBoundaryBatchesFromDataBatch(batchInputs, device)
    
    
    inletLoss = computeFreestreamBoundaryLoss(model, inletInputs)
    farfieldLoss = computeFreestreamBoundaryLoss(model, farfieldInputs)
    outletLoss = computeOutletBoundaryLoss(model, outletInputs)
    symmetryLoss = computeSymmetryBoundaryLoss(model, symmetryInputs)
    wallLoss = computeWallBoundaryLoss(model, wallInputs, wallNormals)
    
    
    totalLoss = (
        (lambdaData * dataLoss)
        + (lambdaEOS * eosLoss)
        + (lambdaContinuity * continuityLoss)
        + (lambdaMomentumX * momentumXLoss)
        + (lambdaMomentumY * momentumYLoss)
        + (lambdaInlet * inletLoss)
        + (lambdaFarfield * farfieldLoss)
        + (lambdaOutlet * outletLoss)
        + (lambdaSymmetry * symmetryLoss)
        + (lambdaWall * wallLoss)
    )
    
    
    return (
        totalLoss,
        dataLoss,
        eosLoss,
        continuityLoss,
        momentumXLoss,
        momentumYLoss,
        inletLoss,
        farfieldLoss,
        outletLoss,
        symmetryLoss,
        wallLoss
    )

def runPinnTrainingEpochStageTwo(
    model,
    inputTensor,
    targetTensor,
    dataLossFunction,
    optimiser,
    batchSize,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    lambdaMomentumX,
    lambdaMomentumY
):
    
    model.train()
    
    numSamples = inputTensor.shape[0]
    shuffledIndices = torch.randperm(numSamples, device = inputTensor.device)
    
    
    runningTotalLoss = 0.0
    runningDataLoss = 0.0
    runningEOSLoss = 0.0
    runningContinuityLoss = 0.0
    runningMomentumXLoss = 0.0
    runningMomentumYLoss = 0.0
    
    
    for startIndex in range(0, numSamples, batchSize):
        
        endIndex = min(startIndex + batchSize, numSamples)
        batchIndices = shuffledIndices[startIndex:endIndex]
        
        batchInputs = inputTensor[batchIndices]
        batchTargets = targetTensor[batchIndices]
        
        
        optimiser.zero_grad()
        
        totalLoss, dataLoss, eosLoss, continuityLoss, momentumXLoss, momentumYLoss = computeCombinedLossStageTwo(
            model,
            batchInputs,
            batchTargets,
            dataLossFunction,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            lambdaMomentumX,
            lambdaMomentumY
        )
        
        totalLoss.backward()
        optimiser.step()
        
        
        currentBatchSize = batchInputs.size(0)
        
        runningTotalLoss += totalLoss.item() * currentBatchSize
        runningDataLoss += dataLoss.item() * currentBatchSize
        runningEOSLoss += eosLoss.item() * currentBatchSize
        runningContinuityLoss += continuityLoss.item() * currentBatchSize
        runningMomentumXLoss += momentumXLoss.item() * currentBatchSize
        runningMomentumYLoss += momentumYLoss.item() * currentBatchSize
    
    
    epochTotalLoss = runningTotalLoss / numSamples
    epochDataLoss = runningDataLoss / numSamples
    epochEOSLoss = runningEOSLoss / numSamples
    epochContinuityLoss = runningContinuityLoss / numSamples
    epochMomentumXLoss = runningMomentumXLoss / numSamples
    epochMomentumYLoss = runningMomentumYLoss / numSamples
    
    
    return (
        epochTotalLoss,
        epochDataLoss,
        epochEOSLoss,
        epochContinuityLoss,
        epochMomentumXLoss,
        epochMomentumYLoss
    )

def trainSecondPinnStage(
    model,
    trainInputTensor,
    trainTargetTensor,
    valInputTensor,
    valTargetTensor,
    dataLossFunction,
    optimiser,
    batchSize,
    numEpochs,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    lambdaMomentumX,
    lambdaMomentumY,
    bestModelPath
):
    
    trainTotalLossHistory = []
    trainDataLossHistory = []
    trainEOSLossHistory = []
    trainContinuityLossHistory = []
    trainMomentumXLossHistory = []
    trainMomentumYLossHistory = []
    valDataLossHistory = []
    
    bestValDataLoss = float("inf")
    
    
    for epoch in range(0, numEpochs):
        
        trainStartTime = time.perf_counter()
        
        (
            trainTotalLoss,
            trainDataLoss,
            trainEOSLoss,
            trainContinuityLoss,
            trainMomentumXLoss,
            trainMomentumYLoss
        ) = runPinnTrainingEpochStageTwo(
            model,
            trainInputTensor,
            trainTargetTensor,
            dataLossFunction,
            optimiser,
            batchSize,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            lambdaMomentumX,
            lambdaMomentumY
        )
        
        trainEndTime = time.perf_counter()
        
        
        valStartTime = time.perf_counter()
        
        valDataLoss = runPinnValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            batchSize
        )
        
        valEndTime = time.perf_counter()
        
        
        trainTotalLossHistory.append(trainTotalLoss)
        trainDataLossHistory.append(trainDataLoss)
        trainEOSLossHistory.append(trainEOSLoss)
        trainContinuityLossHistory.append(trainContinuityLoss)
        trainMomentumXLossHistory.append(trainMomentumXLoss)
        trainMomentumYLossHistory.append(trainMomentumYLoss)
        valDataLossHistory.append(valDataLoss)
        
        
        if valDataLoss < bestValDataLoss:
            bestValDataLoss = valDataLoss
            torch.save(model.state_dict(), bestModelPath)
        
        
        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Total = {trainTotalLoss:.8f} | "
            f"Train Data = {trainDataLoss:.8f} | "
            f"Train EOS = {trainEOSLoss:.8f} | "
            f"Train Cont = {trainContinuityLoss:.8f} | "
            f"Train MomX = {trainMomentumXLoss:.8f} | "
            f"Train MomY = {trainMomentumYLoss:.8f} | "
            f"Val Data = {valDataLoss:.8f} | "
            f"Train Time = {trainEndTime - trainStartTime:.2f}s | "
            f"Val Time = {valEndTime - valStartTime:.2f}s"
        )
    
    
    return (
        trainTotalLossHistory,
        trainDataLossHistory,
        trainEOSLossHistory,
        trainContinuityLossHistory,
        trainMomentumXLossHistory,
        trainMomentumYLossHistory,
        valDataLossHistory
    )

def runBoundaryFineTuneEpoch(
    model,
    inputTensor,
    targetTensor,
    dataLossFunction,
    optimiser,
    batchSize,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    lambdaMomentumX,
    lambdaMomentumY,
    lambdaInlet,
    lambdaFarfield,
    lambdaOutlet,
    lambdaSymmetry,
    lambdaWall,
    device
):
    
    model.train()
    
    numSamples = inputTensor.shape[0]
    shuffledIndices = torch.randperm(numSamples, device = inputTensor.device)
    
    
    runningTotalLoss = 0.0
    runningDataLoss = 0.0
    runningEOSLoss = 0.0
    runningContinuityLoss = 0.0
    runningMomentumXLoss = 0.0
    runningMomentumYLoss = 0.0
    runningInletLoss = 0.0
    runningFarfieldLoss = 0.0
    runningOutletLoss = 0.0
    runningSymmetryLoss = 0.0
    runningWallLoss = 0.0
    
    
    for startIndex in range(0, numSamples, batchSize):
        
        endIndex = min(startIndex + batchSize, numSamples)
        batchIndices = shuffledIndices[startIndex:endIndex]
        
        batchInputs = inputTensor[batchIndices]
        batchTargets = targetTensor[batchIndices]
        
        
        optimiser.zero_grad()
        
        (
            totalLoss,
            dataLoss,
            eosLoss,
            continuityLoss,
            momentumXLoss,
            momentumYLoss,
            inletLoss,
            farfieldLoss,
            outletLoss,
            symmetryLoss,
            wallLoss
        ) = computeCombinedLossWithBC(
            model,
            batchInputs,
            batchTargets,
            dataLossFunction,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            lambdaMomentumX,
            lambdaMomentumY,
            lambdaInlet,
            lambdaFarfield,
            lambdaOutlet,
            lambdaSymmetry,
            lambdaWall,
            device
        )
        
        totalLoss.backward()
        optimiser.step()
        
        
        currentBatchSize = batchInputs.size(0)
        
        runningTotalLoss += totalLoss.item() * currentBatchSize
        runningDataLoss += dataLoss.item() * currentBatchSize
        runningEOSLoss += eosLoss.item() * currentBatchSize
        runningContinuityLoss += continuityLoss.item() * currentBatchSize
        runningMomentumXLoss += momentumXLoss.item() * currentBatchSize
        runningMomentumYLoss += momentumYLoss.item() * currentBatchSize
        runningInletLoss += inletLoss.item() * currentBatchSize
        runningFarfieldLoss += farfieldLoss.item() * currentBatchSize
        runningOutletLoss += outletLoss.item() * currentBatchSize
        runningSymmetryLoss += symmetryLoss.item() * currentBatchSize
        runningWallLoss += wallLoss.item() * currentBatchSize
    
    
    epochTotalLoss = runningTotalLoss / numSamples
    epochDataLoss = runningDataLoss / numSamples
    epochEOSLoss = runningEOSLoss / numSamples
    epochContinuityLoss = runningContinuityLoss / numSamples
    epochMomentumXLoss = runningMomentumXLoss / numSamples
    epochMomentumYLoss = runningMomentumYLoss / numSamples
    epochInletLoss = runningInletLoss / numSamples
    epochFarfieldLoss = runningFarfieldLoss / numSamples
    epochOutletLoss = runningOutletLoss / numSamples
    epochSymmetryLoss = runningSymmetryLoss / numSamples
    epochWallLoss = runningWallLoss / numSamples
    
    
    return (
        epochTotalLoss,
        epochDataLoss,
        epochEOSLoss,
        epochContinuityLoss,
        epochMomentumXLoss,
        epochMomentumYLoss,
        epochInletLoss,
        epochFarfieldLoss,
        epochOutletLoss,
        epochSymmetryLoss,
        epochWallLoss
    )


def trainBoundaryFineTuneStage(
    model,
    trainInputTensor,
    trainTargetTensor,
    valInputTensor,
    valTargetTensor,
    dataLossFunction,
    optimiser,
    batchSize,
    numEpochs,
    lambdaData,
    lambdaEOS,
    lambdaContinuity,
    lambdaMomentumX,
    lambdaMomentumY,
    lambdaInlet,
    lambdaFarfield,
    lambdaOutlet,
    lambdaSymmetry,
    lambdaWall,
    bestModelPath,
    device
):
    
    bestValDataLoss = float("inf")
    
    
    for epoch in range(0, numEpochs):
        
        trainStartTime = time.perf_counter()
        
        (
            trainTotalLoss,
            trainDataLoss,
            trainEOSLoss,
            trainContinuityLoss,
            trainMomentumXLoss,
            trainMomentumYLoss,
            trainInletLoss,
            trainFarfieldLoss,
            trainOutletLoss,
            trainSymmetryLoss,
            trainWallLoss
        ) = runBoundaryFineTuneEpoch(
            model,
            trainInputTensor,
            trainTargetTensor,
            dataLossFunction,
            optimiser,
            batchSize,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            lambdaMomentumX,
            lambdaMomentumY,
            lambdaInlet,
            lambdaFarfield,
            lambdaOutlet,
            lambdaSymmetry,
            lambdaWall,
            device
        )
        
        trainEndTime = time.perf_counter()
        
        
        valStartTime = time.perf_counter()
        
        valDataLoss = runPinnValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            batchSize
        )
        
        valEndTime = time.perf_counter()
        
        
        if valDataLoss < bestValDataLoss:
            bestValDataLoss = valDataLoss
            torch.save(model.state_dict(), bestModelPath)
        
        
        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Total = {trainTotalLoss:.8f} | "
            f"Train Data = {trainDataLoss:.8f} | "
            f"Train EOS = {trainEOSLoss:.8f} | "
            f"Train Cont = {trainContinuityLoss:.8f} | "
            f"Train MomX = {trainMomentumXLoss:.8f} | "
            f"Train MomY = {trainMomentumYLoss:.8f} | "
            f"Train Inlet = {trainInletLoss:.8f} | "
            f"Train Far = {trainFarfieldLoss:.8f} | "
            f"Train Out = {trainOutletLoss:.8f} | "
            f"Train Sym = {trainSymmetryLoss:.8f} | "
            f"Train Wall = {trainWallLoss:.8f} | "
            f"Val Data = {valDataLoss:.8f} | "
            f"Train Time = {trainEndTime - trainStartTime:.2f}s | "
            f"Val Time = {valEndTime - valStartTime:.2f}s"
        )
    
    
    return

def main(
    runSupervisedTraining = False,
    runFirstPinnStage = False,
    runSecondPinnStage = False,
    runBoundaryFineTune = False,
    runEvaluation = False,
    runComparison = False
):
    
    
    device = getTorchDevice()
    
    print(f"Using device: {device}")
    
    
    ## Load corrected scaled datasets ##
    trainData, valData, testData = loadScaledDatasets(trainFilePath, valFilePath, testFilePath)
    
    
    ## Prepare tensors ##
    trainInputDf, trainTargetDf, trainInputTensor, trainTargetTensor = preparePinnData(trainData, device)
    valInputDf, valTargetDf, valInputTensor, valTargetTensor = preparePinnData(valData, device)
    testInputDf, testTargetDf, testInputTensor, testTargetTensor = preparePinnData(testData, device)
    
    
    ## -------- SUPERVISED TRAINING -------- ##
    if runSupervisedTraining:
        
        print("\n## Running Supervised Training ##")
        
        model = initialiseModel(device)
        
        batchSize = 65536
        learningRate = 1e-3
        numEpochs = 75
        
        bestModelPath = writePath + "\\best_supervised_model_corrected.pt"
        
        lossFunction = initialiseLossFunction()
        optimiser = initialiseOptimiser(model, learningRate)
        
        trainLossHistory, valLossHistory = trainSupervisedModel(
            model,
            trainInputTensor,
            trainTargetTensor,
            valInputTensor,
            valTargetTensor,
            lossFunction,
            optimiser,
            batchSize,
            numEpochs,
            bestModelPath
        )
    
    
    ## -------- FIRST PINN STAGE -------- ##
    if runFirstPinnStage:
        
        print("\n## Running First PINN Stage ##")
        
        supervisedModelPath = writePath + "\\best_supervised_model_corrected.pt"
        firstPinnModelPath = writePath + "\\best_first_pinn_model_corrected.pt"
        
        model = loadTrainedModel(supervisedModelPath, device)
        
        
        batchSize = 32768
        numEpochs = 200
        learningRate = 1e-4
        
        lambdaData = 1.0
        lambdaEOS = 1e-3
        lambdaContinuity = 1e-3
        
        
        dataLossFunction = initialiseLossFunction()
        optimiser = initialiseOptimiser(model, learningRate)
        
        
        (
            trainTotalLossHistory,
            trainDataLossHistory,
            trainEOSLossHistory,
            trainContinuityLossHistory,
            valDataLossHistory
        ) = trainFirstPinnStage(
            model,
            trainInputTensor,
            trainTargetTensor,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            optimiser,
            batchSize,
            numEpochs,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            firstPinnModelPath
        )
    
    
            
        ## -------- SECOND PINN STAGE -------- ##
    if runSecondPinnStage:
        
        print("\n## Running Second PINN Stage ##")
        
        firstPinnModelPath = writePath + "\\best_first_pinn_model_corrected.pt"
        secondPinnModelPath = writePath + "\\best_second_pinn_model_corrected.pt"
        
        model = loadTrainedModel(firstPinnModelPath, device)
        
        
        batchSize = 32768
        numEpochs = 200
        learningRate = 1e-4
        
        lambdaData = 1.0
        lambdaEOS = 1e-3
        lambdaContinuity = 1e-3
        lambdaMomentumX = 5e-4
        lambdaMomentumY = 5e-4
        
        
        dataLossFunction = initialiseLossFunction()
        optimiser = initialiseOptimiser(model, learningRate)
        
        
        (
            trainTotalLossHistory,
            trainDataLossHistory,
            trainEOSLossHistory,
            trainContinuityLossHistory,
            trainMomentumXLossHistory,
            trainMomentumYLossHistory,
            valDataLossHistory
        ) = trainSecondPinnStage(
            model,
            trainInputTensor,
            trainTargetTensor,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            optimiser,
            batchSize,
            numEpochs,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            lambdaMomentumX,
            lambdaMomentumY,
            secondPinnModelPath
        )        
            
    
            
        ## -------- BOUNDARY FINE-TUNE STAGE -------- ##
    if runBoundaryFineTune:
        
        print("\n## Running Boundary Fine-Tune Stage ##")
        
        secondPinnModelPath = writePath + "\\best_second_pinn_model_corrected.pt"
        boundaryFineTuneModelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
        
        model = loadTrainedModel(secondPinnModelPath, device)
        
        
        batchSize = 131072
        numEpochs = 80
        learningRate = 5e-5
        
        lambdaData = 1.0
        lambdaEOS = 1e-3
        lambdaContinuity = 1e-3
        lambdaMomentumX = 5e-4
        lambdaMomentumY = 5e-4
        
        lambdaInlet = 5e-4
        lambdaFarfield = 5e-4
        lambdaOutlet = 1e-4
        lambdaSymmetry = 5e-4
        lambdaWall = 1e-3
        
        
        dataLossFunction = initialiseLossFunction()
        optimiser = initialiseOptimiser(model, learningRate)
        
        
        trainBoundaryFineTuneStage(
            model,
            trainInputTensor,
            trainTargetTensor,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            optimiser,
            batchSize,
            numEpochs,
            lambdaData,
            lambdaEOS,
            lambdaContinuity,
            lambdaMomentumX,
            lambdaMomentumY,
            lambdaInlet,
            lambdaFarfield,
            lambdaOutlet,
            lambdaSymmetry,
            lambdaWall,
            boundaryFineTuneModelPath,
            device
        )        
            
            
            
    ## -------- EVALUATION -------- ##
    if runEvaluation:
        
        print("\n## Running Evaluation ##")
        
        modelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
        
        model = loadTrainedModel(modelPath, device)
        
        evaluateModelError(model, valInputTensor, valTargetTensor)
        
        debugPhysicsResiduals(model, valInputTensor, device, batchSize = 4096, useMomentum = True)
    
    ## -------- MODEL COMPARISON -------- ##
    if runComparison:
        
        print("\n## Running Pre-BC vs Post-BC Pressure Field Comparison ##")
        
        cfdFilePath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim\R25\case_R25_M1p55.csv"
        
        preBcModelPath = writePath + "\\best_second_pinn_model_corrected.pt"
        postBcModelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
    
    
        M_infValue = 1.55
        noseRadiusValue = 0.025
    
        xMin = -1.0
        xMax = 3.0
        yMin = -0.1
        yMax = 2.4
        
        numX = 1200
        numY = 750
    
    
        xGrid, yGrid, cfdGrid, preBcGrid, postBcGrid = comparePreBcAndPostBcPressureFields(
            cfdFilePath,
            preBcModelPath,
            postBcModelPath,
            device,
            M_infValue,
            noseRadiusValue,
            xMin,
            xMax,
            yMin,
            yMax,
            numX,
            numY,
            pressureColumn = 'p'
        )
    
    
        plotComparisonLineCut(
            xGrid,
            yGrid,
            cfdGrid,
            preBcGrid,
            postBcGrid,
            noseRadiusValue,
            cutDirection = 'horizontal',
            cutValue = 0.04,
            plotTitle = "Horizontal Line Cut Just Above Body"
        )
    
        plotComparisonLineCut(
            xGrid,
            yGrid,
            cfdGrid,
            preBcGrid,
            postBcGrid,
            noseRadiusValue,
            cutDirection = 'horizontal',
            cutValue = 0.40,
            plotTitle = "Horizontal Shoulder Fan Cut"
        )
    
    
        plotComparisonLineCut(
            xGrid,
            yGrid,
            cfdGrid,
            preBcGrid,
            postBcGrid,
            noseRadiusValue,
            cutDirection = 'horizontal',
            cutValue = -0.1,
            plotTitle = "Symmetry Plan Cut"
        )
    
        plotComparisonLineCut(
            xGrid,
            yGrid,
            cfdGrid,
            preBcGrid,
            postBcGrid,
            noseRadiusValue,
            cutDirection = 'horizontal',
            cutValue = -0.08,
            plotTitle = "Just Above Symmetry Plan Cut"
        )
    
    
    
    
    return

if __name__ == "__main__":
    
    main(
        runSupervisedTraining = False,
        runFirstPinnStage = False,
        runSecondPinnStage = False,
        runBoundaryFineTune = False,
        runEvaluation = False,
        runComparison = True
    )