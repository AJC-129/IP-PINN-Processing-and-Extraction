import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

from pinn_core import loadTrainedModel, rhoInf, aInf
from pinn_geometry import createGeometryMask, applyGeometryMask, getGeometryOutlinePoints
from pinn_metrics import (
    extractAllMetrics,
    compareMetricResults,
    computeFieldErrorGrids,
    computeGlobalFieldErrors,
    computeRegionalFieldErrors
)


#### Functions ####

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

def convertScaledPressureToDimensional(pScaledGrid, M_infValue):
    
    U_infValue = M_infValue * aInf
    
    pDimensionalGrid = pScaledGrid * rhoInf * (U_infValue ** 2)
    
    
    return pDimensionalGrid

def reconstructDimensionalPressureField(model, device, M_infValue, noseRadiusValue, xGrid, yGrid):
    
    inputTensor = buildPredictionInputs(M_infValue, noseRadiusValue, xGrid, yGrid, device)
    
    pScaledGrid = reconstructPressureField(model, inputTensor, xGrid.shape)
    
    pDimensionalGrid = convertScaledPressureToDimensional(pScaledGrid, M_infValue)
    
    
    return pDimensionalGrid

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


def runSingleCaseMetricValidation(
    cfdFilePath,
    modelPath,
    device,
    M_infValue,
    noseRadiusValue,
    noseTipX,
    xMin,
    xMax,
    yMin,
    yMax,
    numX,
    numY,
    pressureColumn = 'p'
):
    
    ## Build common grid ##
    xGrid, yGrid = createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY)
    
    
    ## CFD pressure field ##
    cfdGrid = interpolateCfdPressureToGrid(
        cfdFilePath,
        xGrid,
        yGrid,
        pressureColumn = pressureColumn
    )
    
    
    ## PINN pressure field ##
    model = loadTrainedModel(modelPath, device)
    
    modelGrid = reconstructDimensionalPressureField(
        model,
        device,
        M_infValue,
        noseRadiusValue,
        xGrid,
        yGrid
    )
    
    cfdData = pd.read_csv(cfdFilePath)

    if 'M_inf' in cfdData.columns:
        cfdMachValue = float(cfdData['M_inf'].iloc[0])
        assert abs(cfdMachValue - M_infValue) < 1e-9, f"CFD file Mach does not match requested Mach: {cfdMachValue} vs {M_infValue}"

    if 'noseArcRadius' in cfdData.columns:
        cfdRadiusValue = float(cfdData['noseArcRadius'].iloc[0])
        assert abs(cfdRadiusValue - noseRadiusValue) < 1e-9, f"CFD file radius does not match requested radius: {cfdRadiusValue} vs {noseRadiusValue}"
        
        
        
    ## Extract metrics ##
    cfdMetrics = extractAllMetrics(
        xGrid,
        yGrid,
        cfdGrid,
        noseRadiusValue,
        M_infValue,
        noseTipX,
        noseTipY = -0.1,
        shoulderSearchYValue = 0.40,
        shoulderSearchXMin = 0.50,
        shoulderSearchXMax = 1.20,
        debugPlot = False
    )
    
    modelMetrics = extractAllMetrics(
        xGrid,
        yGrid,
        modelGrid,
        noseRadiusValue,
        M_infValue,
        noseTipX,
        noseTipY = -0.1,
        shoulderSearchYValue = 0.40,
        shoulderSearchXMin = 0.50,
        shoulderSearchXMax = 1.20,
        debugPlot = False
    )
    
    metricErrors = compareMetricResults(cfdMetrics, modelMetrics)
    
    
    print("\n## CFD Metrics ##")
    print(cfdMetrics)
    
    print("\n## PINN Metrics ##")
    print(modelMetrics)
    
    print("\n## Metric Errors ##")
    print(metricErrors)
    
    
    return xGrid, yGrid, cfdGrid, modelGrid, cfdMetrics, modelMetrics, metricErrors

def buildCaseSpec(
    caseNameInternal,
    caseLabelReport,
    category,
    cfdFilePath,
    M_infValue,
    noseRadiusValue,
    noseTipX,
    pressureColumn = 'p'
):
    
    caseSpec = {
        "caseNameInternal": caseNameInternal,
        "caseLabelReport": caseLabelReport,
        "category": category,
        "cfdFilePath": cfdFilePath,
        "M_infValue": M_infValue,
        "noseRadiusValue": noseRadiusValue,
        "noseTipX": noseTipX,
        "pressureColumn": pressureColumn
    }
    
    
    return caseSpec


def runSingleCaseFieldValidation(
    cfdFilePath,
    modelPath,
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
    
    cfdGrid = interpolateCfdPressureToGrid(
        cfdFilePath,
        xGrid,
        yGrid,
        pressureColumn = pressureColumn
    )
    
    model = loadTrainedModel(modelPath, device)
    
    modelGrid = reconstructDimensionalPressureField(
        model,
        device,
        M_infValue,
        noseRadiusValue,
        xGrid,
        yGrid
    )
    
    fieldErrors = computeGlobalFieldErrors(cfdGrid, modelGrid)
    regionalErrors = computeRegionalFieldErrors(cfdGrid, modelGrid, xGrid, yGrid)
    errorGrid, absErrorGrid = computeFieldErrorGrids(cfdGrid, modelGrid)
    
    result = {
        "xGrid": xGrid,
        "yGrid": yGrid,
        "cfdGrid": cfdGrid,
        "modelGrid": modelGrid,
        "errorGrid": errorGrid,
        "absErrorGrid": absErrorGrid,
        "fieldErrors": fieldErrors,
        "regionalErrors": regionalErrors
    }
    
    
    return result


def runCaseListFieldSweep(
    caseList,
    modelPath,
    device,
    xMin,
    xMax,
    yMin,
    yMax,
    numX,
    numY
):
    
    fieldResults = []
    
    for caseSpec in caseList:
        
        print(f"\\n## Running Field Sweep Case: {caseSpec['caseNameInternal']} ##")
        
        caseResult = runSingleCaseFieldValidation(
            caseSpec["cfdFilePath"],
            modelPath,
            device,
            caseSpec["M_infValue"],
            caseSpec["noseRadiusValue"],
            xMin,
            xMax,
            yMin,
            yMax,
            numX,
            numY,
            pressureColumn = caseSpec["pressureColumn"]
        )
        
        combinedResult = {
            "caseInfo": caseSpec,
            "fieldErrors": caseResult["fieldErrors"],
            "regionalErrors": caseResult["regionalErrors"]
        }
        
        fieldResults.append(combinedResult)
    
    return fieldResults


def runCaseListMetricSweep(
    caseList,
    modelPath,
    device,
    xMin,
    xMax,
    yMin,
    yMax,
    numX,
    numY
):
    
    metricResults = []
    
    for caseSpec in caseList:
        
        print(f"\\n## Running Metric Sweep Case: {caseSpec['caseNameInternal']} ##")
        
        xGrid, yGrid, cfdGrid, modelGrid, cfdMetrics, modelMetrics, metricErrors = runSingleCaseMetricValidation(
            caseSpec["cfdFilePath"],
            modelPath,
            device,
            caseSpec["M_infValue"],
            caseSpec["noseRadiusValue"],
            caseSpec["noseTipX"],
            xMin,
            xMax,
            yMin,
            yMax,
            numX,
            numY,
            pressureColumn = caseSpec["pressureColumn"]
        )
        
        combinedResult = {
            "caseInfo": caseSpec,
            "cfdMetrics": cfdMetrics,
            "modelMetrics": modelMetrics,
            "metricErrors": metricErrors
        }
        
        metricResults.append(combinedResult)
    
    return metricResults


def summariseFieldSweepResults(fieldResults):
    
    summaryRows = []
    
    for result in fieldResults:
        
        caseInfo = result["caseInfo"]
        fieldErrors = result["fieldErrors"]
        regionalErrors = result["regionalErrors"]
        
        summaryRow = {
            "caseNameInternal": caseInfo["caseNameInternal"],
            "caseLabelReport": caseInfo["caseLabelReport"],
            "category": caseInfo["category"],
            "M_infValue": caseInfo["M_infValue"],
            "noseRadiusValue": caseInfo["noseRadiusValue"],
            "pressureRmse": fieldErrors["pressureRmse"],
            "pressureMae": fieldErrors["pressureMae"],
            "pressureMaxAbsError": fieldErrors["pressureMaxAbsError"],
            "pressureMeanAbsPercentError": fieldErrors["pressureMeanAbsPercentError"],
            "noseRegionRmse": regionalErrors["noseRegionRmse"],
            "shoulderRegionRmse": regionalErrors["shoulderRegionRmse"],
            "downstreamRegionRmse": regionalErrors["downstreamRegionRmse"]
        }
        
        summaryRows.append(summaryRow)
    
    summaryDf = pd.DataFrame(summaryRows)
    
    
    return summaryDf


def summariseMetricSweepResults(metricResults):
    
    summaryRows = []
    
    for result in metricResults:
        
        caseInfo = result["caseInfo"]
        cfdMetrics = result["cfdMetrics"]
        modelMetrics = result["modelMetrics"]
        metricErrors = result["metricErrors"]
        
        summaryRow = {
            "caseNameInternal": caseInfo["caseNameInternal"],
            "caseLabelReport": caseInfo["caseLabelReport"],
            "category": caseInfo["category"],
            "M_infValue": caseInfo["M_infValue"],
            "noseRadiusValue": caseInfo["noseRadiusValue"],
            "shockStandoffCfd": cfdMetrics["shockStandoff"]["value"],
            "shockStandoffModel": modelMetrics["shockStandoff"]["value"],
            "shoulderFanAngleCfd": cfdMetrics["shoulderFanAngleDeg"]["value"],
            "shoulderFanAngleModel": modelMetrics["shoulderFanAngleDeg"]["value"],
            "pressureRatioCfd": cfdMetrics["pressureRatio"]["value"],
            "pressureRatioModel": modelMetrics["pressureRatio"]["value"],
            "shockStandoffAbsError": metricErrors["shockStandoffAbsError"],
            "shockStandoffPercentError": metricErrors["shockStandoffPercentError"],
            "shoulderFanAngleAbsErrorDeg": metricErrors["shoulderFanAngleAbsErrorDeg"],
            "shoulderFanAnglePercentError": metricErrors["shoulderFanAnglePercentError"],
            "pressureRatioAbsError": metricErrors["pressureRatioAbsError"],
            "pressureRatioPercentError": metricErrors["pressureRatioPercentError"]
        }
        
        summaryRows.append(summaryRow)
    
    summaryDf = pd.DataFrame(summaryRows)
    
    
    return summaryDf






