
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import savgol_filter
from pinn_geometry import createGeometryMask, applyGeometryMask

## Constants ##
domainXMin = -1.0
domainXMax = 3.0
domainYMin = -0.1
domainYMax = 2.4


## Utility functions ##

def _buildInvalidResult(metricName, reason):

    result = {
        "metricName": metricName,
        "value": None,
        "isValid": False,
        "reason": reason
    }


    return result


def _safePercentError(predictedValue, referenceValue, zeroTolerance = 1e-12):

    if referenceValue is None or predictedValue is None:
        return None

    if abs(referenceValue) < zeroTolerance:
        return None

    percentError = 100.0 * abs(predictedValue - referenceValue) / abs(referenceValue)


    return percentError


def _safeSavgolSmooth(values, windowLength = 31, polyOrder = 3):

    if len(values) < 7:
        return values.copy()

    if windowLength >= len(values):
        windowLength = len(values) - 1

    if windowLength % 2 == 0:
        windowLength -= 1

    if windowLength < 5:
        return values.copy()

    if polyOrder >= windowLength:
        polyOrder = max(2, windowLength - 2)

    filteredValues = savgol_filter(values, window_length = windowLength, polyorder = polyOrder, mode = 'interp')


    return filteredValues


def _buildInterpolator(xGrid, yGrid, fieldGrid):

    xValues = xGrid[0, :].copy()
    yValues = yGrid[:, 0].copy()

    interpolator = RegularGridInterpolator(
        (yValues, xValues),
        fieldGrid,
        method = 'linear',
        bounds_error = False,
        fill_value = np.nan
    )


    return interpolator


def _sampleHorizontalLine(interpolator, xMin, xMax, yValue, numPoints):

    xLine = np.linspace(xMin, xMax, numPoints, dtype = np.float64)
    yLine = np.full_like(xLine, yValue, dtype = np.float64)

    pointArray = np.column_stack((yLine, xLine))
    pLine = interpolator(pointArray)

    validMask = ~np.isnan(pLine)

    xLine = xLine[validMask]
    pLine = pLine[validMask]


    return xLine, pLine


def _samplePointPressure(interpolator, xPoint, yPoint):

    pressureValue = float(interpolator(np.array([[yPoint, xPoint]], dtype = np.float64))[0])


    return pressureValue


def _quadraticMinimumRefinement(xValues, yValues, centreIndex):

    if centreIndex <= 0 or centreIndex >= (len(xValues) - 1):
        return float(xValues[centreIndex]), float(yValues[centreIndex])

    xFit = xValues[centreIndex - 1:centreIndex + 2]
    yFit = yValues[centreIndex - 1:centreIndex + 2]

    coefficients = np.polyfit(xFit, yFit, 2)

    aCoeff = coefficients[0]
    bCoeff = coefficients[1]
    cCoeff = coefficients[2]

    if abs(aCoeff) < 1e-14:
        return float(xValues[centreIndex]), float(yValues[centreIndex])

    xMinimum = -bCoeff / (2.0 * aCoeff)

    if xMinimum < np.min(xFit) or xMinimum > np.max(xFit):
        return float(xValues[centreIndex]), float(yValues[centreIndex])

    yMinimum = (aCoeff * xMinimum ** 2) + (bCoeff * xMinimum) + cCoeff


    return float(xMinimum), float(yMinimum)


def _plotLineDebug(xValues, rawValues, filteredValues, titleText, xLabel, yLabel, markerX = None, markerY = None):

    plt.figure(figsize = (9, 4))
    plt.plot(xValues, rawValues, linewidth = 1.0, label = 'Raw')
    plt.plot(xValues, filteredValues, linewidth = 1.5, label = 'Smoothed')

    if markerX is not None and markerY is not None:
        plt.plot(markerX, markerY, marker = 'o', markersize = 7, label = 'Selected Point')

    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    plt.title(titleText)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


    return

def _plotPressureRatioDebug(
    xGrid,
    yGrid,
    pressureGrid,
    noseRadiusValue,
    fanLinePoints,
    upstreamPoints,
    downstreamPoints
):
    
    solidMask = createGeometryMask(xGrid, yGrid, noseRadiusValue)
    maskedGrid = applyGeometryMask(pressureGrid, solidMask)
    
    plt.figure(figsize = (8, 6))
    plt.pcolormesh(xGrid, yGrid, maskedGrid, shading = 'auto')
    
    if fanLinePoints is not None:
        plt.plot(fanLinePoints[:, 0], fanLinePoints[:, 1], linewidth = 1.5)
    
    for point in upstreamPoints:
        plt.plot(point[0], point[1], marker = 'o')
    
    for point in downstreamPoints:
        plt.plot(point[0], point[1], marker = 'x')
    
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Shoulder Pressure Ratio Debug")
    plt.tight_layout()
    plt.show()
    
    
    return



## Region helper functions ##

def createRegionMask(xGrid, yGrid, regionName):

    regionMask = np.zeros_like(xGrid, dtype = bool)


    if regionName == "nose":

        regionMask = (
            (xGrid >= -0.45)
            & (xGrid <= 0.10)
            & (yGrid >= -0.10)
            & (yGrid <= 0.35)
        )

    elif regionName == "shoulder":

        regionMask = (
            (xGrid >= -0.05)
            & (xGrid <= 0.80)
            & (yGrid >= 0.00)
            & (yGrid <= 0.80)
        )

    elif regionName == "downstream":

        regionMask = (
            (xGrid >= 0.80)
            & (xGrid <= domainXMax)
            & (yGrid >= domainYMin)
            & (yGrid <= domainYMax)
        )

    else:

        raise ValueError("regionName must be 'nose', 'shoulder', or 'downstream'")


    return regionMask


def computeRegionalRmse(referenceGrid, predictedGrid, regionMask):

    validMask = regionMask & ~np.isnan(referenceGrid) & ~np.isnan(predictedGrid)

    if np.count_nonzero(validMask) == 0:
        return None

    errorValues = predictedGrid[validMask] - referenceGrid[validMask]
    rmseValue = float(np.sqrt(np.mean(errorValues ** 2)))


    return rmseValue


## Global field error functions ##

def computeFieldErrorGrids(referenceGrid, predictedGrid):

    errorGrid = predictedGrid - referenceGrid
    absErrorGrid = np.abs(errorGrid)


    return errorGrid, absErrorGrid


def computeGlobalFieldErrors(referenceGrid, predictedGrid, percentErrorThreshold = 1.0):

    validMask = ~np.isnan(referenceGrid) & ~np.isnan(predictedGrid)

    if np.count_nonzero(validMask) == 0:

        result = {
            "pressureRmse": None,
            "pressureMae": None,
            "pressureMaxAbsError": None,
            "pressureMeanAbsPercentError": None
        }

        return result


    errorValues = predictedGrid[validMask] - referenceGrid[validMask]
    absErrorValues = np.abs(errorValues)

    rmseValue = float(np.sqrt(np.mean(errorValues ** 2)))
    maeValue = float(np.mean(absErrorValues))
    maxAbsErrorValue = float(np.max(absErrorValues))


    referenceValues = referenceGrid[validMask]
    percentMask = np.abs(referenceValues) >= percentErrorThreshold

    if np.count_nonzero(percentMask) == 0:
        meanAbsPercentError = None
    else:
        percentErrors = 100.0 * np.abs(errorValues[percentMask]) / np.abs(referenceValues[percentMask])
        meanAbsPercentError = float(np.mean(percentErrors))


    result = {
        "pressureRmse": rmseValue,
        "pressureMae": maeValue,
        "pressureMaxAbsError": maxAbsErrorValue,
        "pressureMeanAbsPercentError": meanAbsPercentError
    }


    return result


def computeRegionalFieldErrors(referenceGrid, predictedGrid, xGrid, yGrid):

    result = {}

    for regionName in ["nose", "shoulder", "downstream"]:

        regionMask = createRegionMask(xGrid, yGrid, regionName)
        regionRmse = computeRegionalRmse(referenceGrid, predictedGrid, regionMask)

        if regionName == "nose":
            result["noseRegionRmse"] = regionRmse
        elif regionName == "shoulder":
            result["shoulderRegionRmse"] = regionRmse
        elif regionName == "downstream":
            result["downstreamRegionRmse"] = regionRmse


    return result


## Metric extraction functions ##

def extractShoulderFanAngle(
    xGrid,
    yGrid,
    pressureGrid,
    searchYValue = 0.40,
    xSearchMin = 0.50,
    xSearchMax = 1.20,
    lineSampleCount = 4000,
    smoothWindowLength = 101,
    smoothPolyOrder = 3,
    minimumDepthFraction = 0.02,
    debugPlot = True
):

    interpolator = _buildInterpolator(xGrid, yGrid, pressureGrid)

    xSearch, pSearch = _sampleHorizontalLine(
        interpolator,
        xSearchMin,
        xSearchMax,
        searchYValue,
        lineSampleCount
    )

    if len(xSearch) < 25:
        return _buildInvalidResult("shoulderFanAngleDeg", "Insufficient valid data points along dense shoulder search line")

    pFiltered = _safeSavgolSmooth(pSearch, smoothWindowLength, smoothPolyOrder)
    gradientValues = np.gradient(pFiltered, xSearch)

    candidateIndices = []

    for i in range(1, len(gradientValues) - 1):

        if (gradientValues[i - 1] < 0.0) and (gradientValues[i + 1] > 0.0):
            candidateIndices.append(i)

    if len(candidateIndices) == 0:
        return _buildInvalidResult("shoulderFanAngleDeg", "No local minimum detected within shoulder search window")

    leftReferencePressure = float(np.mean(pFiltered[:max(10, len(pFiltered) // 12)]))
    pressureRange = float(np.max(pFiltered) - np.min(pFiltered))
    minimumRequiredDrop = minimumDepthFraction * pressureRange

    filteredCandidates = []

    for idx in candidateIndices:

        localPressure = float(pFiltered[idx])
        localDrop = leftReferencePressure - localPressure

        if localDrop >= minimumRequiredDrop:
            filteredCandidates.append(idx)

    if len(filteredCandidates) == 0:
        filteredCandidates = candidateIndices.copy()

    candidateXValues = xSearch[filteredCandidates]
    selectedLocalIndex = int(np.argmin(candidateXValues))
    minIndex = int(filteredCandidates[selectedLocalIndex])

    minXRaw = float(xSearch[minIndex])
    minPRaw = float(pFiltered[minIndex])

    minX, minPressure = _quadraticMinimumRefinement(xSearch, pFiltered, minIndex)
    minY = float(searchYValue)

    if minX <= 0.0:
        return _buildInvalidResult("shoulderFanAngleDeg", "Detected minimum lies at or before shoulder origin")

    fanAngleDeg = float(np.degrees(np.arctan2(minY, minX)))

    if debugPlot:
        _plotLineDebug(
            xSearch,
            pSearch,
            pFiltered,
            "Shoulder Fan Angle Debug",
            "x",
            "Static Pressure",
            markerX = minX,
            markerY = minPressure
        )

    result = {
        "metricName": "shoulderFanAngleDeg",
        "value": fanAngleDeg,
        "isValid": True,
        "reason": "",
        "minimumX": minX,
        "minimumY": minY,
        "minimumPressure": minPressure,
        "minimumXRaw": minXRaw,
        "minimumPressureRaw": minPRaw,
        "lineY": minY,
        "xSearchMin": float(xSearchMin),
        "xSearchMax": float(xSearchMax),
        "lineSampleCount": int(lineSampleCount)
    }


    return result


def extractShoulderPressureRatio(
    xGrid,
    yGrid,
    pressureGrid,
    shoulderFanAngleDeg,
    lineYValue = 0.20,
    sampleOffsetDistance = 0.02,
    sampleDistancesAlongTraverse = None,
    debugPlot = True,
    noseRadiusValue = None
):
    
    if shoulderFanAngleDeg is None:
        return _buildInvalidResult("pressureRatio", "Shoulder fan angle not provided")
    
    if sampleDistancesAlongTraverse is None:
        sampleDistancesAlongTraverse = np.array([-0.28, -0.25, -0.23, -0.2, 0.2, 0.23, 0.25, 0.28], dtype = np.float64)
    else:
        sampleDistancesAlongTraverse = np.asarray(sampleDistancesAlongTraverse, dtype = np.float64)
    
    angleRad = np.radians(shoulderFanAngleDeg)
    
    fanDirection = np.array([np.cos(angleRad), np.sin(angleRad)], dtype = np.float64)
    traverseDirection = np.array([-np.sin(angleRad), np.cos(angleRad)], dtype = np.float64)
    
    if abs(np.sin(angleRad)) < 1e-10:
        return _buildInvalidResult("pressureRatio", "Shoulder fan angle too small to define a stable traverse line")
    
    xCentre = lineYValue / np.tan(angleRad)
    centrePoint = np.array([xCentre, lineYValue], dtype = np.float64)
    
    interpolator = _buildInterpolator(xGrid, yGrid, pressureGrid)
    
    upstreamPressures = []
    downstreamPressures = []
    upstreamPoints = []
    downstreamPoints = []
    traverseLinePoints = []
    
    for distanceValue in sampleDistancesAlongTraverse:
        
        basePoint = centrePoint + (distanceValue * traverseDirection)
        traverseLinePoints.append(basePoint.copy())
        
        upstreamPoint = basePoint - (sampleOffsetDistance * fanDirection)
        downstreamPoint = basePoint + (sampleOffsetDistance * fanDirection)
        
        upstreamPoints.append(upstreamPoint.copy())
        downstreamPoints.append(downstreamPoint.copy())
        
        upstreamPressure = _samplePointPressure(interpolator, upstreamPoint[0], upstreamPoint[1])
        downstreamPressure = _samplePointPressure(interpolator, downstreamPoint[0], downstreamPoint[1])
        
        if np.isnan(upstreamPressure) or np.isnan(downstreamPressure):
            return _buildInvalidResult("pressureRatio", "One or more pressure sampling points lie outside the valid field")
        
        upstreamPressures.append(upstreamPressure)
        downstreamPressures.append(downstreamPressure)
    
    if len(upstreamPressures) == 0 or len(downstreamPressures) == 0:
        return _buildInvalidResult("pressureRatio", "Pressure samples could not be collected on both sides of the shoulder fan")
    
    upstreamMean = float(np.mean(upstreamPressures))
    downstreamMean = float(np.mean(downstreamPressures))
    
    if upstreamMean == 0.0:
        return _buildInvalidResult("pressureRatio", "Upstream mean pressure equals zero")
    
    pressureRatio = float(downstreamMean / upstreamMean)
    
    if debugPlot and (noseRadiusValue is not None):
        _plotPressureRatioDebug(
            xGrid,
            yGrid,
            pressureGrid,
            noseRadiusValue,
            np.asarray(traverseLinePoints),
            upstreamPoints,
            downstreamPoints
        )
    
    result = {
        "metricName": "pressureRatio",
        "value": pressureRatio,
        "isValid": True,
        "reason": "",
        "upstreamMean": upstreamMean,
        "downstreamMean": downstreamMean,
        "lineY": float(lineYValue),
        "centreX": float(xCentre),
        "centreY": float(lineYValue),
        "traverseLinePoints": np.asarray(traverseLinePoints)
    }
    
    
    return result


def extractShockStandoff(
    xGrid,
    yGrid,
    pressureGrid,
    noseRadiusValue,
    machValue,
    noseTipX,
    noseTipY = -0.1,
    searchWindowLength = 0.45,
    smoothWindowLength = 101,
    smoothPolyOrder = 3,
    gradientWindowIgnore = 0.03,
    onsetFraction = 0.02,
    debugPlot = True
):
    
    if machValue < 1.25:
        return _buildInvalidResult("shockStandoff", "Bow shock not fully observable within domain for Mach < 1.3")
    
    interpolator = _buildInterpolator(xGrid, yGrid, pressureGrid)
    
    xStart = max(domainXMin, noseTipX - searchWindowLength)
    xEnd = noseTipX - gradientWindowIgnore
    
    if xEnd <= xStart:
        return _buildInvalidResult("shockStandoff", "Invalid search window ahead of nose tip")
    
    xSearch, pSearch = _sampleHorizontalLine(
        interpolator,
        xStart,
        xEnd,
        noseTipY,
        5000
    )
    
    if len(xSearch) < 25:
        return _buildInvalidResult("shockStandoff", "Insufficient valid data points along dense bow-shock search line")
    
    pFiltered = _safeSavgolSmooth(pSearch, smoothWindowLength, smoothPolyOrder)
    gradientValues = np.gradient(pFiltered, xSearch)
    
    maxGradientIndex = int(np.argmax(gradientValues))
    
    if maxGradientIndex <= 3 or maxGradientIndex >= (len(xSearch) - 3):
        return _buildInvalidResult("shockStandoff", "Bow shock gradient peak lies at the edge of the search window")
    
    upstreamBaseline = float(np.mean(pFiltered[:max(10, len(pFiltered) // 12)]))
    postRiseSliceEnd = min(len(pFiltered), maxGradientIndex + max(20, len(pFiltered) // 50))
    postRisePressure = float(np.mean(pFiltered[maxGradientIndex:postRiseSliceEnd]))
    
    targetPressure = upstreamBaseline + onsetFraction * (postRisePressure - upstreamBaseline)
    
    shockIndex = None
    
    for i in range(maxGradientIndex, 0, -1):
        
        if pFiltered[i - 1] <= targetPressure and pFiltered[i] > targetPressure:
            shockIndex = i
            break
    
    if shockIndex is None:
        return _buildInvalidResult("shockStandoff", "Could not backtrack to the onset of the shock pressure rise")
    
    x0 = float(xSearch[shockIndex - 1])
    x1 = float(xSearch[shockIndex])
    p0 = float(pFiltered[shockIndex - 1])
    p1 = float(pFiltered[shockIndex])
    
    if abs(p1 - p0) < 1e-14:
        shockX = x1
    else:
        interpolationFraction = (targetPressure - p0) / (p1 - p0)
        shockX = x0 + interpolationFraction * (x1 - x0)
    
    shockPressure = float(np.interp(shockX, xSearch, pFiltered))
    shockDistance = float(noseTipX - shockX)
    
    if shockDistance <= 0.0:
        return _buildInvalidResult("shockStandoff", "Detected shock point is not upstream of the nose tip")
    
    if debugPlot:
        _plotLineDebug(
            xSearch,
            pSearch,
            pFiltered,
            f"Shock Standoff Debug | M={machValue}, r={noseRadiusValue}",
            "x",
            "Static Pressure",
            markerX = shockX,
            markerY = shockPressure
        )
    
    result = {
        "metricName": "shockStandoff",
        "value": shockDistance,
        "isValid": True,
        "reason": "",
        "shockX": float(shockX),
        "shockPressure": shockPressure,
        "noseTipX": float(noseTipX),
        "lineY": float(noseTipY),
        "maxGradient": float(gradientValues[maxGradientIndex]),
        "ignoreWindow": float(gradientWindowIgnore),
        "searchWindowLength": float(searchWindowLength),
        "onsetFraction": float(onsetFraction)
    }
    
    
    return result


def extractAllMetrics(
    xGrid,
    yGrid,
    pressureGrid,
    noseRadiusValue,
    machValue,
    noseTipX,
    noseTipY = -0.1,
    shoulderSearchYValue = 0.40,
    shoulderSearchXMin = 0.50,
    shoulderSearchXMax = 1.20,
    debugPlot = True
):

    shockStandoffResult = extractShockStandoff(
        xGrid,
        yGrid,
        pressureGrid,
        noseRadiusValue,
        machValue,
        noseTipX,
        noseTipY = noseTipY,
        debugPlot = debugPlot
    )

    shoulderFanAngleResult = extractShoulderFanAngle(
        xGrid,
        yGrid,
        pressureGrid,
        searchYValue = shoulderSearchYValue,
        xSearchMin = shoulderSearchXMin,
        xSearchMax = shoulderSearchXMax,
        debugPlot = debugPlot
    )

    if shoulderFanAngleResult["isValid"]:
        shoulderAngleValue = shoulderFanAngleResult["value"]
    else:
        shoulderAngleValue = None

    pressureRatioResult = extractShoulderPressureRatio(
        xGrid,
        yGrid,
        pressureGrid,
        shoulderAngleValue,
        lineYValue = shoulderSearchYValue,
        debugPlot = debugPlot,
        noseRadiusValue = noseRadiusValue
    )

    result = {
        "shockStandoff": shockStandoffResult,
        "shoulderFanAngleDeg": shoulderFanAngleResult,
        "pressureRatio": pressureRatioResult
    }


    return result


## Metric comparison helper ##

def compareMetricResults(referenceMetrics, predictedMetrics):

    result = {
        "shockStandoffAbsError": None,
        "shockStandoffPercentError": None,
        "shoulderFanAngleAbsErrorDeg": None,
        "shoulderFanAnglePercentError": None,
        "pressureRatioAbsError": None,
        "pressureRatioPercentError": None
    }


    if referenceMetrics["shockStandoff"]["isValid"] and predictedMetrics["shockStandoff"]["isValid"]:

        referenceValue = referenceMetrics["shockStandoff"]["value"]
        predictedValue = predictedMetrics["shockStandoff"]["value"]

        result["shockStandoffAbsError"] = float(abs(predictedValue - referenceValue))
        result["shockStandoffPercentError"] = _safePercentError(predictedValue, referenceValue)


    if referenceMetrics["shoulderFanAngleDeg"]["isValid"] and predictedMetrics["shoulderFanAngleDeg"]["isValid"]:

        referenceValue = referenceMetrics["shoulderFanAngleDeg"]["value"]
        predictedValue = predictedMetrics["shoulderFanAngleDeg"]["value"]

        result["shoulderFanAngleAbsErrorDeg"] = float(abs(predictedValue - referenceValue))
        result["shoulderFanAnglePercentError"] = _safePercentError(predictedValue, referenceValue)


    if referenceMetrics["pressureRatio"]["isValid"] and predictedMetrics["pressureRatio"]["isValid"]:

        referenceValue = referenceMetrics["pressureRatio"]["value"]
        predictedValue = predictedMetrics["pressureRatio"]["value"]

        result["pressureRatioAbsError"] = float(abs(predictedValue - referenceValue))
        result["pressureRatioPercentError"] = _safePercentError(predictedValue, referenceValue)


    return result
