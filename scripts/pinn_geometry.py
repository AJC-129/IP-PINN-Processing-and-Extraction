import numpy as np
import torch


circleCentreX = -0.15
circleCentreY = -0.1

domainXMin = -1.0
domainXMax = 3.0
domainYMin = -0.1
domainYMax = 2.4




#### Functions ####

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


