import numpy as np
import os
import pandas as pd
import csv
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.signal import savgol_filter

geometryNames = ['G01','G02','G03','G04','G05']
testGeoms = ['R50','R25']


Uinf = [381.946365,416.6687619,451.3911587,486.1135555,520.8359523,555.5583492,590.280746,625.0031428,659.7255396,694.4479364,434.0299603,607.6419444,538.1971507,711.8091349]
Minf = [1.10,1.20,1.30,1.40,1.50,1.60,1.70,1.80,1.90,2.00,1.25,1.75,1.55,2.05]
testMinf = [2.20]
nose_r = [0.04, 0.03, 0.02, 0.01, 0.00]
testNose_r = [0.05]

testFileNames = [r"case_R50_M2p20.csv"]
testFileLocations = [r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\raw\R50\case_R50_M2p20"]


readPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim"   ### Change as needed when using script (between raw, interim, processed)

writePath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim"   ### Change as needed when using script


df = pd.read_csv(r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\case_names.csv", names =  ['location'])
dfDc = df.to_dict()
file_names = dfDc['location']

numFiles = len(file_names)
numFilesPerGeom = int(numFiles / 5)
numGeoms = len(geometryNames)

## Reference constants ##

gammaAir = 1.4
RAir = 287.0257588
Tinf = 300.0
Pinf = 101325.0
Lref = 1.0

rhoInf = Pinf / (RAir * Tinf)
aInf = np.sqrt(gammaAir * RAir * Tinf)


##### Functions #####

def readData (name):
    
    data = pd.read_table( fr"{name}" , delimiter = ',')
    
    return data

def createFullPath (geometry, fileName, folder, read, write):
    
    assert isinstance(folder, bool), "appendFiletoPath error - input variable (folder) must be boolean"
    assert isinstance(read, bool), "appendFiletoPath error - input variable (read) must be boolean"
    assert isinstance(write, bool), "appendFiletoPath error - input variable (write) must be boolean"
    
    
    if read == True: ## Check if file path is to be read from
    
        if folder == True: ## Check if file path is for a folder or a file
        
            fullPath = readPath + "\\" + geometry #+ "\\" + "data" ## No file name added
        
        elif folder == False:
            
            fullPath = readPath + "\\" + geometry + "\\" + fileName ## File name added
            
    elif write == True: ## Check if file path is to be written to
        
        if folder == True: ## Check if file path is for a folder or a file
            
            fullPath = writePath + "\\" + geometry
            
        elif folder == False:
                
            fullPath = writePath + "\\" + geometry + "\\" + fileName ## File name added
    
    else:
        
        raise ValueError("Read and Write cannot be performed simultaneously")          
            
            
    return fullPath

def createCSV(data, newFileName, saveLocation):
    
    ## Save data to .csv at chosen file location
    nameFullPath = saveLocation + "\\" + newFileName
    
    data.to_csv(fr"{nameFullPath}", index = False)
    
    
    return

def initialConvertFilesToCSV():
    
    for i in range (0 , 1): ##for i in range (0 , numGeoms):
        
        geometry = testGeoms[i]
        print(i)
        
        for j in range (0, 1):  ##for j in range (0, (numFilesPerGeom)):
            
            index = (2 * i) + j
            print(index)
            #fileLocation = createFullPath( geometry, file_names[index], False, True, False)
            fileLocation = testFileLocations[index]
            
            saveFolderPath = createFullPath( geometry, None, True, False, True)
            
            #newFileName = file_names[index] + ".csv"
            newFileName = testFileNames[index]
            
            data = readData(fileLocation) ## Reads the existing text file and stores as dataframe
            
            createCSV(data, newFileName, saveFolderPath)
            
    return

def cleanRawData ():
    
    ## Converts to consistent units
    ## Adds/corrects column headers
    ## Adjusts column order
    ## Removes any blank or erroneous values
    
    
    for i in range (0 , 1): ##for i in range (0 , numGeoms):
        
        geometry = testGeoms[i]
        print(i)
        
        for j in range (0, (1)):  ##for j in range (0, (numFilesPerGeom)):
            
            index = (2 * i) + j
            print(index)
            
            ## File Location Information ##
            #csvFileName = file_names[index] + ".csv"

            #fileLocation = createFullPath( geometry, csvFileName , False, True, False)
            fileLocation = testFileLocations[index]
            saveFolderPath = createFullPath( geometry, None, True, False, True)
            #newFileName = file_names[index] + ".csv"
            newFileName = testFileNames[index]
            ## Read the data into a dataframe ##
            dataS1 = readData(fileLocation) ## Reads the existing text file and stores as dataframe
            
            numLines = len(dataS1.index)
            

            
            dataS2 = addColumns(dataS1, numLines, i, j)

            
            dataS3 = renameColumns(dataS2)
            
            dataS4 = reorderColumns(dataS3)           
            
            
            createCSV(dataS4, newFileName, saveFolderPath)
    
    return

def renameColumns (data):
    
    ## Enforces consistent and accurate column names
    ## Names are as follows:
        
        # U_inf
        # nose_r
        # geometry
        # x_coord
        # y_coord
        # p_static
        # rho
        # v_x
        # v_y
        # mach
        # T_static
    
    columnNames = ['x','y','p','rho','u','v','T','M_inf','noseArcRadius']
    
    data.columns = columnNames
        
    
    return data

def reorderColumns (data):
    
    ## Enforces consistent and hierarchical order
    ## Order is as follows:
        
        # geometry
        # nose_r
        # U_inf
        # x_coord
        # y_coord
        # p_static
        # T_static
        # rho
        # v_x
        # v_y
        # mach
        
    reorderedData = data[['M_inf','noseArcRadius','x','y','p','T','rho','u','v',]]
        
        
    return reorderedData

def addColumns (olddata, linesCount, geometryNumber , M_infLookupPosition):
    
    #M_infList = [Minf[M_infLookupPosition]] * linesCount
        
    #nose_rList = [nose_r[geometryNumber]] * linesCount
        

    M_infList = [testMinf[M_infLookupPosition]] * linesCount
    nose_rList = [testNose_r[geometryNumber]] * linesCount    

    
    olddata['M_inf'] = M_infList
    olddata['noseArcRadius'] = nose_rList
    
    data = olddata.drop(['nodenumber','     mach-number'], axis = 1)

    return data

def compileDatasetBySplit(splitType, datasetName):
    
    assert splitType in ['train', 'val', 'test'], "Invalid split type"
    
    compiledData = []
    referenceColumns = None
    
    
    for i in range(0, numGeoms):
        
        geometry = geometryNames[i]
        
        
        ## Select case range based on split ##
        if splitType == 'train':
            j_range = range(0, 10)
            
        elif splitType == 'val':
            j_range = range(10, 12)
            
        elif splitType == 'test':
            j_range = range(12, 14)
        
        
        for j in j_range:
            
            index = (numFilesPerGeom * i) + j
            
            csvFileName = file_names[index] + ".csv"
            
            fileLocation = createFullPath(geometry, csvFileName, False, True, False)
            
            
            ## Read data ##
            data = pd.read_csv(fileLocation)
            
            
            ## --- Consistency Checks --- ##
            
            if referenceColumns is None:
                referenceColumns = list(data.columns)
            else:
                assert list(data.columns) == referenceColumns, \
                    f"Column mismatch in file: {csvFileName}"
            
            
            assert not data.isnull().values.any(), \
                f"NaN detected in file: {csvFileName}"
            
            
            assert data['M_inf'].nunique() == 1, \
                f"Multiple M_inf values in file: {csvFileName}"
            
            assert data['noseArcRadius'].nunique() == 1, \
                f"Multiple noseArcRadius values in file: {csvFileName}"
            
            
            compiledData.append(data)
    
    
    ## Combine all data ##
    fullDataset = pd.concat(compiledData, ignore_index=True)
    
    
    ## Save ##
    savePath = writePath
    createCSV(fullDataset, datasetName, savePath)
    
    
    print(f"{datasetName} created with {len(fullDataset)} rows")
    
    
    return fullDataset

def validateCompiledDataset(data, datasetName):
    
    print(f"\n--- Validating {datasetName} ---")
    
    
    ## --- A. Shape check --- ##
    print(f"Rows: {len(data)}")
    print(f"Columns: {len(data.columns)}")
    
    
    ## --- B. Column check --- ##
    expectedColumns = ['M_inf','noseArcRadius','x','y','p','T','rho','u','v']
    
    assert list(data.columns) == expectedColumns, \
        f"Column mismatch in {datasetName}"
    
    print("Column structure OK")
    
    
    ## --- C. NaN / Inf check --- ##
    assert not data.isnull().values.any(), \
        f"NaN detected in {datasetName}"
    
    assert np.isfinite(data.values).all(), \
        f"Inf or -Inf detected in {datasetName}"
    
    print("No NaN or Inf values")
    
    
    ## --- D. Range checks --- ##
    for col in expectedColumns:
        col_min = data[col].min()
        col_max = data[col].max()
        
        print(f"{col}: min = {col_min}, max = {col_max}")
    
    
    ## --- E. Unique case parameter check --- ##
    unique_M = sorted(data['M_inf'].unique())
    unique_r = sorted(data['noseArcRadius'].unique())
    
    print(f"\nUnique Mach values ({len(unique_M)}): {unique_M}")
    print(f"Unique nose radii ({len(unique_r)}): {unique_r}")
    
    
    ## --- F. Physical consistency check (ideal gas) --- ##
    R = 287.052874
    
    p_calc = data['rho'] * R * data['T']
    
    rel_error = np.abs((data['p'] - p_calc) / data['p'])
    
    mean_error = rel_error.mean()
    max_error = rel_error.max()
    
    print(f"\nIdeal gas consistency:")
    print(f"Mean relative error = {mean_error}")
    print(f"Max relative error  = {max_error}")
    
    
    ## --- G. Velocity magnitude sanity check --- ##
    vel_mag = np.sqrt(data['u']**2 + data['v']**2)
    
    print(f"\nVelocity magnitude:")
    print(f"Min = {vel_mag.min()}, Max = {vel_mag.max()}")
    
    
    print(f"--- {datasetName} validation complete ---\n")
    
    return

def scaleDataset(data, keepDimensionalColumns = False):
    
    expectedColumns = ['M_inf','noseArcRadius','x','y','p','T','rho','u','v']
    
    assert list(data.columns) == expectedColumns, "scaleDataset error - unexpected column structure"
    
    
    scaledData = data.copy()
    
    
    ## Compute freestream velocity from Mach ##
    Uinf = scaledData['M_inf'] * aInf
    
    
    ## Non-dimensionalise inputs ##
    scaledData['noseArcRadius'] = scaledData['noseArcRadius'] / Lref
    scaledData['x'] = scaledData['x'] / Lref
    scaledData['y'] = scaledData['y'] / Lref
    
    
    ## Non-dimensionalise outputs ##
    scaledData['p'] = scaledData['p'] / (rhoInf * (Uinf ** 2))
    scaledData['T'] = scaledData['T'] / Tinf
    scaledData['rho'] = scaledData['rho'] / rhoInf
    scaledData['u'] = scaledData['u'] / Uinf
    scaledData['v'] = scaledData['v'] / Uinf
    
    
    ## Optionally retain dimensional freestream velocity for checks ##
    if keepDimensionalColumns == True:
        scaledData['U_inf'] = Uinf
    
    
    return scaledData

def createScaledDatasets():
    
    trainFilePath = writePath + "\\train_dataset.csv"
    valFilePath = writePath + "\\val_dataset.csv"
    testFilePath = writePath + "\\test_dataset.csv"
    
    
    trainData = pd.read_csv(trainFilePath)
    valData = pd.read_csv(valFilePath)
    testData = pd.read_csv(testFilePath)
    
    
    trainScaled = scaleDataset(trainData, keepDimensionalColumns = True)
    valScaled = scaleDataset(valData, keepDimensionalColumns = True)
    testScaled = scaleDataset(testData, keepDimensionalColumns = True)
    
    
    createCSV(trainScaled, "train_dataset_scaled.csv", writePath)
    createCSV(valScaled, "val_dataset_scaled.csv", writePath)
    createCSV(testScaled, "test_dataset_scaled.csv", writePath)
    
    
    return trainScaled, valScaled, testScaled

def validateScaledDataset(data, datasetName):
    
    print(f"\n--- Validating scaled {datasetName} ---")
    
    
    assert not data.isnull().values.any(), f"NaN detected in scaled {datasetName}"
    assert np.isfinite(data.values).all(), f"Inf or -Inf detected in scaled {datasetName}"
    
    
    for columnName in data.columns:
        
        columnMin = data[columnName].min()
        columnMax = data[columnName].max()
        
        print(f"{columnName}: min = {columnMin}, max = {columnMax}")
    
    
    print(f"--- Scaled {datasetName} validation complete ---\n")
    
    
    return

def findShoulderExpansionMinimum(
    filePath,
    yCut,
    xSearchMin,
    xSearchMax,
    numPoints = 3000,
    pressureColumn = 'p',
    xColumn = 'x',
    yColumn = 'y',
    interpolationMethod = 'linear',
    applySmoothing = True,
    smoothingWindow = 51,
    smoothingPolyOrder = 3
):
    
    ## Read the case data ##
    data = pd.read_csv(filePath)
    
    
    ## Check the required columns exist ##
    requiredColumns = [xColumn, yColumn, pressureColumn]
    
    for columnName in requiredColumns:
        assert columnName in data.columns, f"Missing column: {columnName}"
    
    
    ## Extract raw point data ##
    xValues = data[xColumn].to_numpy(dtype = np.float64)
    yValues = data[yColumn].to_numpy(dtype = np.float64)
    pValues = data[pressureColumn].to_numpy(dtype = np.float64)
    
    
    ## Define the horizontal line ##
    xMin = np.min(xValues)
    xMax = np.max(xValues)
    
    xLine = np.linspace(xMin, xMax, numPoints)
    yLine = np.full_like(xLine, yCut, dtype = np.float64)
    
    
    ## Interpolate pressure onto the line ##
    sourcePoints = np.column_stack((xValues, yValues))
    samplePoints = np.column_stack((xLine, yLine))
    
    pLine = griddata(sourcePoints, pValues, samplePoints, method = interpolationMethod)
    
    
    ## Fill any interpolation gaps using nearest-neighbour ##
    if np.any(np.isnan(pLine)):
        
        pLineNearest = griddata(sourcePoints, pValues, samplePoints, method = 'nearest')
        pLine = np.where(np.isnan(pLine), pLineNearest, pLine)
    
    
    ## Optional smoothing ##
    if applySmoothing == True:
        
        ## Enforce sensible odd smoothing window ##
        if smoothingWindow >= len(pLine):
            smoothingWindow = len(pLine) - 1
        
        if smoothingWindow % 2 == 0:
            smoothingWindow = smoothingWindow - 1
        
        if smoothingWindow < 5:
            smoothingWindow = 5
        
        pLineProcessed = savgol_filter(pLine, smoothingWindow, smoothingPolyOrder)
    
    else:
        
        pLineProcessed = pLine.copy()
    
    
    ## Restrict search to shoulder-expansion region ##
    searchMask = (xLine >= xSearchMin) & (xLine <= xSearchMax)
    
    assert np.any(searchMask), "No points found inside the search window"
    
    
    xSearch = xLine[searchMask]
    pSearch = pLineProcessed[searchMask]
    
    
    ## Identify the minimum in the chosen shoulder-expansion window ##
    minIndexLocal = np.argmin(pSearch)
    
    xMinimum = xSearch[minIndexLocal]
    pMinimum = pSearch[minIndexLocal]
    
    ## Plot the result ##
    plt.figure(figsize = (12, 5))
    
    plt.plot(xLine, pLine, linewidth = 1.5, alpha = 0.5, label = 'Interpolated line')
    plt.plot(xLine, pLineProcessed, linewidth = 2.0, label = 'Processed line')

    plt.axvline(0.0, linestyle = '--', linewidth = 1, label = 'Shoulder')
    plt.axvline(xSearchMin, linestyle = ':', linewidth = 1, label = 'Search window')
    plt.axvline(xSearchMax, linestyle = ':', linewidth = 1)

    plt.scatter(xMinimum, pMinimum, s = 60, zorder = 5, label = 'Detected minimum')

    plt.xlabel('x')
    plt.ylabel(pressureColumn)
    plt.title(f'Shoulder Expansion Minimum | y = {yCut}')

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    ## Return useful outputs ##
    result = {
        'xMinimum': xMinimum,
        'pMinimum': pMinimum,
        'yCut': yCut,
        'xSearchMin': xSearchMin,
        'xSearchMax': xSearchMax
    }
    
    lineCutData = pd.DataFrame({
        'xLine': xLine,
        'yLine': yLine,
        'pLine': pLine,
        'pLineProcessed': pLineProcessed
    })
    
    
    return result, lineCutData

def findShoulderExpansionMinimumAndAngle(
    filePath,
    yCut,
    xSearchMin,
    xSearchMax,
    numPoints = 3000,
    pressureColumn = 'p',
    xColumn = 'x',
    yColumn = 'y',
    interpolationMethod = 'linear',
    applySmoothing = True,
    smoothingWindow = 51,
    smoothingPolyOrder = 3,
    shoulderX = 0.0,
    shoulderY = 0.0,
    plotResult = True
):
    
    result, lineCutData = findShoulderExpansionMinimum(
        filePath,
        yCut,
        xSearchMin,
        xSearchMax,
        numPoints = numPoints,
        pressureColumn = pressureColumn,
        xColumn = xColumn,
        yColumn = yColumn,
        interpolationMethod = interpolationMethod,
        applySmoothing = applySmoothing,
        smoothingWindow = smoothingWindow,
        smoothingPolyOrder = smoothingPolyOrder
    )
    
    
    xMinimum = result['xMinimum']
    pMinimum = result['pMinimum']
    
    
    deltaX = xMinimum - shoulderX
    deltaY = yCut - shoulderY
    
    
    assert deltaX != 0.0, "Angle calculation error - minimum lies directly above shoulder"
    
    
    angleRad = np.arctan(deltaY / deltaX)
    angleDeg = np.degrees(angleRad)
    
    
    result['angleRad'] = angleRad
    result['angleDeg'] = angleDeg
    result['deltaX'] = deltaX
    result['deltaY'] = deltaY
    
    if plotResult == True:
        ## Replot with angle information ##
        plt.figure(figsize = (12, 5))
    
        plt.plot(lineCutData['xLine'], lineCutData['pLine'], linewidth = 1.5, alpha = 0.5, label = 'Interpolated line')
        plt.plot(lineCutData['xLine'], lineCutData['pLineProcessed'], linewidth = 2.0, label = 'Processed line')
    
        plt.axvline(shoulderX, linestyle = '--', linewidth = 1, label = 'Shoulder')
        plt.axvline(xSearchMin, linestyle = ':', linewidth = 1, label = 'Search window')
        plt.axvline(xSearchMax, linestyle = ':', linewidth = 1)
    
        plt.scatter(xMinimum, pMinimum, s = 60, zorder = 5, label = 'Detected minimum')
    
        plt.xlabel('x')
        plt.ylabel(pressureColumn)
        plt.title(f'Shoulder Expansion Minimum and Angle | y = {yCut} | angle = {angleDeg:.3f} deg')
    
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    
    return result, lineCutData    
    

def processAllCasesForShoulderAngle(
    yCut,
    xSearchMin,
    xSearchMax,
    numPoints = 3000,
    pressureColumn = 'p',
    xColumn = 'x',
    yColumn = 'y',
    interpolationMethod = 'linear',
    applySmoothing = True,
    smoothingWindow = 51,
    smoothingPolyOrder = 3,
    shoulderX = 0.0,
    shoulderY = 0.0,
    saveResults = False,
    outputFileName = "shoulder_expansion_angles.csv"
):
    
    resultsList = []
    
    
    for i in range(0, numGeoms):
        
        geometry = geometryNames[i]
        
        
        for j in range(0, numFilesPerGeom):
            
            index = (numFilesPerGeom * i) + j
            
            csvFileName = file_names[index] + ".csv"
            fileLocation = createFullPath(geometry, csvFileName, False, True, False)
            
            
            result, lineCutData = findShoulderExpansionMinimumAndAngle(
                fileLocation,
                yCut,
                xSearchMin,
                xSearchMax,
                numPoints = numPoints,
                pressureColumn = pressureColumn,
                xColumn = xColumn,
                yColumn = yColumn,
                interpolationMethod = interpolationMethod,
                applySmoothing = applySmoothing,
                smoothingWindow = smoothingWindow,
                smoothingPolyOrder = smoothingPolyOrder,
                shoulderX = shoulderX,
                shoulderY = shoulderY,
                plotResult = False
            )
            
            
            caseResult = {
                'geometry': geometry,
                'fileName': file_names[index],
                'M_inf': Minf[j],
                'noseArcRadius': nose_r[i],
                'yCut': result['yCut'],
                'xSearchMin': result['xSearchMin'],
                'xSearchMax': result['xSearchMax'],
                'xMinimum': result['xMinimum'],
                'pMinimum': result['pMinimum'],
                'deltaX': result['deltaX'],
                'deltaY': result['deltaY'],
                'angleRad': result['angleRad'],
                'angleDeg': result['angleDeg']
            }
            
            resultsList.append(caseResult)
    
    
    resultsData = pd.DataFrame(resultsList)
    
    
    if saveResults == True:
        
        outputPath = writePath + "\\" + outputFileName
        resultsData.to_csv(outputPath, index = False)
    
    
    return resultsData
##### Main #####

cleanRawData()