import os
import numpy as np
import pandas as pd


from pinn_testing import (
    createStructuredGrid,
    interpolateCfdPressureToGrid,
    reconstructDimensionalPressureField
)

from pinn_core import loadTrainedModel
from pinn_geometry import createGeometryMask, applyGeometryMask


## Constants ##

radiusLabelMap = {
    0.000: "R0",
    0.010: "R10",
    0.020: "R20",
    0.025: "R25",
    0.030: "R30",
    0.040: "R40",
    0.050: "R50"
}

categoryOrder = ["C1", "C2", "C3", "C4"]


## Utility Functions ##

def findNearestRadiusKey(radiusValue):
    
    radiusKeys = np.array(list(radiusLabelMap.keys()), dtype = np.float64)
    nearestIndex = int(np.argmin(np.abs(radiusKeys - radiusValue)))
    nearestKey = float(radiusKeys[nearestIndex])
    
    
    return nearestKey


def addSingleRadiusLabel(radiusValue):
    
    nearestKey = findNearestRadiusKey(radiusValue)
    radiusLabel = radiusLabelMap[nearestKey]
    
    
    return radiusLabel


def ensureRequiredColumns(dataFrame, requiredColumns, dataFrameName = "dataFrame"):
    
    missingColumns = [columnName for columnName in requiredColumns if columnName not in dataFrame.columns]
    
    if len(missingColumns) > 0:
        raise ValueError(f"{dataFrameName} is missing required columns: {missingColumns}")
    
    
    return


## Loading / Standardisation Functions ##

def loadSweepSummaries(fieldSummaryPath, metricSummaryPath):
    
    if os.path.exists(fieldSummaryPath) is False:
        raise FileNotFoundError(f"Field summary file not found: {fieldSummaryPath}")
    
    if os.path.exists(metricSummaryPath) is False:
        raise FileNotFoundError(f"Metric summary file not found: {metricSummaryPath}")
    
    fieldSummaryDf = pd.read_csv(fieldSummaryPath)
    metricSummaryDf = pd.read_csv(metricSummaryPath)
    
    fieldSummaryDf.columns = fieldSummaryDf.columns.str.strip()
    metricSummaryDf.columns = metricSummaryDf.columns.str.strip()
    
    
    return fieldSummaryDf, metricSummaryDf


def addReportLabels(summaryDf):
    
    ensureRequiredColumns(summaryDf, ["noseRadiusValue"], "summaryDf")
    
    updatedDf = summaryDf.copy()
    
    updatedDf["radiusLabel"] = updatedDf["noseRadiusValue"].apply(addSingleRadiusLabel)
    updatedDf["radiusMm"] = 1000.0 * updatedDf["noseRadiusValue"]
    
    
    return updatedDf


def sortCaseCategories(summaryDf):
    
    ensureRequiredColumns(summaryDf, ["category"], "summaryDf")
    
    updatedDf = summaryDf.copy()
    
    updatedDf["category"] = pd.Categorical(
        updatedDf["category"],
        categories = categoryOrder,
        ordered = True
    )
    
    sortColumns = ["category"]
    
    if "noseRadiusValue" in updatedDf.columns:
        sortColumns.append("noseRadiusValue")
    
    if "M_infValue" in updatedDf.columns:
        sortColumns.append("M_infValue")
    
    updatedDf = updatedDf.sort_values(sortColumns).reset_index(drop = True)
    
    
    return updatedDf


def standardiseSummaryDataFrame(summaryDf):
    
    updatedDf = addReportLabels(summaryDf)
    updatedDf = rebuildCaseCategories(updatedDf)
    updatedDf = sortCaseCategories(updatedDf)
    
    
    return updatedDf


## Figure / Table Data Preparation Functions ##

def buildFieldRmseHeatmapTable(fieldSummaryDf):
    
    requiredColumns = [
        "M_infValue",
        "noseRadiusValue",
        "pressureRmse"
    ]
    
    ensureRequiredColumns(fieldSummaryDf, requiredColumns, "fieldSummaryDf")
    
    workingDf = standardiseSummaryDataFrame(fieldSummaryDf)
    
    radiusSortOrder = ["R0", "R10", "R20", "R25", "R30", "R40", "R50"]
    
    heatmapDf = workingDf.pivot_table(
        index = "radiusLabel",
        columns = "M_infValue",
        values = "pressureRmse",
        aggfunc = "mean"
    )
    
    validRowOrder = [rowName for rowName in radiusSortOrder if rowName in heatmapDf.index]
    heatmapDf = heatmapDf.reindex(validRowOrder)
    heatmapDf = heatmapDf.reindex(sorted(heatmapDf.columns), axis = 1)
    
    
    return heatmapDf


def buildMetricParityTables(metricSummaryDf):
    
    requiredColumns = [
        "category",
        "M_infValue",
        "noseRadiusValue",
        "shockStandoffCfd",
        "shockStandoffModel",
        "shoulderFanAngleCfd",
        "shoulderFanAngleModel",
        "pressureRatioCfd",
        "pressureRatioModel"
    ]
    
    ensureRequiredColumns(metricSummaryDf, requiredColumns, "metricSummaryDf")
    
    workingDf = standardiseSummaryDataFrame(metricSummaryDf)
    
    shockDf = workingDf[
        [
            "caseNameInternal",
            "caseLabelReport",
            "category",
            "M_infValue",
            "noseRadiusValue",
            "radiusLabel",
            "shockStandoffCfd",
            "shockStandoffModel"
        ]
    ].copy()
    
    shockDf = shockDf.dropna(subset = ["shockStandoffCfd", "shockStandoffModel"]).reset_index(drop = True)
    
    angleDf = workingDf[
        [
            "caseNameInternal",
            "caseLabelReport",
            "category",
            "M_infValue",
            "noseRadiusValue",
            "radiusLabel",
            "shoulderFanAngleCfd",
            "shoulderFanAngleModel"
        ]
    ].copy()
    
    angleDf = angleDf.dropna(subset = ["shoulderFanAngleCfd", "shoulderFanAngleModel"]).reset_index(drop = True)
    
    ratioDf = workingDf[
        [
            "caseNameInternal",
            "caseLabelReport",
            "category",
            "M_infValue",
            "noseRadiusValue",
            "radiusLabel",
            "pressureRatioCfd",
            "pressureRatioModel"
        ]
    ].copy()
    
    ratioDf = ratioDf.dropna(subset = ["pressureRatioCfd", "pressureRatioModel"]).reset_index(drop = True)
    
    metricParityDict = {
        "shock": shockDf,
        "angle": angleDf,
        "ratio": ratioDf
    }
    
    
    return metricParityDict


def buildMetricSummaryTable(metricSummaryDf):
    
    requiredColumns = [
        "shockStandoffAbsError",
        "shockStandoffPercentError",
        "shoulderFanAngleAbsErrorDeg",
        "shoulderFanAnglePercentError",
        "pressureRatioAbsError",
        "pressureRatioPercentError"
    ]
    
    ensureRequiredColumns(metricSummaryDf, requiredColumns, "metricSummaryDf")
    
    workingDf = metricSummaryDf.copy()
    
    summaryRows = []
    
    metricDefinitions = [
        {
            "metricName": "Shock Standoff",
            "absColumn": "shockStandoffAbsError",
            "pctColumn": "shockStandoffPercentError"
        },
        {
            "metricName": "Shoulder Fan Angle",
            "absColumn": "shoulderFanAngleAbsErrorDeg",
            "pctColumn": "shoulderFanAnglePercentError"
        },
        {
            "metricName": "Pressure Ratio",
            "absColumn": "pressureRatioAbsError",
            "pctColumn": "pressureRatioPercentError"
        }
    ]
    
    for metricDef in metricDefinitions:
        
        absSeries = pd.to_numeric(workingDf[metricDef["absColumn"]], errors = "coerce").dropna()
        pctSeries = pd.to_numeric(workingDf[metricDef["pctColumn"]], errors = "coerce").dropna()
        
        summaryRow = {
            "Metric": metricDef["metricName"],
            "MeanAbsError": absSeries.mean() if len(absSeries) > 0 else np.nan,
            "MeanPercentError": pctSeries.mean() if len(pctSeries) > 0 else np.nan,
            "MaxPercentError": pctSeries.max() if len(pctSeries) > 0 else np.nan,
            "StdPercentError": pctSeries.std(ddof = 1) if len(pctSeries) > 1 else np.nan
        }
        
        summaryRows.append(summaryRow)
    
    metricSummaryTableDf = pd.DataFrame(summaryRows)
    
    
    return metricSummaryTableDf


def buildShockErrorVsMachTable(metricSummaryDf):
    
    requiredColumns = [
        "M_infValue",
        "noseRadiusValue",
        "category",
        "shockStandoffPercentError"
    ]
    
    ensureRequiredColumns(metricSummaryDf, requiredColumns, "metricSummaryDf")
    
    workingDf = standardiseSummaryDataFrame(metricSummaryDf)
    
    shockErrorDf = workingDf[
        [
            "caseNameInternal",
            "caseLabelReport",
            "category",
            "M_infValue",
            "noseRadiusValue",
            "radiusLabel",
            "shockStandoffPercentError"
        ]
    ].copy()
    
    shockErrorDf["shockStandoffPercentError"] = pd.to_numeric(
        shockErrorDf["shockStandoffPercentError"],
        errors = "coerce"
    )
    
    shockErrorDf = shockErrorDf.dropna(subset = ["shockStandoffPercentError"]).reset_index(drop = True)
    shockErrorDf = shockErrorDf.sort_values(["noseRadiusValue", "M_infValue"]).reset_index(drop = True)
    
    
    return shockErrorDf


def buildCategorySummaryTable(fieldSummaryDf, metricSummaryDf):
    
    fieldRequiredColumns = ["category", "pressureRmse"]
    metricRequiredColumns = [
        "category",
        "shockStandoffPercentError",
        "shoulderFanAnglePercentError",
        "pressureRatioPercentError"
    ]
    
    ensureRequiredColumns(fieldSummaryDf, fieldRequiredColumns, "fieldSummaryDf")
    ensureRequiredColumns(metricSummaryDf, metricRequiredColumns, "metricSummaryDf")
    
    fieldDf = standardiseSummaryDataFrame(fieldSummaryDf)
    metricDf = standardiseSummaryDataFrame(metricSummaryDf)
    
    fieldGroupedDf = fieldDf.groupby("category", observed = True).agg(
        fieldRmseMean = ("pressureRmse", "mean"),
        fieldRmseStd = ("pressureRmse", "std"),
        fieldMaeMean = ("pressureMae", "mean"),
        fieldMaeStd = ("pressureMae", "std"),
        fieldMapeMean = ("pressureMeanAbsPercentError", "mean"),
        fieldMapeStd = ("pressureMeanAbsPercentError", "std")
    ).reset_index()
    
    metricGroupedDf = metricDf.groupby("category", observed = True).agg(
        shockPctMean = ("shockStandoffPercentError", "mean"),
        shockPctStd = ("shockStandoffPercentError", "std"),
        anglePctMean = ("shoulderFanAnglePercentError", "mean"),
        anglePctStd = ("shoulderFanAnglePercentError", "std"),
        ratioPctMean = ("pressureRatioPercentError", "mean"),
        ratioPctStd = ("pressureRatioPercentError", "std")
    ).reset_index()
    
    categorySummaryDf = pd.merge(fieldGroupedDf, metricGroupedDf, on = "category", how = "outer")
    categorySummaryDf["category"] = pd.Categorical(categorySummaryDf["category"], categories = categoryOrder, ordered = True)
    categorySummaryDf = categorySummaryDf.sort_values("category").reset_index(drop = True)
    
    
    return categorySummaryDf


## Next-Stage Functions ##

def buildWorstCaseTable(metricSummaryDf, topN = 5):
    
    raise NotImplementedError("buildWorstCaseTable has not yet been implemented.")


def buildRepresentativeCaseSelectionTable(fieldSummaryDf, metricSummaryDf):
    
    raise NotImplementedError("buildRepresentativeCaseSelectionTable has not yet been implemented.")


def selectRepresentativeCases(caseRankingDf):
    
    raise NotImplementedError("selectRepresentativeCases has not yet been implemented.")


def exportPreparedTables(outputFolder, preparedTableDict):
    
    if os.path.exists(outputFolder) is False:
        os.makedirs(outputFolder)
    
    for tableName, tableDf in preparedTableDict.items():
        
        savePath = os.path.join(outputFolder, f"{tableName}.csv")
        tableDf.to_csv(savePath, index = False)
    
    
    return


def classifyCaseCategory(noseRadiusValue, M_infValue):
    
    seenRadiusList = [0.00, 0.01, 0.02, 0.03, 0.04]
    unseenRadiusList = [0.025, 0.05]
    
    seenMachList = [1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00]
    unseenMachList = [1.25, 1.55, 1.75, 2.05]
    
    radiusKey = round(float(noseRadiusValue), 6)
    machKey = round(float(M_infValue), 6)
    
    radiusIsSeen = radiusKey in seenRadiusList
    radiusIsUnseen = radiusKey in unseenRadiusList
    
    machIsSeen = machKey in seenMachList
    machIsUnseen = machKey in unseenMachList
    
    if radiusIsSeen and machIsSeen:
        category = "C1"
    
    elif radiusIsSeen and machIsUnseen:
        category = "C2"
    
    elif radiusIsUnseen and machIsSeen:
        category = "C3"
    
    elif radiusIsUnseen and machIsUnseen:
        category = "C4"
    
    else:
        category = "UNCLASSIFIED"
    
    
    return category


def rebuildCaseCategories(summaryDf):
    
    requiredColumns = ["noseRadiusValue", "M_infValue"]
    ensureRequiredColumns(summaryDf, requiredColumns, "summaryDf")
    
    updatedDf = summaryDf.copy()
    
    updatedDf["category"] = updatedDf.apply(
        lambda row: classifyCaseCategory(row["noseRadiusValue"], row["M_infValue"]),
        axis = 1
    )
    
    updatedDf["category"] = pd.Categorical(
        updatedDf["category"],
        categories = categoryOrder,
        ordered = True
    )
    
    
    return updatedDf


def buildFieldMaeDistributionTable(fieldSummaryDf):
    
    requiredColumns = [
        "caseNameInternal",
        "caseLabelReport",
        "category",
        "pressureMae"
    ]
    
    ensureRequiredColumns(fieldSummaryDf, requiredColumns, "fieldSummaryDf")
    
    workingDf = standardiseSummaryDataFrame(fieldSummaryDf)
    
    distributionDf = workingDf[
        [
            "caseNameInternal",
            "caseLabelReport",
            "category",
            "noseRadiusValue",
            "radiusLabel",
            "M_infValue",
            "pressureMae"
        ]
    ].copy()
    
    distributionDf["pressureMae"] = pd.to_numeric(distributionDf["pressureMae"], errors = "coerce")
    distributionDf = distributionDf.dropna(subset = ["pressureMae"]).reset_index(drop = True)
    
    
    return distributionDf


def buildCaseSpecForContours(caseNameInternal, caseLabelReport, cfdFilePath, M_infValue, noseRadiusValue):
    
    caseSpec = {
        "caseNameInternal": caseNameInternal,
        "caseLabelReport": caseLabelReport,
        "cfdFilePath": cfdFilePath,
        "M_infValue": M_infValue,
        "noseRadiusValue": noseRadiusValue
    }
    
    
    return caseSpec


def buildContourComparisonCaseData(
    caseSpec,
    modelPath,
    device,
    xMin,
    xMax,
    yMin,
    yMax,
    numX,
    numY,
    pressureColumn = "p"
):
    
    xGrid, yGrid = createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY)
    
    cfdGrid = interpolateCfdPressureToGrid(
        caseSpec["cfdFilePath"],
        xGrid,
        yGrid,
        pressureColumn = pressureColumn
    )
    
    model = loadTrainedModel(modelPath, device)
    
    pinnGrid = reconstructDimensionalPressureField(
        model,
        device,
        caseSpec["M_infValue"],
        caseSpec["noseRadiusValue"],
        xGrid,
        yGrid
    )
    
    absErrorGrid = np.abs(pinnGrid - cfdGrid)
    
    solidMask = createGeometryMask(xGrid, yGrid, caseSpec["noseRadiusValue"])
    
    cfdGridMasked = applyGeometryMask(cfdGrid, solidMask)
    pinnGridMasked = applyGeometryMask(pinnGrid, solidMask)
    absErrorGridMasked = applyGeometryMask(absErrorGrid, solidMask)
    
    caseData = {
        "caseSpec": caseSpec,
        "xGrid": xGrid,
        "yGrid": yGrid,
        "cfdGrid": cfdGridMasked,
        "pinnGrid": pinnGridMasked,
        "absErrorGrid": absErrorGridMasked
    }
    
    
    return caseData
