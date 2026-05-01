import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import FormatStrFormatter

from results_data_prep import (
    loadSweepSummaries,
    buildFieldRmseHeatmapTable,
    buildCategorySummaryTable,
    buildFieldMaeDistributionTable,
    buildCaseSpecForContours,
    buildContourComparisonCaseData,
    buildMetricParityTables,
    rebuildCaseCategories
)

from pinn_core import (
    getTorchDevice,
    loadTrainedModel
)

from pinn_testing import (
    createStructuredGrid,
    interpolateCfdPressureToGrid,
    reconstructDimensionalPressureField
)

from pinn_geometry import (
    createGeometryMask,
    applyGeometryMask
)

from pinn_metrics import (
    extractAllMetrics
)

from plot_utils import (
    applyReportFigureStyle,
    getFigureSize,
    saveReportFigure,
    applyMissingCellStyle,
    finaliseAxes,
    addSubfigureLabel,
    getCategoryColourMap
)

## Paths ##
outputPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\outputs"

fieldSummaryPath = outputPath + "\\field_sweep_summary_master.csv"
metricSummaryPath = outputPath + "\\metric_sweep_summary_master.csv"

figureOutputPath = outputPath + "\\figures"


modelPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\models\best_boundary_finetune_model_corrected.pt"

contourCaseList = [
    buildCaseSpecForContours(
        "R25_M1p55",
        "Best: R25 @ M1.55",
        r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim\R25\case_R25_M1p55.csv",
        1.55,
        0.025
    ),
    buildCaseSpecForContours(
        "G03_M1p60",
        "Typical: R20 @ M1.60",
        r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim\G03\case_G03_M1p60.csv",
        1.60,
        0.02
    ),
    buildCaseSpecForContours(
        "R50_M2p05",
        "Worst: R50 @ M2.05",
        r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim\R50\case_R50_M2p05.csv",
        2.05,
        0.05
    )
]

### Resolution Controls ###

xMin = -1.0
xMax = 3.0
yMin = -0.1
yMax = 2.4

numX = 1200
numY = 750

## Figure Functions ##

### F01 ###
def plotGlobalFieldRmseHeatmap(fieldHeatmapDf, saveFolder):
    
    ## Apply global style ##
    applyReportFigureStyle()
    
    
    ## Build plotting arrays ##
    machValues = list(fieldHeatmapDf.columns)
    radiusLabels = list(fieldHeatmapDf.index)
    
    heatmapArray = fieldHeatmapDf.to_numpy(dtype = np.float64)
    heatmapMasked = np.ma.masked_invalid(heatmapArray)
    
    cmapObject = applyMissingCellStyle("viridis")
    
    
    ## Create figure ##
    fig, ax = plt.subplots(figsize = getFigureSize("full", heightScale = 1.0))
    
    imageObject = ax.imshow(
        heatmapMasked,
        aspect = "auto",
        cmap = cmapObject,
        origin = "upper"
    )
    
    
    ## Axes formatting ##
    ax.set_xticks(np.arange(len(machValues)))
    ax.set_xticklabels([f"{machValue:.2f}" for machValue in machValues], rotation = 45, ha = "right")
    
    ax.set_yticks(np.arange(len(radiusLabels)))
    ax.set_yticklabels(radiusLabels)
    
    finaliseAxes(
        ax,
        xLabel = r"Freestream Mach Number, $M_{\infty}$",
        yLabel = "Nose Radius Case",
        useGrid = False
    )
    
    
    ## Subtle cell separators ##
    ax.set_xticks(np.arange(-0.5, len(machValues), 1), minor = True)
    ax.set_yticks(np.arange(-0.5, len(radiusLabels), 1), minor = True)
    ax.grid(which = "minor", color = "white", linestyle = "-", linewidth = 0.25, alpha = 0.45)
    ax.tick_params(which = "minor", bottom = False, left = False)
    
    
    ## Colour bar ##
    cbar = fig.colorbar(imageObject, ax = ax, pad = 0.025, fraction = 0.05)
    cbar.set_label(r"Global Pressure RMSE, $p$ (Pa)", fontsize = 8)
    cbar.ax.tick_params(labelsize = 7)
    
    
    ## Tick spacing ##
    ax.tick_params(axis = "x", pad = 1)
    ax.tick_params(axis = "y", pad = 2)
    
    
    ## Tight layout and save ##
    fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F01_global_field_rmse_heatmap")
    
    plt.show()
    
    
    return fig, ax


### F02 ###
##(a)
def plotMeanErrorByCategoryFigure(categorySummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    categoryList = [str(value) for value in categorySummaryDf["category"]]
    xPositions = np.arange(len(categoryList))
    
    categoryColourMap = getCategoryColourMap()
    barColours = [categoryColourMap[categoryName] for categoryName in categoryList]
    
    fig, ax = plt.subplots(
        figsize = (9.0 / 2.54, 6.2 / 2.54)
    )
    
    ax.bar(
        xPositions,
        categorySummaryDf["fieldMaeMean"].values,
        yerr = categorySummaryDf["fieldMaeStd"].values,
        width = 0.55,
        color = barColours,
        edgecolor = "black",
        linewidth = 0.5,
        capsize = 2
    )
    
    ax.set_xticks(xPositions)
    ax.set_xticklabels(categoryList)
    
    finaliseAxes(
        ax,
        xLabel = "Category",
        yLabel = r"Mean Global Field MAE, $p$ (Pa)",
        useGrid = True
    )
    
    ax.grid(axis = "y", alpha = 0.18, linewidth = 0.5)
    ax.grid(axis = "x", visible = False)
    
    fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F02_mean_error_by_category")
    
    plt.show()
    
    return fig, ax

##(b)
def plotMeanPercentErrorByCategoryFigure(categorySummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    categoryList = [str(value) for value in categorySummaryDf["category"]]
    xPositions = np.arange(len(categoryList))
    
    categoryColourMap = getCategoryColourMap()
    barColours = [categoryColourMap[categoryName] for categoryName in categoryList]
    
    fig, ax = plt.subplots(
        figsize = (9.0 / 2.54, 6.2 / 2.54)
    )
    
    ax.bar(
        xPositions,
        categorySummaryDf["fieldMapeMean"].values,
        yerr = categorySummaryDf["fieldMapeStd"].values,
        width = 0.55,
        color = barColours,
        edgecolor = "black",
        linewidth = 0.5,
        capsize = 2
    )
    
    ax.set_xticks(xPositions)
    ax.set_xticklabels(categoryList)
    
    finaliseAxes(
        ax,
        xLabel = "Category",
        yLabel = r"Mean Global Field MAPE (\%)",
        useGrid = True
    )
    
    ax.grid(axis = "y", alpha = 0.18, linewidth = 0.5)
    ax.grid(axis = "x", visible = False)
    
    fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F02b_mean_percent_error_by_category")
    
    plt.show()
    
    return fig, ax


### F03 ###
def plotFieldMaeDistributionHistogram(fieldMaeDistributionDf, saveFolder):
    
    applyReportFigureStyle()
    
    fig, ax = plt.subplots(
        figsize = (9.0 / 2.54, 6.2 / 2.54)
    )
    
    categoryOrder = ["C1", "C2", "C3", "C4"]
    categoryColourMap = getCategoryColourMap()
    
    histogramData = []
    histogramColours = []
    
    for categoryName in categoryOrder:
        
        categoryDf = fieldMaeDistributionDf[
            fieldMaeDistributionDf["category"] == categoryName
        ]
        
        if len(categoryDf) > 0:
            
            histogramData.append(
                categoryDf["pressureMae"].values
            )
            
            histogramColours.append(
                categoryColourMap[categoryName]
            )
    
    
    ax.hist(
        histogramData,
        bins = 16,
        stacked = True,
        color = histogramColours,
        edgecolor = "black",
        linewidth = 0.4,
        label = categoryOrder
    )
    
    finaliseAxes(
        ax,
        xLabel = r"Global Field MAE, $p$ (Pa)",
        yLabel = "Number of Cases",
        useGrid = False
    )
    
    ax.legend(
        frameon = False,
        fontsize = 8,
        loc = "upper right",
        title = "Category",
        title_fontsize = 8
    )
    
    fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F03_field_mae_distribution_histogram")
    
    plt.show()
    
    return fig, ax


### F04 ###
##3x2
def plotBestTypicalWorstContourComparison(caseDataList, saveFolder):
    
    applyReportFigureStyle()
    
    
    ## Shared pressure range across all CFD and PINN panels ##
    allPressureValues = []
    
    for caseData in caseDataList:
        
        cfdValues = caseData["cfdGrid"].ravel()
        pinnValues = caseData["pinnGrid"].ravel()
        
        cfdValues = cfdValues[np.isfinite(cfdValues)]
        pinnValues = pinnValues[np.isfinite(pinnValues)]
        
        if len(cfdValues) > 0:
            allPressureValues.append(np.min(cfdValues))
            allPressureValues.append(np.max(cfdValues))
        
        if len(pinnValues) > 0:
            allPressureValues.append(np.min(pinnValues))
            allPressureValues.append(np.max(pinnValues))
    
    globalMinPressure = float(np.min(allPressureValues))
    globalMaxPressure = float(np.max(allPressureValues))
    
    
    ## Full available page width: 153 mm ##
    figureWidthInches = 15.3 / 2.54
    figureHeightInches = 8.8 / 2.54
    
    fig = plt.figure(figsize = (figureWidthInches, figureHeightInches))
    
    gridSpec = fig.add_gridspec(
        2,
        4,
        width_ratios = [1.0, 1.0, 1.0, 0.08],
        height_ratios = [1.0, 1.0],
        wspace = 0.10,
        hspace = 0.10
    )
    
    axes = np.empty((2, 3), dtype = object)
    
    for rowIndex in range(2):
        for colIndex in range(3):
            axes[rowIndex, colIndex] = fig.add_subplot(gridSpec[rowIndex, colIndex])
    
    cbarAx = fig.add_subplot(gridSpec[:, 3])
    
    imageObject = None
    
    for caseIndex, caseData in enumerate(caseDataList):
        
        xGrid = caseData["xGrid"]
        yGrid = caseData["yGrid"]
        cfdGrid = caseData["cfdGrid"]
        pinnGrid = caseData["pinnGrid"]
        caseLabel = caseData["caseSpec"]["caseLabelReport"]
        
        
        ## -------- Top row: CFD -------- ##
        ax = axes[0, caseIndex]
        
        imageObject = ax.pcolormesh(
            xGrid,
            yGrid,
            cfdGrid,
            shading = "auto",
            cmap = "jet",
            vmin = globalMinPressure,
            vmax = globalMaxPressure
        )
        
        ax.set_aspect("equal")
        ax.set_xlim(xMin, xMax)
        ax.set_ylim(yMin, yMax)
        
        ax.set_xticklabels([])
        
        if caseIndex == 0:
            ax.set_ylabel("CFD")
        else:
            ax.set_ylabel("")
        
        ax.text(
            0.02,
            0.98,
            f"({chr(97 + caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
        
        ax.text(
            0.5,
            1.03,
            caseLabel,
            transform = ax.transAxes,
            ha = "center",
            va = "bottom",
            fontsize = 8
        )
        
        
        ## -------- Bottom row: PINN -------- ##
        ax = axes[1, caseIndex]
        
        ax.pcolormesh(
            xGrid,
            yGrid,
            pinnGrid,
            shading = "auto",
            cmap = "jet",
            vmin = globalMinPressure,
            vmax = globalMaxPressure
        )
        
        ax.set_aspect("equal")
        ax.set_xlim(xMin, xMax)
        ax.set_ylim(yMin, yMax)
        
        ax.set_xlabel(r"$x$ (m)")
        
        if caseIndex == 0:
            ax.set_ylabel("PINN")
        else:
            ax.set_ylabel("")
        
        ax.text(
            0.02,
            0.98,
            f"({chr(100 + caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
    
    
    ## Only leftmost axes keep y tick labels ##
    for rowIndex in range(2):
        for colIndex in [1, 2]:
            axes[rowIndex, colIndex].set_yticklabels([])
    
    
    ## Remove grids everywhere ##
    for ax in axes.ravel():
        ax.grid(False)
    
    
    ## Shared colour bar in dedicated column ##
    cbar = fig.colorbar(imageObject, cax = cbarAx)
    cbar.set_label(r"Static Pressure, $p$ (Pa)", fontsize = 8)
    cbar.ax.tick_params(labelsize = 7)
    
    
    fig.subplots_adjust(
        left = 0.08,
        right = 0.93,
        bottom = 0.12,
        top = 0.90,
        wspace = 0.10,
        hspace = 0.08
    )
    
    saveReportFigure(fig, saveFolder, "F04_best_typical_worst_contour_comparison")
    
    plt.show()
    
    return fig, axes

## 2x3
def plotBestTypicalWorstContourComparisonPortrait(caseDataList, saveFolder):
    
    applyReportFigureStyle()
    
    
    ## Shared pressure range across all CFD and PINN panels ##
    allPressureValues = []
    
    for caseData in caseDataList:
        
        cfdValues = caseData["cfdGrid"].ravel()
        pinnValues = caseData["pinnGrid"].ravel()
        
        cfdValues = cfdValues[np.isfinite(cfdValues)]
        pinnValues = pinnValues[np.isfinite(pinnValues)]
        
        if len(cfdValues) > 0:
            allPressureValues.append(np.min(cfdValues))
            allPressureValues.append(np.max(cfdValues))
        
        if len(pinnValues) > 0:
            allPressureValues.append(np.min(pinnValues))
            allPressureValues.append(np.max(pinnValues))
    
    globalMinPressure = float(np.min(allPressureValues))
    globalMaxPressure = float(np.max(allPressureValues))
    
    
    ## Full available page width: 153 mm ##
    figureWidthInches = 15.3 / 2.54
    figureHeightInches = 15.3 / 2.54
    
    fig = plt.figure(figsize = (figureWidthInches, figureHeightInches))
    
    gridSpec = fig.add_gridspec(
        6,
        3,
        width_ratios = [0.9, 0.9, 0.05],
        height_ratios = [0.18, 1.0, 0.18, 1.0, 0.18, 1.0],
        wspace = 0.12,
        hspace = 0.10
    )
    
    
    ## Title axes ##
    titleAxes = [
        fig.add_subplot(gridSpec[0, 0:2]),
        fig.add_subplot(gridSpec[2, 0:2]),
        fig.add_subplot(gridSpec[4, 0:2])
    ]
    
    for titleAx in titleAxes:
        titleAx.axis("off")
    
    
    ## Contour axes ##
    axes = np.empty((3, 2), dtype = object)
    
    axes[0, 0] = fig.add_subplot(gridSpec[1, 0])
    axes[0, 1] = fig.add_subplot(gridSpec[1, 1])
    
    axes[1, 0] = fig.add_subplot(gridSpec[3, 0])
    axes[1, 1] = fig.add_subplot(gridSpec[3, 1])
    
    axes[2, 0] = fig.add_subplot(gridSpec[5, 0])
    axes[2, 1] = fig.add_subplot(gridSpec[5, 1])
    
    cbarAx = fig.add_subplot(gridSpec[:, 2])
    
    imageObject = None
    
    
    ## Row titles ##
    rowTitleList = [
        "Best: R25 @ M1.55",
        "Typical: R20 @ M1.60",
        "Worst: R50 @ M2.05"
    ]
    
    for rowIndex, rowTitle in enumerate(rowTitleList):
        
        ## Three-part header in each title band ##
        titleAxes[rowIndex].text(
            0.25,
            0.4,
            "CFD",
            ha = "center",
            va = "center",
            fontsize = 8
        )
        
        titleAxes[rowIndex].text(
            0.75,
            0.4,
            "PINN",
            ha = "center",
            va = "center",
            fontsize = 8
        )
        
        titleAxes[rowIndex].text(
            0.50,
            0.75,
            rowTitle,
            ha = "center",
            va = "top",
            fontsize = 8
        )
    
    
    ## Draw panels ##
    for caseIndex, caseData in enumerate(caseDataList):
        
        xGrid = caseData["xGrid"]
        yGrid = caseData["yGrid"]
        cfdGrid = caseData["cfdGrid"]
        pinnGrid = caseData["pinnGrid"]
        
        
        ## -------- CFD -------- ##
        ax = axes[caseIndex, 0]
        
        imageObject = ax.pcolormesh(
            xGrid,
            yGrid,
            cfdGrid,
            shading = "auto",
            cmap = "jet",
            vmin = globalMinPressure,
            vmax = globalMaxPressure
        )
        
        ax.set_aspect("equal")
        ax.set_xlim(xMin, xMax)
        ax.set_ylim(yMin, yMax)
        
        if caseIndex < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$x$ (m)")
        
        if caseIndex == 1:
            ax.set_ylabel(r"$y$ (m)")
        else:
            ax.set_ylabel("")
        
        ax.text(
            0.02,
            0.98,
            f"({chr(97 + 2 * caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
        
        
        ## -------- PINN -------- ##
        ax = axes[caseIndex, 1]
        
        ax.pcolormesh(
            xGrid,
            yGrid,
            pinnGrid,
            shading = "auto",
            cmap = "jet",
            vmin = globalMinPressure,
            vmax = globalMaxPressure
        )
        
        ax.set_aspect("equal")
        ax.set_xlim(xMin, xMax)
        ax.set_ylim(yMin, yMax)
        
        if caseIndex < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$x$ (m)")
        
        ax.set_yticklabels([])
        ax.set_ylabel("")
        
        ax.text(
            0.02,
            0.98,
            f"({chr(98 + 2 * caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
    
    
    ## Remove grids ##
    for ax in axes.ravel():
        ax.grid(False)
    
    
    ## Shared colour bar ##
    cbar = fig.colorbar(imageObject, cax = cbarAx)
    cbar.set_label(r"Static Pressure, $p$ (Pa)", fontsize = 8)
    cbar.ax.tick_params(labelsize = 7)
    
    
    fig.subplots_adjust(
        left = 0.08,
        right = 0.91,
        bottom = 0.08,
        top = 0.97,
        wspace = 0.12,
        hspace = 0.10
    )
    
    saveReportFigure(fig, saveFolder, "F04_best_typical_worst_contour_comparison_portrait")
    
    plt.show()
    
    return fig, axes


### F05 ###
def plotBestTypicalWorstErrorContours(caseDataList, saveFolder):
    
    applyReportFigureStyle()
    
    
    ## Shared clipped error range across all panels ##
    allErrorValues = []
    
    for caseData in caseDataList:
        
        errorValues = caseData["absErrorGrid"].ravel()
        errorValues = errorValues[np.isfinite(errorValues)]
        
        if len(errorValues) > 0:
            allErrorValues.extend(errorValues)
    
    allErrorValues = np.asarray(allErrorValues)
    
    globalMinError = 0.0
    globalMaxError = float(np.percentile(allErrorValues, 98.0))
    
    contourLevels = np.linspace(globalMinError, globalMaxError, 160)
    
    
    ## Full available page width: 153 mm ##
    figureWidthInches = 15.3 / 2.54
    figureHeightInches = 6.0 / 2.54
    
    fig = plt.figure(figsize = (figureWidthInches, figureHeightInches))
    
    gridSpec = fig.add_gridspec(
        1,
        4,
        width_ratios = [1.0, 1.0, 1.0, 0.055],
        wspace = 0.10
    )
    
    axes = [
        fig.add_subplot(gridSpec[0, 0]),
        fig.add_subplot(gridSpec[0, 1]),
        fig.add_subplot(gridSpec[0, 2])
    ]
    
    cbarAx = fig.add_subplot(gridSpec[0, 3])
    
    imageObject = None
    
    
    ## Plot panels ##
    for caseIndex, caseData in enumerate(caseDataList):
        
        ax = axes[caseIndex]
        
        xGrid = caseData["xGrid"]
        yGrid = caseData["yGrid"]
        absErrorGrid = caseData["absErrorGrid"]
        caseLabel = caseData["caseSpec"]["caseLabelReport"]
        
        imageObject = ax.contourf(
            xGrid,
            yGrid,
            absErrorGrid,
            levels = contourLevels,
            cmap = "inferno",
            vmin = globalMinError,
            vmax = globalMaxError,
        )
        
        ax.set_aspect("equal")
        ax.set_xlim(xMin, xMax)
        ax.set_ylim(yMin, yMax)
        ax.grid(False)
        
        ax.text(
            0.02,
            0.98,
            f"({chr(97 + caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
        
        ax.text(
            0.50,
            1.03,
            caseLabel,
            transform = ax.transAxes,
            ha = "center",
            va = "bottom",
            fontsize = 8
        )
        
        ax.set_xlabel(r"$x$ (m)")
        
        if caseIndex == 0:
            ax.set_ylabel(r"$y$ (m)")
        else:
            ax.set_yticklabels([])
    
    
    ## Shared colour bar ##
    cbar = fig.colorbar(imageObject, cax = cbarAx)
    cbar.set_label(
        r"Absolute Pressure Error, p (Pa)",
        fontsize = 7
    )
    cbar.ax.tick_params(labelsize = 7)
    
    
    fig.subplots_adjust(
        left = 0.075,
        right = 0.90,
        bottom = 0.18,
        top = 0.84,
        wspace = 0.10
    )
    
    saveReportFigure(fig, saveFolder, "F05_best_typical_worst_error_contours")
    
    plt.show()
    
    return fig, axes


### F06 ###
def extractNearestHorizontalLine(xGrid, yGrid, valueGrid, lineY):
    
    yValues = yGrid[:, 0]
    nearestIndex = int(np.argmin(np.abs(yValues - lineY)))
    
    xLine = xGrid[nearestIndex, :]
    valueLine = valueGrid[nearestIndex, :]
    actualLineY = yGrid[nearestIndex, 0]
    
    return xLine, valueLine, actualLineY

def plotBowShockPressureLineCuts(caseDataList, saveFolder):
    
    applyReportFigureStyle()
    
    lineY = -0.1
    xWindowHalfWidth = 0.18
    
    fig = plt.figure(figsize = (15.3 / 2.54, 5.8 / 2.54))
    
    gridSpec = fig.add_gridspec(
        1,
        3,
        wspace = 0.18
    )
    
    axes = [
        fig.add_subplot(gridSpec[0, 0]),
        fig.add_subplot(gridSpec[0, 1]),
        fig.add_subplot(gridSpec[0, 2])
    ]
    
    globalPressureMin = np.inf
    globalPressureMax = -np.inf
    lineDataList = []
    
    
    ## Prepare line data and x-windows ##
    for caseData in caseDataList:
        
        xGrid = caseData["xGrid"]
        yGrid = caseData["yGrid"]
        cfdGrid = caseData["cfdGrid"]
        pinnGrid = caseData["pinnGrid"]
        
        xLine, cfdLine, actualLineY = extractNearestHorizontalLine(
            xGrid,
            yGrid,
            cfdGrid,
            lineY
        )
        
        _, pinnLine, _ = extractNearestHorizontalLine(
            xGrid,
            yGrid,
            pinnGrid,
            lineY
        )
        
        finiteMask = np.isfinite(cfdLine) & np.isfinite(pinnLine)
        
        xLine = xLine[finiteMask]
        cfdLine = cfdLine[finiteMask]
        pinnLine = pinnLine[finiteMask]
        
        cfdGradient = np.gradient(cfdLine, xLine)
        shockIndex = int(np.argmax(cfdGradient))
        shockX = xLine[shockIndex]
        
        xMinLocal = shockX - xWindowHalfWidth
        xMaxLocal = shockX + xWindowHalfWidth
        
        windowMask = (xLine >= xMinLocal) & (xLine <= xMaxLocal)
        
        globalPressureMin = min(
            globalPressureMin,
            float(np.min(cfdLine[windowMask])),
            float(np.min(pinnLine[windowMask]))
        )
        
        globalPressureMax = max(
            globalPressureMax,
            float(np.max(cfdLine[windowMask])),
            float(np.max(pinnLine[windowMask]))
        )
        
        lineDataList.append(
            {
                "xLine": xLine,
                "cfdLine": cfdLine,
                "pinnLine": pinnLine,
                "shockX": shockX,
                "xMinLocal": xMinLocal,
                "xMaxLocal": xMaxLocal,
                "actualLineY": actualLineY,
                "caseLabel": caseData["caseSpec"]["caseLabelReport"]
            }
        )
    
    ## Shared x limits across all panels ##
    globalXMin = min(item["xMinLocal"] for item in lineDataList)
    globalXMax = max(item["xMaxLocal"] for item in lineDataList)
    
    ## Add margin to shared y-limits ##
    pressureRange = globalPressureMax - globalPressureMin
    yMinLocal = globalPressureMin - 0.05 * pressureRange
    yMaxLocal = globalPressureMax + 0.05 * pressureRange
    
    
    ## Plot panels ##
    for caseIndex, lineData in enumerate(lineDataList):
        
        ax = axes[caseIndex]
        
        ax.plot(
            lineData["xLine"],
            lineData["cfdLine"],
            label = "CFD",
            linewidth = 1.0
        )
        
        ax.plot(
            lineData["xLine"],
            lineData["pinnLine"],
            label = "PINN",
            linewidth = 1.0,
            linestyle = "--"
        )
        
        ax.axvline(
            lineData["shockX"],
            color = "black",
            linestyle = ":",
            linewidth = 0.8
        )
        
        ax.text(
            0.02,
            0.98,
            f"({chr(97 + caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
        
        ax.set_title(lineData["caseLabel"], fontsize = 8, pad = 4)
        ax.set_xlabel(r"$x$ (m)")
        ax.set_xlim(globalXMin, globalXMax)
        ax.set_ylim(yMinLocal, yMaxLocal)
        ax.grid(False)
        
        if caseIndex == 0:
            ax.set_ylabel(r"Static Pressure, $p$ (Pa)")
        else:
            ax.set_yticklabels([])
    
    axes[0].legend(
        frameon = False,
        fontsize = 7,
        loc = "upper right"
    )
    
    fig.subplots_adjust(
        left = 0.08,
        right = 0.98,
        bottom = 0.18,
        top = 0.86,
        wspace = 0.18
    )
    
    saveReportFigure(fig, saveFolder, "F06_bow_shock_pressure_line_cuts")
    
    plt.show()
    
    return fig, axes


### F07 ###
def plotShoulderPressureLineCuts(caseDataList, saveFolder):
    
    applyReportFigureStyle()
    
    lineY = 0.4
    xMinLocal = 0.4
    xMaxLocal = 1.35
    
    fig = plt.figure(figsize = (15.3 / 2.54, 5.8 / 2.54))
    
    gridSpec = fig.add_gridspec(
        1,
        3,
        wspace = 0.18
    )
    
    axes = [
        fig.add_subplot(gridSpec[0, 0]),
        fig.add_subplot(gridSpec[0, 1]),
        fig.add_subplot(gridSpec[0, 2])
    ]
    
    globalPressureMin = np.inf
    globalPressureMax = -np.inf
    lineDataList = []
    
    
    ## Prepare line data ##
    for caseData in caseDataList:
        
        xGrid = caseData["xGrid"]
        yGrid = caseData["yGrid"]
        cfdGrid = caseData["cfdGrid"]
        pinnGrid = caseData["pinnGrid"]
        
        xLine, cfdLine, actualLineY = extractNearestHorizontalLine(
            xGrid,
            yGrid,
            cfdGrid,
            lineY
        )
        
        _, pinnLine, _ = extractNearestHorizontalLine(
            xGrid,
            yGrid,
            pinnGrid,
            lineY
        )
        
        finiteMask = np.isfinite(cfdLine) & np.isfinite(pinnLine)
        
        xLine = xLine[finiteMask]
        cfdLine = cfdLine[finiteMask]
        pinnLine = pinnLine[finiteMask]
        
        windowMask = (xLine >= xMinLocal) & (xLine <= xMaxLocal)
        
        globalPressureMin = min(
            globalPressureMin,
            float(np.min(cfdLine[windowMask])),
            float(np.min(pinnLine[windowMask]))
        )
        
        globalPressureMax = max(
            globalPressureMax,
            float(np.max(cfdLine[windowMask])),
            float(np.max(pinnLine[windowMask]))
        )
        
        lineDataList.append(
            {
                "xLine": xLine,
                "cfdLine": cfdLine,
                "pinnLine": pinnLine,
                "actualLineY": actualLineY,
                "caseLabel": caseData["caseSpec"]["caseLabelReport"]
            }
        )
    
    
    ## Shared y-limits ##
    pressureRange = globalPressureMax - globalPressureMin
    yMinLocal = globalPressureMin - 0.08 * pressureRange
    yMaxLocal = globalPressureMax + 0.08 * pressureRange
    
    
    ## Plot panels ##
    for caseIndex, lineData in enumerate(lineDataList):
        
        ax = axes[caseIndex]
        
        ax.plot(
            lineData["xLine"],
            lineData["cfdLine"],
            label = "CFD",
            linewidth = 1.0
        )
        
        ax.plot(
            lineData["xLine"],
            lineData["pinnLine"],
            label = "PINN",
            linewidth = 1.0,
            linestyle = "--"
        )
        
        ax.text(
            0.02,
            0.98,
            f"({chr(97 + caseIndex)})",
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
        
        ax.set_title(lineData["caseLabel"], fontsize = 8, pad = 4)
        ax.set_xlabel(r"$x$ (m)")
        ax.set_xlim(xMinLocal, xMaxLocal)
        ax.set_ylim(yMinLocal, yMaxLocal)
        ax.grid(False)
        
        if caseIndex == 0:
            ax.set_ylabel(r"Static Pressure, $p$ (Pa)")
        else:
            ax.set_yticklabels([])
    
    axes[0].legend(
        frameon = False,
        fontsize = 7,
        loc = "upper right"
    )
    
    fig.subplots_adjust(
        left = 0.08,
        right = 0.98,
        bottom = 0.18,
        top = 0.86,
        wspace = 0.18
    )
    
    saveReportFigure(fig, saveFolder, "F07_shoulder_pressure_line_cuts")
    
    plt.show()
    
    return fig, axes


### F11 ###
## Combines F08, F09, F10
def plotMetricParityComparison(metricParityDict, saveFolder):
    
    applyReportFigureStyle()
    
    categoryColourMap = getCategoryColourMap()
    categoryOrder = ["C1", "C2", "C3", "C4"]
    
    panelDataList = [
        {
            "dataFrame": metricParityDict["shock"],
            "xColumn": "shockStandoffCfd",
            "yColumn": "shockStandoffModel",
            "xLabel": r"CFD Shock Standoff, $\delta$ (m)",
            "yLabel": r"PINN Shock Standoff, $\delta$ (m)",
            "panelLabel": "(a)",
            "title": "Shock Standoff"
        },
        {
            "dataFrame": metricParityDict["angle"],
            "xColumn": "shoulderFanAngleCfd",
            "yColumn": "shoulderFanAngleModel",
            "xLabel": r"CFD Fan Angle, $\theta$ (deg)",
            "yLabel": r"PINN Fan Angle, $\theta$ (deg)",
            "panelLabel": "(b)",
            "title": "Fan Angle"
        },
        {
            "dataFrame": metricParityDict["ratio"],
            "xColumn": "pressureRatioCfd",
            "yColumn": "pressureRatioModel",
            "xLabel": r"CFD Pressure Ratio",
            "yLabel": r"PINN Pressure Ratio",
            "panelLabel": "(c)",
            "title": "Pressure Ratio"
        }
    ]
    
    
    ## Fixed manual layout for equal visual spacing ##
    fig = plt.figure(figsize = (15.3 / 2.54, 6.4 / 2.54))
    
    axes = [
        fig.add_axes([0.075, 0.270, 0.220, 0.570]),
        fig.add_axes([0.385, 0.270, 0.220, 0.570]),
        fig.add_axes([0.720, 0.270, 0.220, 0.570])
    ]   
    
    
    for panelIndex, panelData in enumerate(panelDataList):
        
        ax = axes[panelIndex]
        dataFrame = panelData["dataFrame"]
        
        allXValues = pd.to_numeric(dataFrame[panelData["xColumn"]], errors = "coerce")
        allYValues = pd.to_numeric(dataFrame[panelData["yColumn"]], errors = "coerce")
        
        finiteMask = np.isfinite(allXValues) & np.isfinite(allYValues)
        allXValues = allXValues[finiteMask]
        allYValues = allYValues[finiteMask]
        
        allValues = np.concatenate([allXValues.values, allYValues.values])
        minValue = float(np.min(allValues))
        maxValue = float(np.max(allValues))
        valueRange = maxValue - minValue
        
        axisMin = minValue - 0.07 * valueRange
        axisMax = maxValue + 0.07 * valueRange
        
        for categoryName in categoryOrder:
            
            categoryDf = dataFrame[dataFrame["category"] == categoryName]
            
            if len(categoryDf) == 0:
                continue
            
            ax.scatter(
                categoryDf[panelData["xColumn"]],
                categoryDf[panelData["yColumn"]],
                s = 14,
                color = categoryColourMap[categoryName],
                edgecolor = "black",
                linewidth = 0.25,
                alpha = 0.90,
                label = categoryName
            )
        
        ax.plot(
            [axisMin, axisMax],
            [axisMin, axisMax],
            color = "black",
            linestyle = "--",
            linewidth = 0.8
        )
        
        ax.set_xlim(axisMin, axisMax)
        ax.set_ylim(axisMin, axisMax)
        ax.set_aspect("equal", adjustable = "box")
        
        ax.set_xlabel(panelData["xLabel"], fontsize = 8, labelpad = 3)
        ax.set_ylabel(panelData["yLabel"], fontsize = 8, labelpad = 3)
        ax.set_title(panelData["title"], fontsize = 8, pad = 4)
        ax.tick_params(labelsize = 7)
        ax.grid(False)
        
        ax.text(
            0.02,
            0.98,
            panelData["panelLabel"],
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
    
    
    ## Shared legend placed close beneath panels ##
    handles, labels = axes[0].get_legend_handles_labels()
    
    fig.legend(
        handles,
        labels,
        frameon = False,
        fontsize = 7,
        ncol = 4,
        loc = "lower center",
        bbox_to_anchor = (0.5, 0.035),
        columnspacing = 1.4,
        handletextpad = 0.4,
        borderaxespad = 0.0
    )
    
    saveReportFigure(fig, saveFolder, "F11_metric_parity_comparison")
    
    plt.show()
    
    return fig, axes


### F12 ###
def plotShockErrorVsMach(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    categoryColourMap = getCategoryColourMap()
    categoryOrder = ["C1", "C2", "C3", "C4"]
    
    plotDf = rebuildCaseCategories(metricSummaryDf.copy())
    
    plotDf["category"] = plotDf["category"].astype(str)
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["shockErrorPct"] = pd.to_numeric(plotDf["shockStandoffPercentError"], errors = "coerce")
    
    plotDf = plotDf.dropna(subset = ["machValue", "shockErrorPct"])
    
    displayLimit = 10.0
    displayDf = plotDf[plotDf["shockErrorPct"] <= displayLimit].copy()
    
    meanDf = (
        displayDf.groupby("machValue")["shockErrorPct"]
        .mean()
        .reset_index()
        .sort_values("machValue")
    )
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for categoryName in categoryOrder:
        
        categoryDf = displayDf[displayDf["category"] == categoryName]
        
        if len(categoryDf) == 0:
            continue
        
        ax.scatter(
            categoryDf["machValue"],
            categoryDf["shockErrorPct"],
            s = 20,
            color = categoryColourMap[categoryName],
            edgecolor = "black",
            linewidth = 0.25,
            alpha = 0.90,
            label = categoryName,
            zorder = 3,
            #marker = "x"
        )
    
    ax.plot(
        meanDf["machValue"],
        meanDf["shockErrorPct"],
        color = "black",
        linewidth = 1.2,
        #marker = "o",
        #markersize = 2,
        label = "Mean",
        zorder = 2
    )
    
    ax.set_xlabel(r"Freestream Mach Number, $M_{\infty}$")
    ax.set_ylabel("Shock Standoff Error (%)")
    
    ax.set_xlim(plotDf["machValue"].min() - 0.03, plotDf["machValue"].max() + 0.03)
    ax.set_ylim(0.0, displayLimit)
    
    ax.grid(False)
    
    ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 5,
        loc = "upper center",
        bbox_to_anchor = (0.50, -0.18)
    )
    
    #fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F12_shock_error_vs_mach")
    
    plt.show()
    
    return fig, ax


### F13 ###
def plotShockErrorVsRadius(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    categoryColourMap = getCategoryColourMap()
    categoryOrder = ["C1", "C2", "C3", "C4"]
    
    plotDf = rebuildCaseCategories(metricSummaryDf.copy())
    
    plotDf["category"] = plotDf["category"].astype(str)
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    plotDf["shockErrorPct"] = pd.to_numeric(plotDf["shockStandoffPercentError"], errors = "coerce")
    
    plotDf = plotDf.dropna(subset = ["radiusValue", "shockErrorPct"])
    
    displayLimit = 10.0
    displayDf = plotDf[plotDf["shockErrorPct"] <= displayLimit].copy()
    
    meanDf = (
        displayDf.groupby("radiusValue")["shockErrorPct"]
        .mean()
        .reset_index()
        .sort_values("radiusValue")
    )
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for categoryName in categoryOrder:
        
        categoryDf = displayDf[displayDf["category"] == categoryName].copy()
        
        if len(categoryDf) == 0:
            continue

        ax.scatter(
            categoryDf["radiusValue"],
            categoryDf["shockErrorPct"],
            s = 20,
            color = categoryColourMap[categoryName],
            edgecolor = "black",
            linewidth = 0.25,
            alpha = 0.90,
            label = categoryName,
            zorder = 3
        )
    
    ax.plot(
        meanDf["radiusValue"],
        meanDf["shockErrorPct"],
        color = "black",
        linewidth = 1.4,
        marker = "o",
        markersize = 2,
        label = "Mean",
        zorder = 2
    )
    
    ax.set_xlabel("Nose Radius (m)")
    ax.set_ylabel("Shock Standoff Error (%)")
    
    ax.set_xlim(-0.003, 0.053)
    ax.set_ylim(0.0, displayLimit)
    ax.grid(False)
    
    ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 5,
        loc = "upper center",
        bbox_to_anchor = (0.50, -0.18)
    )
    
    #fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F13_shock_error_vs_radius")
    
    plt.show()
    
    return fig, ax


### F14 ###
## A
def plotFanAngleErrorVsRadius(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()

    
    categoryColourMap = getCategoryColourMap()
    categoryOrder = ["C1", "C2", "C3", "C4"]
    
    plotDf = rebuildCaseCategories(metricSummaryDf.copy())
    
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    plotDf["angleErrorDeg"] = np.abs(
        pd.to_numeric(plotDf["shoulderFanAngleAbsErrorDeg"], errors = "coerce")
    )
    
    plotDf = plotDf.dropna(subset = ["radiusValue", "angleErrorDeg"])
    displayLimit = 2.5
    displayDf = plotDf[plotDf["angleErrorDeg"] <= displayLimit].copy()
    
    
    
    meanDf = (
        displayDf.groupby("radiusValue")["angleErrorDeg"]
        .mean()
        .reset_index()
        .sort_values("radiusValue")
    )
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for categoryName in categoryOrder:
        
        categoryDf = plotDf[plotDf["category"] == categoryName].copy()
        
        if len(categoryDf) == 0:
            continue

        ax.scatter(
            categoryDf["radiusValue"],
            categoryDf["angleErrorDeg"],
            s = 18,
            color = categoryColourMap[categoryName],
            edgecolor = "black",
            linewidth = 0.25,
            alpha = 0.90,
            label = categoryName
        )
    
    ax.plot(
        meanDf["radiusValue"],
        meanDf["angleErrorDeg"],
        color = "black",
        linewidth = 1.2,
        marker = "o",
        markersize = 2,
        label = "Mean"
    )
    
    ax.set_xlabel("Nose Radius (m)")
    ax.set_ylabel("Fan Angle Error (deg)")
    ax.set_ylim(0.0, displayLimit)
    
    
    ax.grid(False)
    
    ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 5,
        loc = "upper center",
        bbox_to_anchor = (0.50, -0.18)
    )
    
    #fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F14a_fan_angle_error_vs_radius")
    
    plt.show()
    
    return fig, ax

## B
def plotFanAngleErrorVsMach(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()

    
    categoryColourMap = getCategoryColourMap()
    categoryOrder = ["C1", "C2", "C3", "C4"]
    
    plotDf = rebuildCaseCategories(metricSummaryDf.copy())
    
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["angleErrorDeg"] = np.abs(
        pd.to_numeric(plotDf["shoulderFanAngleAbsErrorDeg"], errors = "coerce")
    )
    
    plotDf = plotDf.dropna(subset = ["machValue", "angleErrorDeg"])
    displayLimit = 2.5
    displayDf = plotDf[plotDf["angleErrorDeg"] <= displayLimit].copy()
    
    
    
    meanDf = (
        displayDf.groupby("machValue")["angleErrorDeg"]
        .mean()
        .reset_index()
        .sort_values("machValue")
    )
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for categoryName in categoryOrder:
        
        categoryDf = plotDf[plotDf["category"] == categoryName].copy()
        
        if len(categoryDf) == 0:
            continue
        
        ax.scatter(
            categoryDf["machValue"],
            categoryDf["angleErrorDeg"],
            s = 18,
            color = categoryColourMap[categoryName],
            edgecolor = "black",
            linewidth = 0.25,
            alpha = 0.90,
            label = categoryName
        )
    
    ax.plot(
        meanDf["machValue"],
        meanDf["angleErrorDeg"],
        color = "black",
        linewidth = 1.2,
        marker = "o",
        markersize = 2,
        label = "Mean"
    )
    
    ax.set_xlabel(r"Freestream Mach Number, $M_{\infty}$")
    ax.set_ylabel("Fan Angle Error (deg)")
    ax.set_ylim(0.0, displayLimit)
    
    
    
    ax.grid(False)
    
    ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 5,
        loc = "upper center",
        bbox_to_anchor = (0.50, -0.18)
    )
    
    #fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F14b_fan_angle_error_vs_mach")
    
    plt.show()
    
    return fig, ax


### F15 ###
def plotMetricTrendsVsMach(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    plotDf = metricSummaryDf.copy()
    
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    
    requiredColumns = [
        "machValue",
        "radiusValue",
        "shockStandoffCfd",
        "shockStandoffModel",
        "shoulderFanAngleCfd",
        "shoulderFanAngleModel",
        "pressureRatioCfd",
        "pressureRatioModel"
    ]
    
    plotDf = plotDf.dropna(subset = requiredColumns)
    
    radiusLabelMap = {
        0.000: "R0",
        0.010: "R10",
        0.020: "R20",
        0.025: "R25",
        0.030: "R30",
        0.040: "R40",
        0.050: "R50"
    }
    
    radiusOrder = [0.000, 0.010, 0.020, 0.025, 0.030, 0.040, 0.050]
    
    colourList = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    radiusColourMap = {
        radiusValue: colourList[index % len(colourList)]
        for index, radiusValue in enumerate(radiusOrder)
    }
    
    panelDataList = [
        {
            "cfdColumn": "shockStandoffCfd",
            "modelColumn": "shockStandoffModel",
            "yLabel": "Shock Standoff (m)",
            "title": "Shock Standoff",
            "panelLabel": "(a)"
        },
        {
            "cfdColumn": "shoulderFanAngleCfd",
            "modelColumn": "shoulderFanAngleModel",
            "yLabel": "Fan Angle (deg)",
            "title": "Fan Angle",
            "panelLabel": "(b)"
        }
    ]
    
    fig = plt.figure(figsize = (15.3 / 2.54, 8.8 / 2.54))

    axes = [
        fig.add_axes([0.05, 0.25, 0.3, 0.58]),
        fig.add_axes([0.45, 0.25, 0.3, 0.58])
    ]
    
    for panelIndex, panelData in enumerate(panelDataList):
        
        ax = axes[panelIndex]
        
        for radiusValue in radiusOrder:
            
            radiusDf = plotDf[np.isclose(plotDf["radiusValue"], radiusValue)].copy()
            
            if len(radiusDf) == 0:
                continue
            
            radiusDf = radiusDf.sort_values("machValue")
            
            radiusLabel = radiusLabelMap[radiusValue]
            radiusColour = radiusColourMap[radiusValue]
            
            ax.plot(
                radiusDf["machValue"],
                radiusDf[panelData["cfdColumn"]],
                color = radiusColour,
                linewidth = 0.5,
                #marker = "o",
                #markersize = 2.5,
                linestyle = "-",
                label = radiusLabel
            )
            
            ax.plot(
                radiusDf["machValue"],
                radiusDf[panelData["modelColumn"]],
                color = radiusColour,
                linewidth = 0.5,
                marker = None,
                linestyle = "--"
            )
        
        #ax.set_title(panelData["title"], fontsize = 8, pad = 4)
        ax.set_xlabel(r"Freestream Mach Number, $M_{\infty}$")
        ax.set_ylabel(panelData["yLabel"])
        ax.tick_params(labelsize = 6)
        ax.grid(False)
        
        ax.text(
            0.88,
            0.98,
            panelData["panelLabel"],
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
    
    ## Geometry legend ##
    handles, labels = axes[0].get_legend_handles_labels()
    
    geometryLegend = fig.legend(
        handles,
        labels,
        frameon = False,
        fontsize = 7,
        ncol = 7,
        loc = "lower center",
        bbox_to_anchor = (0.4, 0.065),
        columnspacing = 0.9,
        handletextpad = 0.4
    )
    
    ## Line-style key ##
    solidLine = plt.Line2D([0], [0], color = "black", linewidth = 1.1, linestyle = "-")
    dashedLine = plt.Line2D([0], [0], color = "black", linewidth = 1.1, linestyle = "--")
    
    fig.legend(
        [solidLine, dashedLine],
        ["CFD", "PINN"],
        frameon = False,
        fontsize = 7,
        ncol = 2,
        loc = "lower center",
        bbox_to_anchor = (0.4, 0.005),
        columnspacing = 1.4,
        handletextpad = 0.5
    )
    
    saveReportFigure(fig, saveFolder, "F15_metric_trends_vs_mach")
    
    plt.show()
    
    return fig, axes

## b - pressure ratio vs mach
def plotPressureRatioTrendVsMach(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    plotDf = metricSummaryDf.copy()
    
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    
    requiredColumns = [
        "machValue",
        "radiusValue",
        "pressureRatioCfd",
        "pressureRatioModel"
    ]
    
    plotDf = plotDf.dropna(subset = requiredColumns)
    
    radiusLabelMap = {
        0.000: "R0",
        0.010: "R10",
        0.020: "R20",
        0.025: "R25",
        0.030: "R30",
        0.040: "R40",
        0.050: "R50"
    }
    
    radiusOrder = [0.000, 0.010, 0.020, 0.025, 0.030, 0.040, 0.050]
    
    colourList = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    radiusColourMap = {
        radiusValue: colourList[index % len(colourList)]
        for index, radiusValue in enumerate(radiusOrder)
    }
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for radiusValue in radiusOrder:
        
        radiusDf = plotDf[np.isclose(plotDf["radiusValue"], radiusValue)].copy()
        
        if len(radiusDf) == 0:
            continue
        
        radiusDf = radiusDf.sort_values("machValue")
        
        radiusLabel = radiusLabelMap[radiusValue]
        radiusColour = radiusColourMap[radiusValue]
        
        ax.plot(
            radiusDf["machValue"],
            radiusDf["pressureRatioCfd"],
            color = radiusColour,
            linewidth = 0.5,
            #marker = "o",
            #markersize = 2.5,
            linestyle = "-",
            label = radiusLabel
        )
        
        ax.plot(
            radiusDf["machValue"],
            radiusDf["pressureRatioModel"],
            color = radiusColour,
            linewidth = 0.8,
            linestyle = "--",
            alpha = 0.75
        )
    
    ax.set_xlabel(r"Freestream Mach Number, $M_{\infty}$")
    ax.set_ylabel("Pressure Ratio")
    ax.grid(False)
    
    geometryLegend = ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 4,
        loc = "upper center",
        bbox_to_anchor = (0.50, -0.18),
        columnspacing = 1.0
    )
    
    ax.add_artist(geometryLegend)
    
    solidLine = plt.Line2D([0], [0], color = "black", linewidth = 1.2, linestyle = "-")
    dashedLine = plt.Line2D([0], [0], color = "black", linewidth = 0.9, linestyle = "--")
    
    ax.legend(
        [solidLine, dashedLine],
        ["CFD", "PINN"],
        frameon = False,
        fontsize = 7,
        ncol = 2,
        loc = "upper center",
        bbox_to_anchor = (0.50, -0.34),
        columnspacing = 1.2
    )
    
    # fig.tight_layout(pad = 0.4)
    
    saveReportFigure(fig, saveFolder, "F15b_pressure_ratio_trend_vs_mach")
    
    plt.show()
    
    return fig, ax


### F16 ###
def plotPredictedShockStandoffVsRadius(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    plotDf = metricSummaryDf.copy()
    
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    plotDf["shockCfd"] = pd.to_numeric(plotDf["shockStandoffCfd"], errors = "coerce")
    plotDf["shockModel"] = pd.to_numeric(plotDf["shockStandoffModel"], errors = "coerce")
    
    plotDf = plotDf.dropna(subset = ["machValue", "radiusValue", "shockCfd", "shockModel"])
    
    selectedMachValues = [1.4, 1.6, 1.8, 2.05]
    
    colourList = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    machColourMap = {
        machValue: colourList[index % len(colourList)]
        for index, machValue in enumerate(selectedMachValues)
    }
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for machValue in selectedMachValues:
        
        machDf = plotDf[np.isclose(plotDf["machValue"], machValue)].copy()
        
        if len(machDf) == 0:
            continue
        
        machDf = machDf.sort_values("radiusValue")
        colour = machColourMap[machValue]
        
        ax.plot(
            machDf["radiusValue"],
            machDf["shockCfd"],
            color = colour,
            linewidth = 1.2,
            marker = "o",
            markersize = 2.8,
            linestyle = "-",
            label = f"M{machValue:.2f}"
        )
        
        ax.plot(
            machDf["radiusValue"],
            machDf["shockModel"],
            color = colour,
            linewidth = 1.0,
            marker = "o",
            markersize = 2.4,
            linestyle = "--"
        )
    
    ax.set_xlabel("Nose Radius (m)")
    ax.set_ylabel("Shock Standoff (m)")
    ax.grid(False)
    
    machLegend = ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 4,
        loc = "upper center",
        bbox_to_anchor = (0.42, -0.2),
        columnspacing = 1.0
    )
    
    ax.add_artist(machLegend)
    
    solidLine = plt.Line2D([0], [0], color = "black", linewidth = 1.2, linestyle = "-")
    dashedLine = plt.Line2D([0], [0], color = "black", linewidth = 1.0, linestyle = "--")
    
    ax.legend(
        [solidLine, dashedLine],
        ["CFD", "PINN"],
        frameon = False,
        fontsize = 7,
        ncol = 2,
        loc = "upper center",
        bbox_to_anchor = (0.42, -0.3),
        columnspacing = 1.2
    )
    
    saveReportFigure(fig, saveFolder, "F16_shock_standoff_vs_radius_fixed_mach")
    
    plt.show()
    
    return fig, ax


### F17 ###
def plotPredictedFanAngleVsRadius(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    plotDf = metricSummaryDf.copy()
    
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    plotDf["angleCfd"] = pd.to_numeric(plotDf["shoulderFanAngleCfd"], errors = "coerce")
    plotDf["angleModel"] = pd.to_numeric(plotDf["shoulderFanAngleModel"], errors = "coerce")
    
    plotDf = plotDf.dropna(subset = ["machValue", "radiusValue", "angleCfd", "angleModel"])
    
    selectedMachValues = [1.4, 1.6, 1.8, 2.05]
    
    colourList = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    machColourMap = {
        machValue: colourList[index % len(colourList)]
        for index, machValue in enumerate(selectedMachValues)
    }
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for machValue in selectedMachValues:
        
        machDf = plotDf[np.isclose(plotDf["machValue"], machValue)].copy()
        
        if len(machDf) == 0:
            continue
        
        machDf = machDf.sort_values("radiusValue")
        colour = machColourMap[machValue]
        
        ax.plot(
            machDf["radiusValue"],
            machDf["angleCfd"],
            color = colour,
            linewidth = 1.2,
            #marker = "o",
            #markersize = 2.8,
            linestyle = "-",
            label = f"M{machValue:.2f}"
        )
        
        ax.plot(
            machDf["radiusValue"],
            machDf["angleModel"],
            color = colour,
            linewidth = 1.0,
            #marker = "o",
            #markersize = 2.4,
            linestyle = "--"
        )
    
    ax.set_xlabel("Nose Radius (m)")
    ax.set_ylabel("Fan Angle (deg)")
    ax.grid(False)
    
    machLegend = ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 4,
        loc = "upper center",
        bbox_to_anchor = (0.42, -0.2),
        columnspacing = 1.0
    )
    
    ax.add_artist(machLegend)
    
    solidLine = plt.Line2D([0], [0], color = "black", linewidth = 1.2, linestyle = "-")
    dashedLine = plt.Line2D([0], [0], color = "black", linewidth = 1.0, linestyle = "--")
    
    ax.legend(
        [solidLine, dashedLine],
        ["CFD", "PINN"],
        frameon = False,
        fontsize = 7,
        ncol = 2,
        loc = "upper center",
        bbox_to_anchor = (0.42, -0.3),
        columnspacing = 1.2
    )
    
    saveReportFigure(fig, saveFolder, "F17_fan_angle_vs_radius_fixed_mach")
    
    plt.show()
    
    return fig, ax


### F18 ###
def plotPredictedPressureRatioVsRadius(metricSummaryDf, saveFolder):
    
    applyReportFigureStyle()
    
    plotDf = metricSummaryDf.copy()
    
    plotDf["machValue"] = pd.to_numeric(plotDf["M_infValue"], errors = "coerce")
    plotDf["radiusValue"] = pd.to_numeric(plotDf["noseRadiusValue"], errors = "coerce")
    plotDf["ratioCfd"] = pd.to_numeric(plotDf["pressureRatioCfd"], errors = "coerce")
    plotDf["ratioModel"] = pd.to_numeric(plotDf["pressureRatioModel"], errors = "coerce")
    
    plotDf = plotDf.dropna(subset = ["machValue", "radiusValue", "ratioCfd", "ratioModel"])
    
    selectedMachValues = [1.4, 1.6, 1.8, 2.05]
    
    colourList = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    machColourMap = {
        machValue: colourList[index % len(colourList)]
        for index, machValue in enumerate(selectedMachValues)
    }
    
    fig, ax = plt.subplots(figsize = (7.5 / 2.54, 6.4 / 2.54))
    
    for machValue in selectedMachValues:
        
        machDf = plotDf[np.isclose(plotDf["machValue"], machValue)].copy()
        
        if len(machDf) == 0:
            continue
        
        machDf = machDf.sort_values("radiusValue")
        colour = machColourMap[machValue]
        
        ax.plot(
            machDf["radiusValue"],
            machDf["ratioCfd"],
            color = colour,
            linewidth = 1.2,
            marker = "o",
            markersize = 2.8,
            linestyle = "-",
            label = f"M{machValue:.2f}"
        )
        
        ax.plot(
            machDf["radiusValue"],
            machDf["ratioModel"],
            color = colour,
            linewidth = 1.0,
            marker = "o",
            markersize = 2.4,
            linestyle = "--"
        )
    
    ax.set_xlabel("Nose Radius (m)")
    ax.set_ylabel("Pressure Ratio")
    ax.grid(False)
    
    machLegend = ax.legend(
        frameon = False,
        fontsize = 7,
        ncol = 4,
        loc = "upper center",
        bbox_to_anchor = (0.42, -0.2),
        columnspacing = 1.0
    )
    
    ax.add_artist(machLegend)
    
    solidLine = plt.Line2D([0], [0], color = "black", linewidth = 1.2, linestyle = "-")
    dashedLine = plt.Line2D([0], [0], color = "black", linewidth = 1.0, linestyle = "--")
    
    ax.legend(
        [solidLine, dashedLine],
        ["CFD", "PINN"],
        frameon = False,
        fontsize = 7,
        ncol = 2,
        loc = "upper center",
        bbox_to_anchor = (0.42, -0.3),
        columnspacing = 1.2
    )
    
    saveReportFigure(fig, saveFolder, "F18_pressure_ratio_vs_radius_fixed_mach")
    
    plt.show()
    
    return fig, ax


### F19 ###
def plotPinnMetricDesignSurfaces(modelPath, saveFolder):
    
    applyReportFigureStyle()
    
    device = getTorchDevice()
    model = loadTrainedModel(modelPath, device)
    
    machSweepValues = np.linspace(1.40, 2.05, 14)
    radiusSweepValues = np.linspace(0.00, 0.05, 11)
    
    xGrid, yGrid = createStructuredGrid(
        xMin,
        xMax,
        yMin,
        yMax,
        numX,
        numY
    )
    
    shockSurface = np.full((len(machSweepValues), len(radiusSweepValues)), np.nan)
    angleSurface = np.full_like(shockSurface, np.nan)
    ratioSurface = np.full_like(shockSurface, np.nan)
    
    for machIndex, machValue in enumerate(machSweepValues):
        
        for radiusIndex, radiusValue in enumerate(radiusSweepValues):
            
            print(f"Running F19 design point: M={machValue:.3f}, r={radiusValue:.4f}")
            
            pressureGrid = reconstructDimensionalPressureField(
                model,
                device,
                machValue,
                radiusValue,
                xGrid,
                yGrid
            )
            
            solidMask = createGeometryMask(
                xGrid,
                yGrid,
                radiusValue
            )
            
            pressureGrid = applyGeometryMask(
                pressureGrid,
                solidMask
            )
            
            
            noseTipX = -0.15 - radiusValue

            metricsDict = extractAllMetrics(
                xGrid,
                yGrid,
                pressureGrid,
                radiusValue,
                machValue,
                noseTipX,
                noseTipY = -0.1,
                shoulderSearchYValue = 0.40,
                shoulderSearchXMin = 0.50,
                shoulderSearchXMax = 1.20,
                debugPlot = False
            )
            
            shockMetric = metricsDict["shockStandoff"]
            angleMetric = metricsDict["shoulderFanAngleDeg"]
            ratioMetric = metricsDict["pressureRatio"]
            
            if shockMetric["isValid"]:
                shockSurface[machIndex, radiusIndex] = shockMetric["value"]
            
            if angleMetric["isValid"]:
                angleSurface[machIndex, radiusIndex] = angleMetric["value"]
            
            if ratioMetric["isValid"]:
                ratioSurface[machIndex, radiusIndex] = ratioMetric["value"]
    
    machMesh, radiusMesh = np.meshgrid(
        machSweepValues,
        radiusSweepValues,
        indexing = "ij"
    )
    
    fig = plt.figure(figsize = (15.3 / 2.54, 8.8 / 2.54))

    axes = [
        fig.add_axes([0.070, 0.18, 0.245, 0.540]),
        fig.add_axes([0.390, 0.18, 0.245, 0.540]),
        fig.add_axes([0.710, 0.18, 0.245, 0.540])
    ]

    colorAxes = [
        fig.add_axes([0.085, 0.83, 0.215, 0.035]),
        fig.add_axes([0.405, 0.83, 0.215, 0.035]),
        fig.add_axes([0.725, 0.83, 0.215, 0.035])
    ]
    
    surfaceList = [
        {
            "surface": shockSurface,
            "title": "Shock Standoff (m)",
            "label": r"Shock Standoff (m)",
            "panel": "(a)"
        },
        {
            "surface": angleSurface,
            "title": "Fan Angle (deg)",
            "label": r"Fan Angle (deg)",
            "panel": "(b)"
        },
        {
            "surface": ratioSurface,
            "title": "Pressure Ratio",
            "label": "Pressure Ratio",
            "panel": "(c)"
        }
    ]
    
    for index, surfaceData in enumerate(surfaceList):
        
        ax = axes[index]
        
        contour = ax.contourf(
            radiusMesh,
            machMesh,
            surfaceData["surface"],
            levels = 80,
            cmap = "viridis"
        )
        
        ax.set_title(surfaceData["title"], fontsize = 8, pad = 4)
        ax.set_xlabel("Nose Radius (m)")

        if index == 0:
            ax.set_ylabel(r"Freestream Mach Number, $M_{\infty}$")
        else:
            ax.set_yticklabels([])

        ax.text(
            0.02,
            0.98,
            surfaceData["panel"],
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )

        ax.grid(False)
        
        cbar = fig.colorbar(
            contour,
            cax = colorAxes[index],
            orientation = "horizontal"
        )

        tickValues = np.linspace(
            np.nanmin(surfaceData["surface"]),
            np.nanmax(surfaceData["surface"]),
            5
        )

        cbar.set_ticks(tickValues)

        if index == 2:
            cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        else:
            cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        cbar.ax.tick_params(
            labelsize = 6,
            pad = 1
        )
        
        
    saveReportFigure(
        fig,
        saveFolder,
        "F19_pinn_metric_design_surfaces"
    )
    
    plt.show()
    
    return fig, axes


### F20 ###
def plotExtremeExtrapolationContourComparison(modelPath, saveFolder):
    
    applyReportFigureStyle()
    
    
    ## Case definition ##
    caseLabel = r"R50 @ M2.20"
    machValue = 2.20
    radiusValue = 0.05
    
    cfdFilePath = (
        r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project"
        r"\data\interim\R50\case_R50_M2p20.csv"
    )
    
    
    ## Prediction grid ##
    xGrid, yGrid = createStructuredGrid(
        xMin,
        xMax,
        yMin,
        yMax,
        numX,
        numY
    )
    
    
    ## Load CFD and PINN fields ##
    device = getTorchDevice()
    model = loadTrainedModel(modelPath, device)
    
    cfdGrid = interpolateCfdPressureToGrid(
        cfdFilePath,
        xGrid,
        yGrid,
        pressureColumn = "p"
    )
    
    pinnGrid = reconstructDimensionalPressureField(
        model,
        device,
        machValue,
        radiusValue,
        xGrid,
        yGrid
    )
    
    
    ## Apply geometry mask ##
    solidMask = createGeometryMask(
        xGrid,
        yGrid,
        radiusValue
    )
    
    cfdGrid = applyGeometryMask(
        cfdGrid,
        solidMask
    )
    
    pinnGrid = applyGeometryMask(
        pinnGrid,
        solidMask
    )
    
    absErrorGrid = np.abs(pinnGrid - cfdGrid)
    absErrorGrid = applyGeometryMask(
        absErrorGrid,
        solidMask
    )
    
    
    ## Shared pressure colour scale ##
    pressureValues = np.concatenate(
        [
            cfdGrid[np.isfinite(cfdGrid)],
            pinnGrid[np.isfinite(pinnGrid)]
        ]
    )
    
    pressureMin = float(np.min(pressureValues))
    pressureMax = float(np.max(pressureValues))
    
    
    ## Clipped error colour scale ##
    errorValues = absErrorGrid[np.isfinite(absErrorGrid)]
    errorMin = 0.0
    errorMax = float(np.percentile(errorValues, 98.0))
    
    pressureLevels = np.linspace(pressureMin, pressureMax, 160)
    errorLevels = np.linspace(errorMin, errorMax, 160)
    
    
    ## Figure layout ##
    fig = plt.figure(figsize = (15.3 / 2.54, 6.4 / 2.54))
    
    axes = [
        fig.add_axes([0.050, 0.260, 0.27, 0.600]),
        fig.add_axes([0.36, 0.260, 0.27, 0.600]),
        fig.add_axes([0.660, 0.260, 0.27, 0.600])
    ]
    
    pressureCbarAx = fig.add_axes([0.140, 0.100, 0.420, 0.035])
    errorCbarAx = fig.add_axes([0.710, 0.100, 0.190, 0.035])
    
    
    ## CFD panel ##
    pressureImage = axes[0].contourf(
        xGrid,
        yGrid,
        cfdGrid,
        levels = pressureLevels,
        cmap = "jet",
        vmin = pressureMin,
        vmax = pressureMax
    )
    
    axes[0].set_title("CFD", fontsize = 8, pad = 4)
    
    
    ## PINN panel ##
    axes[1].contourf(
        xGrid,
        yGrid,
        pinnGrid,
        levels = pressureLevels,
        cmap = "jet",
        vmin = pressureMin,
        vmax = pressureMax
    )
    
    axes[1].set_title("PINN", fontsize = 8, pad = 4)
    
    
    ## Error panel ##
    errorImage = axes[2].contourf(
        xGrid,
        yGrid,
        absErrorGrid,
        levels = errorLevels,
        cmap = "inferno",
        vmin = errorMin,
        vmax = errorMax
    )
    
    axes[2].set_title("Absolute Error", fontsize = 8, pad = 4)
    
    
    ## Axes formatting ##
    panelLabels = ["(a)", "(b)", "(c)"]
    
    for index, ax in enumerate(axes):
        
        ax.set_aspect("equal")
        ax.set_xlim(xMin, xMax)
        ax.set_ylim(yMin, yMax)
        ax.set_xlabel(r"$x$ (m)", fontsize = 8)
        ax.tick_params(axis = "both", labelsize = 7, pad = 1)
        ax.grid(False)
    
        if index == 0:
            ax.set_ylabel(r"$y$ (m)", fontsize = 8)
        else:
            ax.set_yticklabels([])
        
        ax.text(
            0.02,
            0.98,
            panelLabels[index],
            transform = ax.transAxes,
            ha = "left",
            va = "top",
            fontsize = 8
        )
    
    
    ## Shared pressure colourbar ##
    pressureCbar = fig.colorbar(
        pressureImage,
        cax = pressureCbarAx,
        orientation = "horizontal"
    )
    
    pressureTicks = np.linspace(
        pressureMin,
        pressureMax,
        5
    )
    
    pressureCbar.set_ticks(pressureTicks)
    pressureCbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    pressureCbar.ax.tick_params(labelsize = 6, pad = 1)
    pressureCbarAx.set_title(r"Static Pressure, $p$ (Pa)", fontsize = 7, pad = 3)
    
    
    ## Error colourbar ##
    errorCbar = fig.colorbar(
        errorImage,
        cax = errorCbarAx,
        orientation = "horizontal"
    )
    
    errorTicks = np.linspace(
        errorMin,
        errorMax,
        5
    )
    
    errorCbar.set_ticks(errorTicks)
    errorCbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    errorCbar.ax.tick_params(labelsize = 6, pad = 1)
    errorCbarAx.set_title(r"Absolute Pressure Error, $p$ (Pa)", fontsize = 7, pad = 3)
    
    
    ## Figure-level title ##
    fig.text(
        0.50,
        0.88,
        rf"Extreme Extrapolation Case: {caseLabel}",
        ha = "center",
        va = "center",
        fontsize = 8
    )
    
    
    saveReportFigure(
        fig,
        saveFolder,
        "F20_extreme_extrapolation_R50_M2p20"
    )
    
    plt.show()
    
    return fig, axes


#### Main ####
def main():
    
    metricSummaryDf = pd.read_csv(metricSummaryPath)
    
    plotShockErrorVsMach(
        metricSummaryDf,
        figureOutputPath
    )
    
    
    return


if __name__ == "__main__":
    
    main()