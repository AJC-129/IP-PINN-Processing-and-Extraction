import os
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np


## Figure Style Functions ##

def applyReportFigureStyle():
    
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.labelsize"] = 8
    plt.rcParams["xtick.labelsize"] = 7
    plt.rcParams["ytick.labelsize"] = 7
    plt.rcParams["legend.fontsize"] = 7
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["lines.linewidth"] = 1.0
    plt.rcParams["savefig.dpi"] = 400
    plt.rcParams["figure.dpi"] = 150
    
    
    return


def getFigureSize(widthType, heightScale = 1.0):
    
    if widthType == "full":
        figureSize = (3.94, 2.58 * heightScale)
    
    elif widthType == "wide":
        figureSize = (5.20, 3.10 * heightScale)
    
    elif widthType == "half":
        figureSize = (3.15, 2.05 * heightScale)
    
    else:
        raise ValueError("widthType must be 'full', 'wide', or 'half'")
    
    
    return figureSize


def saveReportFigure(fig, outputFolder, fileName):
    
    if os.path.exists(outputFolder) is False:
        os.makedirs(outputFolder)
    
    pngPath = os.path.join(outputFolder, fileName + ".png")
    pdfPath = os.path.join(outputFolder, fileName + ".pdf")
    
    fig.savefig(pngPath, dpi = 200, bbox_inches = "tight")
    fig.savefig(pdfPath, bbox_inches = "tight")
    
    
    return


def applyMissingCellStyle(cmapName = "viridis"):
    
    cmapObject = cm.get_cmap(cmapName).copy()
    cmapObject.set_bad(color = "lightgrey")
    
    
    return cmapObject


def addSubfigureLabel(ax, labelText):
    
    ax.text(
        0.02,
        0.98,
        labelText,
        transform = ax.transAxes,
        ha = "left",
        va = "top",
        fontsize = 11
    )
    
    
    return


def finaliseAxes(ax, xLabel = None, yLabel = None, useGrid = False):
    
    if xLabel is not None:
        ax.set_xlabel(xLabel)
    
    if yLabel is not None:
        ax.set_ylabel(yLabel)
    
    if useGrid:
        ax.grid(True, alpha = 0.25, linewidth = 0.6)
    else:
        ax.grid(False)
    
    
    return


def getCategoryColourMap():
    
    categoryColourMap = {
        "C1": "#1f77b4",
        "C2": "#2ca02c",
        "C3": "#ff7f0e",
        "C4": "#d62728"
    }
    
    
    return categoryColourMap


def plotParityReferenceLine(ax, xValues, yValues):
    
    combinedValues = np.concatenate([np.asarray(xValues), np.asarray(yValues)])
    combinedValues = combinedValues[np.isfinite(combinedValues)]
    
    if len(combinedValues) == 0:
        return
    
    minValue = float(np.min(combinedValues))
    maxValue = float(np.max(combinedValues))
    
    valueRange = maxValue - minValue
    
    if valueRange <= 0.0:
        minPlot = minValue - 1.0
        maxPlot = maxValue + 1.0
    else:
        minPlot = minValue - 0.05 * valueRange
        maxPlot = maxValue + 0.05 * valueRange
    
    ax.plot(
        [minPlot, maxPlot],
        [minPlot, maxPlot],
        color = "black",
        linestyle = "--",
        linewidth = 1.0
    )
    
    ax.set_xlim(minPlot, maxPlot)
    ax.set_ylim(minPlot, maxPlot)
    
    
    return

