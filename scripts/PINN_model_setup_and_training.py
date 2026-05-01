import numpy as np
import os
import pandas as pd
import csv
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import time
import matplotlib.pyplot as plt


## Reference constants ##

gammaAir = 1.4
RAir = 287.0257588
Tinf = 300.0
Pinf = 101325.0
Lref = 1.0

rhoInf = Pinf / (RAir * Tinf)
aInf = np.sqrt(gammaAir * RAir * Tinf)


geometryNames = ['G01','G02','G03','G04','G05']

Minf = [1.10,1.20,1.30,1.40,1.50,1.60,1.70,1.80,1.90,2.00,1.25,1.75,1.55,2.05]

nose_r = [0.004, 0.003, 0.002, 0.001, 0.0]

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

def createDatasetAndLoader(inputTensor, targetTensor, batchSize, shuffleData):
    
    dataset = TensorDataset(inputTensor, targetTensor)
    
    loader = DataLoader(
        dataset,
        batch_size = batchSize,
        shuffle = shuffleData,
        drop_last = False
    )
    
    
    return dataset, loader

def preparePinnData(data, device):
    
    inputData, targetData = splitInputsAndTargets(data)
    
    inputTensor, targetTensor = convertDataframesToTensors(inputData, targetData, device)
    
    
    return inputData, targetData, inputTensor, targetTensor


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

def checkModelForwardPass(model, loader, device):
    
    model.eval()
    
    with torch.no_grad():
        
        batchInputs, batchTargets = next(iter(loader))
        
        batchInputs = batchInputs.to(device)
        batchTargets = batchTargets.to(device)
        
        predictions = model(batchInputs)
        
        print("\n## Forward Pass Check ##")
        print(f"Batch input shape: {batchInputs.shape}")
        print(f"Batch target shape: {batchTargets.shape}")
        print(f"Prediction shape: {predictions.shape}")
        
        print("\n## First 5 Predictions ##")
        print(predictions[:5])
        
        print("\n## First 5 Targets ##")
        print(batchTargets[:5])
    
    
    return

def initialiseLossFunction():
    
    lossFunction = torch.nn.MSELoss()
    
    
    return lossFunction

def initialiseOptimiser(model, learningRate):
    
    optimiser = torch.optim.Adam(model.parameters(), lr = learningRate)
    
    
    return optimiser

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

def loadTrainedModel(modelPath, device):
    
    model = initialiseModel(device)
    
    model.load_state_dict(torch.load(modelPath, map_location = device))
    
    model.eval()
    
    
    return model

def inspectModelPredictions(model, inputTensor, targetTensor, numSamples = 5):
    
    model.eval()
    
    with torch.no_grad():
        
        inputs = inputTensor[:numSamples]
        targets = targetTensor[:numSamples]
        
        predictions = model(inputs)
        
        print("\n## Model Inspection ##")
        
        for i in range(numSamples):
            
            print(f"\nSample {i+1}")
            print(f"Input: {inputs[i]}")
            print(f"Prediction: {predictions[i]}")
            print(f"Target: {targets[i]}")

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

def trainSupervisedModel(
    model,
    trainInputTensor,
    trainTargetTensor,
    valInputTensor,
    valTargetTensor,
    lossFunction,
    optimiser,
    batchSize,
    numEpochs
):
    
    trainLossHistory = []
    valLossHistory = []
    
    bestValLoss = float("inf")
    bestModelPath = writePath + "\\best_supervised_model.pt"
    
    for epoch in range(0, numEpochs):
        
        trainStartTime = time.time()
        trainLoss = runTrainingEpoch(
            model,
            trainInputTensor,
            trainTargetTensor,
            lossFunction,
            optimiser,
            batchSize
        )
        trainEndTime = time.time()
        
        valStartTime = time.time()
        valLoss = runValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            lossFunction,
            batchSize
        )
        valEndTime = time.time()
        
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

def computePhysicsLoss(model, batchInputs, useMomentum = False):
    
    residualEOS, residualContinuity, residualMomentumX, residualMomentumY = computePhysicsResiduals(model, batchInputs)
    
    
    eosLoss = torch.mean(residualEOS ** 2)
    continuityLoss = torch.mean(residualContinuity ** 2)
    
    momentumXLoss = torch.mean(residualMomentumX ** 2)
    momentumYLoss = torch.mean(residualMomentumY ** 2)
    
    
    if useMomentum == False:
        
        totalPhysicsLoss = eosLoss + continuityLoss
    
    else:
        
        totalPhysicsLoss = eosLoss + continuityLoss + momentumXLoss + momentumYLoss
    
    
    return totalPhysicsLoss, eosLoss, continuityLoss, momentumXLoss, momentumYLoss

def computeCombinedLoss(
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

def debugPhysicsResiduals(model, inputTensor, device, batchSize = 2048, useMomentum = False):
    
    model.eval()
    
    batchInputs = inputTensor[:batchSize].to(device)
    
    
    totalPhysicsLoss, eosLoss, continuityLoss, momentumXLoss, momentumYLoss = computePhysicsLoss(
        model,
        batchInputs,
        useMomentum = useMomentum
    )
    
    
    print("\n## Physics Residual Debug Check ##")
    print(f"Batch shape: {batchInputs.shape}")
    print(f"Total physics loss: {totalPhysicsLoss.item()}")
    print(f"EOS loss: {eosLoss.item()}")
    print(f"Continuity loss: {continuityLoss.item()}")
    print(f"Momentum X loss: {momentumXLoss.item()}")
    print(f"Momentum Y loss: {momentumYLoss.item()}")
    
    
    return


def runPinnTrainingEpoch(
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
        
        totalLoss, dataLoss, eosLoss, continuityLoss, momentumXLoss, momentumYLoss = computeCombinedLoss(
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
        
        trainStartTime = time.time()
        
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
        
        trainEndTime = time.time()
        
        
        valStartTime = time.time()
        
        valDataLoss = runPinnValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            batchSize
        )
        
        valEndTime = time.time()
        
        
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
        
        trainStartTime = time.time()
        
        (
            trainTotalLoss,
            trainDataLoss,
            trainEOSLoss,
            trainContinuityLoss,
            trainMomentumXLoss,
            trainMomentumYLoss
        ) = runPinnTrainingEpoch(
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
        
        trainEndTime = time.time()
        
        
        valStartTime = time.time()
        
        valDataLoss = runPinnValidationEpoch(
            model,
            valInputTensor,
            valTargetTensor,
            dataLossFunction,
            batchSize
        )
        
        valEndTime = time.time()
        
        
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

def plotPressureContour(xGrid, yGrid, pGrid, contourLevels = 40, vMin = None, vMax = None, plotTitle = "Predicted Static Pressure Contour"):
    
    plt.figure(figsize = (10, 5))
    
    contourPlot = plt.contourf(
        xGrid,
        yGrid,
        pGrid,
        levels = contourLevels,
        vmin = vMin,
        vmax = vMax,
        cmap = 'jet'
    )
    
    plt.colorbar(contourPlot, label = "Scaled Static Pressure")
    
    plt.xlabel("x*")
    plt.ylabel("y*")
    plt.title(plotTitle)
    
    plt.axis("equal")
    plt.tight_layout()
    plt.show()
    
    
    return

def plotPressurePcolormesh(xGrid, yGrid, pGrid, vMin = None, vMax = None, plotTitle = "Predicted Static Pressure Field (pcolormesh)"):
    
    plt.figure(figsize = (10, 5))
    
    meshPlot = plt.pcolormesh(
        xGrid,
        yGrid,
        pGrid,
        shading = 'auto',
        vmin = vMin,
        vmax = vMax,
        cmap = 'jet'
    )
    
    plt.colorbar(meshPlot, label = "Scaled Static Pressure")
    
    plt.xlabel("x*")
    plt.ylabel("y*")
    plt.title(plotTitle)
    
    plt.axis("equal")
    plt.tight_layout()
    plt.show()
    
    
    return

def plotPressureLineCut(xGrid, yGrid, pGrid, cutDirection, cutValue, plotTitle = "Pressure Line Cut"):
    
    plt.figure(figsize = (10, 4))
    
    
    if cutDirection == 'horizontal':
        
        rowIndex = np.argmin(np.abs(yGrid[:, 0] - cutValue))
        
        xValues = xGrid[rowIndex, :]
        pValues = pGrid[rowIndex, :]
        
        plt.plot(xValues, pValues)
        plt.xlabel("x*")
        plt.ylabel("Scaled Static Pressure")
        plt.title(f"{plotTitle} | y* = {yGrid[rowIndex, 0]:.5f}")
    
    
    elif cutDirection == 'vertical':
        
        colIndex = np.argmin(np.abs(xGrid[0, :] - cutValue))
        
        yValues = yGrid[:, colIndex]
        pValues = pGrid[:, colIndex]
        
        plt.plot(yValues, pValues)
        plt.xlabel("y*")
        plt.ylabel("Scaled Static Pressure")
        plt.title(f"{plotTitle} | x* = {xGrid[0, colIndex]:.5f}")
    
    
    else:
        
        raise ValueError("cutDirection must be 'horizontal' or 'vertical'")
    
    
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    
    return

def runResolutionStudy(model, device, M_infValue, noseRadiusValue, xMin, xMax, yMin, yMax, gridList, contourLevels = 100):
    
    for numX, numY in gridList:
        
        print(f"\nRunning resolution study for grid: {numX} x {numY}")
        
        xGrid, yGrid = createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY)
        
        inputTensor = buildPredictionInputs(M_infValue, noseRadiusValue, xGrid, yGrid, device)
        
        pGrid = reconstructPressureField(model, inputTensor, xGrid.shape)
        
        
        pMin = np.min(pGrid)
        pMax = np.max(pGrid)
        
        print(f"Pressure range: min = {pMin}, max = {pMax}")
        
        
        plotPressureContour(
            xGrid,
            yGrid,
            pGrid,
            contourLevels = contourLevels,
            vMin = pMin,
            vMax = pMax,
            plotTitle = f"Contour | Grid {numX} x {numY}"
        )
        
        
        plotPressurePcolormesh(
            xGrid,
            yGrid,
            pGrid,
            vMin = pMin,
            vMax = pMax,
            plotTitle = f"Pcolormesh | Grid {numX} x {numY}"
        )
    
    
    return

def runContourLevelStudy(model, device, M_infValue, noseRadiusValue, xMin, xMax, yMin, yMax, numX, numY, contourLevelList):
    
    xGrid, yGrid = createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY)
    
    inputTensor = buildPredictionInputs(M_infValue, noseRadiusValue, xGrid, yGrid, device)
    
    pGrid = reconstructPressureField(model, inputTensor, xGrid.shape)
    
    
    pMin = np.min(pGrid)
    pMax = np.max(pGrid)
    
    """
    for contourLevels in contourLevelList:
        
        print(f"\nRunning contour-level study for levels = {contourLevels}")
        
        plotPressureContour(
            xGrid,
            yGrid,
            pGrid,
            contourLevels = contourLevels,
            vMin = pMin,
            vMax = pMax,
            plotTitle = f"Contour | Levels = {contourLevels}"
        )
    """
        
    return xGrid, yGrid, pGrid

def runPressureFieldReconstruction(model, device, M_infValue, noseRadiusValue, xMin, xMax, yMin, yMax, numX, numY):
    
    xGrid, yGrid = createStructuredGrid(xMin, xMax, yMin, yMax, numX, numY)
    
    inputTensor = buildPredictionInputs(M_infValue, noseRadiusValue, xGrid, yGrid, device)
    
    pGrid = reconstructPressureField(model, inputTensor, xGrid.shape)
    
    plotPressureContour(xGrid, yGrid, pGrid)
    
    
    return xGrid, yGrid, pGrid



def main(runTraining = False, runEvaluation = False, runFirstPinnStage = False, runSecondPinnStage = False, runReconstruction = False):
    
    device = getTorchDevice()
    
    print(f"Using device: {device}")
    
    
    ## Load data ##
    trainData, valData, testData = loadScaledDatasets(trainFilePath, valFilePath, testFilePath)
    
    
    ## Prepare tensors ##
    trainInputDf, trainTargetDf, trainInputTensor, trainTargetTensor = preparePinnData(trainData, device)
    valInputDf, valTargetDf, valInputTensor, valTargetTensor = preparePinnData(valData, device)
    testInputDf, testTargetDf, testInputTensor, testTargetTensor = preparePinnData(testData, device)
    
    
    ## Initialise model ##
    model = initialiseModel(device)
    
    
    if runFirstPinnStage:
    
        print("\n## Running First PINN Stage ##")
    
        supervisedModelPath = writePath + "\\best_supervised_model.pt"
        firstPinnModelPath = writePath + "\\best_first_pinn_model.pt"
    
        model = loadTrainedModel(supervisedModelPath, device)
    
    
        batchSize = 32768
        numEpochs = 20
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
    
            
    if runSecondPinnStage:
        
        print("\n## Running Second PINN Stage ##")
        
        firstPinnModelPath = writePath + "\\best_first_pinn_model.pt"
        secondPinnModelPath = writePath + "\\best_second_pinn_model.pt"
        
        model = loadTrainedModel(firstPinnModelPath, device)
        
        
        batchSize = 32768
        numEpochs = 60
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
            
    ## -------- TRAINING -------- ##
    if runTraining:
        
        print("\n## Running Training ##")
        
        batchSize = 4096
        learningRate = 1e-3
        numEpochs = 50
        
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
            numEpochs
        )
    

    if runReconstruction:
        
        print("\n## Running Pressure Field Reconstruction ##")
        
        secondPinnModelPath = writePath + "\\best_second_pinn_model.pt"
        
        model = loadTrainedModel(secondPinnModelPath, device)
        
        
        ## Selected case ##
        M_infValue = 1.3
        noseRadiusValue = 0.004
        
        
        ## Domain ##
        xMin = -1.0
        xMax = 3.0
        yMin = -0.1
        yMax = 2.4
        
        
        
        ## --- Contour level study --- ##
        xGrid, yGrid, pGrid = runContourLevelStudy(
            model,
            device,
            M_infValue,
            noseRadiusValue,
            xMin,
            xMax,
            yMin,
            yMax,
            1200,
            750,
            [40, 100, 200]
        )
        
        
        ## --- Line cuts --- ##
        plotPressureLineCut(
            xGrid,
            yGrid,
            pGrid,
            cutDirection = 'horizontal',
            cutValue = -0.1,
            plotTitle = "Pressure Line Cut Along Shoulder/Body Line"
        )
        
        plotPressureLineCut(
            xGrid,
            yGrid,
            pGrid,
            cutDirection = 'horizontal',
            cutValue = 0.5,
            plotTitle = "Pressure Line Cut Slightly Above Body"
        )
        
        plotPressureLineCut(
            xGrid,
            yGrid,
            pGrid,
            cutDirection = 'horizontal',
            cutValue = 1.0,
            plotTitle = "Pressure Line Cut Through Shoulder"
        )
        
    
    ## -------- EVALUATION -------- ##
    if runEvaluation:
    
        print("\n## Running Evaluation ##")
    
        modelPath = writePath + "\\best_second_pinn_model.pt"
    
        model = loadTrainedModel(modelPath, device)
    
        evaluateModelError(model, valInputTensor, valTargetTensor)
    
        debugPhysicsResiduals(model, valInputTensor, device, batchSize = 4096, useMomentum = True)
    
    return

main(runTraining = False, runEvaluation = False, runFirstPinnStage = False, runSecondPinnStage = False, runReconstruction = True)