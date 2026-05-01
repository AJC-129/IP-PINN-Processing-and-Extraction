import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time
from pinn_geometry import sampleBoundaryBatchesFromDataBatch


gammaAir = 1.4
RAir = 287.0257588
Tinf = 300.0
Pinf = 101325.0
Lref = 1.0

rhoInf = Pinf / (RAir * Tinf)
aInf = np.sqrt(gammaAir * RAir * Tinf)


readPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data"   ### Change as needed when using script (between raw, interim, processed)
writePath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\models"   ### Change as needed when using script (between raw, interim, processed)

trainFilePath = readPath + "\\processed\\train_dataset_scaled.csv"
valFilePath = readPath + "\\processed\\val_dataset_scaled.csv"
testFilePath = readPath + "\\processed\\test_dataset_scaled.csv"





#### Functions ####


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




