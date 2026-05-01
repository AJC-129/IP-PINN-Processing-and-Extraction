from pinn_core import (
    getTorchDevice,
    loadScaledDatasets,
    preparePinnData,
    initialiseModel,
    initialiseLossFunction,
    initialiseOptimiser,
    loadTrainedModel,
    evaluateModelError,
    debugPhysicsResiduals,
    trainSupervisedModel,
    trainFirstPinnStage,
    trainSecondPinnStage,
    trainBoundaryFineTuneStage,
    readPath,
    writePath,
    trainFilePath,
    valFilePath,
    testFilePath
)

from pinn_testing import (
    comparePreBcAndPostBcPressureFields,
    plotComparisonLineCut,
    runSingleCaseMetricValidation,
    buildCaseSpec,
    runCaseListFieldSweep,
    runCaseListMetricSweep,
    summariseFieldSweepResults,
    summariseMetricSweepResults
)



def main(
    runSupervisedTraining = False,
    runFirstPinnStage = False,
    runSecondPinnStage = False,
    runBoundaryFineTune = False,
    runEvaluation = False,
    runComparison = False,
    runMetricValidation = False,
    runFieldSweep = False,
    runMetricSweep = False
):
    
    device = getTorchDevice()
    print(f"Using device: {device}")
    
    trainData, valData, testData = loadScaledDatasets(trainFilePath, valFilePath, testFilePath)
    
    trainInputDf, trainTargetDf, trainInputTensor, trainTargetTensor = preparePinnData(trainData, device)
    valInputDf, valTargetDf, valInputTensor, valTargetTensor = preparePinnData(valData, device)
    testInputDf, testTargetDf, testInputTensor, testTargetTensor = preparePinnData(testData, device)
    
    def getNoseTipX(noseRadiusValue):
        
        noseTipX = -0.15 - noseRadiusValue
        
        
        return noseTipX
    
    
    def buildMasterValidatedCaseList():
        
        trainedGeometryDict = {
            "G05": {"reportLabel": "R0",  "radius": 0.00},
            "G04": {"reportLabel": "R10", "radius": 0.01},
            "G03": {"reportLabel": "R20", "radius": 0.02},
            "G02": {"reportLabel": "R30", "radius": 0.03},
            "G01": {"reportLabel": "R40", "radius": 0.04}
        }
        
        unseenGeometryDict = {
            "R25": {"reportLabel": "R25", "radius": 0.025},
            "R50": {"reportLabel": "R50", "radius": 0.05}
        }
        
        trainedMachList = [1.10, 1.20, 1.25, 1.30, 1.40, 1.50, 1.55, 1.60, 1.70, 1.75, 1.80, 1.90, 2.00, 2.05]
        unseenMachList = [1.40, 1.55, 1.60, 1.80, 2.05]
        
        masterCaseList = []
        
        
        ## Trained geometries ##
        for geometryName, geometryInfo in trainedGeometryDict.items():
            
            for machValue in trainedMachList:
                
                caseNameInternal = f"{geometryName}_M{machValue:.2f}".replace(".", "p")
                caseLabelReport = f"{geometryInfo['reportLabel']} @ M{machValue:.2f}"
                cfdFilePath = readPath + f"\\interim\\{geometryName}\\case_{caseNameInternal}.csv"
                
                noseRadiusValue = geometryInfo["radius"]
                noseTipX = getNoseTipX(noseRadiusValue)
                
                caseSpec = buildCaseSpec(
                    caseNameInternal,
                    caseLabelReport,
                    "MASTER",
                    cfdFilePath,
                    machValue,
                    noseRadiusValue,
                    noseTipX,
                    pressureColumn = 'p'
                )
                
                masterCaseList.append(caseSpec)
        
        
        ## Unseen geometries ##
        for geometryName, geometryInfo in unseenGeometryDict.items():
            
            for machValue in unseenMachList:
                
                caseNameInternal = f"{geometryName}_M{machValue:.2f}".replace(".", "p")
                caseLabelReport = f"{geometryInfo['reportLabel']} @ M{machValue:.2f}"
                cfdFilePath = readPath + f"\\interim\\{geometryName}\\case_{caseNameInternal}.csv"
                
                noseRadiusValue = geometryInfo["radius"]
                noseTipX = getNoseTipX(noseRadiusValue)
                
                caseSpec = buildCaseSpec(
                    caseNameInternal,
                    caseLabelReport,
                    "MASTER",
                    cfdFilePath,
                    machValue,
                    noseRadiusValue,
                    noseTipX,
                    pressureColumn = 'p'
                )
                
                masterCaseList.append(caseSpec)
        
        
        return masterCaseList
    
    ## -------- MASTER VALIDATED CASE LIST -------- ##

    masterCaseList = buildMasterValidatedCaseList()
    
    if runSupervisedTraining:
        
        print("\n## Running Supervised Training ##")
        
        model = initialiseModel(device)
        
        batchSize = 65536
        learningRate = 1e-3
        numEpochs = 75
        
        bestModelPath = writePath + "\\best_supervised_model_corrected.pt"
        
        lossFunction = initialiseLossFunction()
        optimiser = initialiseOptimiser(model, learningRate)
        
        trainSupervisedModel(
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
        
        trainFirstPinnStage(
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
        
        trainSecondPinnStage(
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
    
    
    if runEvaluation:
        
        print("\n## Running Evaluation ##")
        
        modelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
        model = loadTrainedModel(modelPath, device)
        
        evaluateModelError(model, valInputTensor, valTargetTensor)
        debugPhysicsResiduals(model, valInputTensor, device, batchSize = 4096, useMomentum = True)
    
    
    if runMetricValidation:
    
        print("\n## Running Single Case Metric Validation ##")
        
        cfdFilePath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\interim\G03\case_G03_M1p75.csv"
    
        modelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
    
        M_infValue = 1.75
        noseRadiusValue = 0.02
    
        ## IMPORTANT:
            ## Replace this with the correct nose-tip x coordinate for G03 / R20.
        noseTipX = -0.17
    
        xMin = -1.0
        xMax = 3.0
        yMin = -0.1
        yMax = 2.4
    
        numX = 2000
        numY = 750
    
        runSingleCaseMetricValidation(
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
        )
    
    
    if runFieldSweep:
    
        print("\\n## Running Field Sweep ##")
    
        modelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
    
        xMin = -1.0
        xMax = 3.0
        yMin = -0.1
        yMax = 2.4
        
        numX = 1200
        numY = 750
    
        fieldResults = runCaseListFieldSweep(
            masterCaseList,
            modelPath,
            device,
            xMin,
            xMax,
            yMin,
            yMax,
            numX,
            numY
        )
    
        fieldSummaryDf = summariseFieldSweepResults(fieldResults)
        
        print("\\n## Field Sweep Summary ##")
        print(fieldSummaryDf)
    
        fieldSummaryPath = writePath + "\\field_sweep_summary_master.csv"
        fieldSummaryDf.to_csv(fieldSummaryPath, index = False)
    
        print(f"\\nSaved field sweep summary to: {fieldSummaryPath}")
    
    
    
    
    if runMetricSweep:
    
        print("\\n## Running Metric Sweep ##")
    
        modelPath = writePath + "\\best_boundary_finetune_model_corrected.pt"
    
        xMin = -1.0
        xMax = 3.0
        yMin = -0.1
        yMax = 2.4
        
        numX = 1200
        numY = 750
        
        metricResults = runCaseListMetricSweep(
            masterCaseList,
            modelPath,
            device,
            xMin,
            xMax,
            yMin,
            yMax,
            numX,
            numY
        )
    
        metricSummaryDf = summariseMetricSweepResults(metricResults)
    
        print("\\n## Metric Sweep Summary ##")
        print(metricSummaryDf)
        
        metricSummaryPath = writePath + "\\metric_sweep_summary_master.csv"
        metricSummaryDf.to_csv(metricSummaryPath, index = False)
    
        print(f"\\nSaved metric sweep summary to: {metricSummaryPath}")
    
    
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
        
        plotComparisonLineCut(xGrid, yGrid, cfdGrid, preBcGrid, postBcGrid, noseRadiusValue, 'horizontal', 0.04, "Horizontal Line Cut Just Above Body")
        plotComparisonLineCut(xGrid, yGrid, cfdGrid, preBcGrid, postBcGrid, noseRadiusValue, 'horizontal', 0.40, "Horizontal Shoulder Fan Cut")
        plotComparisonLineCut(xGrid, yGrid, cfdGrid, preBcGrid, postBcGrid, noseRadiusValue, 'horizontal', -0.10, "Symmetry Plane Cut")
        plotComparisonLineCut(xGrid, yGrid, cfdGrid, preBcGrid, postBcGrid, noseRadiusValue, 'horizontal', -0.08, "Just Above Symmetry Plane Cut")
    
    return
        
        
        
        
if __name__ == "__main__":
    
    main(
        runSupervisedTraining = False,
        runFirstPinnStage = False,
        runSecondPinnStage = False,
        runBoundaryFineTune = False,
        runEvaluation = False,
        runComparison = False,
        runMetricValidation = False,
        runFieldSweep = False,
        runMetricSweep = True
    )