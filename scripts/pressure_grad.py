import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import csv



geometeryNames = ['G01','G02','G03','G04','G05']
paths = [r"C:\Users\alexj\OneDrive\Documents\University-Alex-PC\Year 3\FEEG3003 IP\Fluent\G01",
         r"C:\Users\alexj\OneDrive\Documents\University-Alex-PC\Year 3\FEEG3003 IP\Fluent\G02",
         r"C:\Users\alexj\OneDrive\Documents\University-Alex-PC\Year 3\FEEG3003 IP\Fluent\G03",
         r"C:\Users\alexj\OneDrive\Documents\University-Alex-PC\Year 3\FEEG3003 IP\Fluent\G04",
         r"C:\Users\alexj\OneDrive\Documents\University-Alex-PC\Year 3\FEEG3003 IP\Fluent\G05"]

#### Functions ####

def readData (name):

    
    data = pd.read_table( fr"{name}" , delimiter = ',')
    
    return data


def pressureRatio (prValues):   
    
    upstreamSum = 0
    downstreamSum = 0
    
    for i in range (4 , 7):
        
        uReading = prValues.at[i,'        pressure']
        upstreamSum = upstreamSum + uReading
        
    for i in range (0 , 3):
        
        dReading = prValues.at[i,'        pressure']
        downstreamSum = downstreamSum + dReading

    ratio = float(downstreamSum / upstreamSum)
    
    return ratio
        
        
def appendFiletoPath (path, fileName):
    
    fullPath = path + "\\" + "data" + "\\" + fileName

    return fullPath    
    


#### Main ####

df = pd.read_csv(r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\data\pressure_grad_filenames.csv", names =  ['location'])
dfDc = df.to_dict()
file_names = dfDc['location']

numFiles = len(file_names)
numFilesPerGeom = int(numFiles / 5)
numGeoms = len(geometeryNames)

pRatios = {}

for i in range (0 , numGeoms):
    
    for j in range (0, (numFilesPerGeom)):
        
        index = (numFilesPerGeom * i) + j
        
        pRatios[file_names[index]] = pressureRatio(readData(appendFiletoPath(paths[i], file_names[index])))
        











