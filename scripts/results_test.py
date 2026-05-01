from results_data_prep import (
    loadSweepSummaries,
    buildFieldRmseHeatmapTable,
    buildMetricParityTables,
    buildMetricSummaryTable,
    buildShockErrorVsMachTable,
    buildCategorySummaryTable
)

fieldSummaryPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\outputs\field_sweep_summary_master.csv"
metricSummaryPath = r"C:\Users\alexj\OneDrive\Documents\ML Projects\Active\PINN_Project\outputs\metric_sweep_summary_master.csv"

fieldSummaryDf, metricSummaryDf = loadSweepSummaries(fieldSummaryPath, metricSummaryPath)

fieldHeatmapDf = buildFieldRmseHeatmapTable(fieldSummaryDf)
metricParityDict = buildMetricParityTables(metricSummaryDf)
metricSummaryTableDf = buildMetricSummaryTable(metricSummaryDf)
shockErrorVsMachDf = buildShockErrorVsMachTable(metricSummaryDf)
categorySummaryDf = buildCategorySummaryTable(fieldSummaryDf, metricSummaryDf)

print("\n## Field Heatmap Table ##")
print(fieldHeatmapDf)

print("\n## Metric Summary Table ##")
print(metricSummaryTableDf)

print("\n## Shock Error vs Mach Table ##")
print(shockErrorVsMachDf.head())

print("\n## Category Summary Table ##")
print(categorySummaryDf)