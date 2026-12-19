#Count quantities of data fields
#Kiana Prany

#This file will iterate through the filtered clinical variables from the QC PTIDs

import pandas as pd

#read in filtered clinical csv
filtered_clinical_excel_csv = "C:\\Users\\ksp57\\Clinical Variables\\filtered_AllColumns_ADNIMERGE.csv"
filtered_clinical_excel_df = pd.read_csv(filtered_clinical_excel_csv)

dataField_1 = 'COLPROT'
dataField_2 = 'ORIGPROT'
dataField_3 = 'DX_bl'
dataField_4 = 'AGE'
dataField_5 = 'PTGENDER'
dataField_6 = 'PTEDUCAT'
dataField_7 = 'PTETHCAT'
dataField_8 = 'PTRACCAT'
dataField_9 = 'PTMARRY'
dataField_10 = 'APOE4'

# Function to create a DataFrame with counts and column name
def create_count_df(series, column_name):
    count_df = series.value_counts().reset_index()
    count_df.columns = ['Value', 'Count']
    count_df['DataField'] = column_name
    return count_df[['DataField', 'Value', 'Count']]

# Count occurrences for each field
count1 = create_count_df(filtered_clinical_excel_df[dataField_1], dataField_1)
count2 = create_count_df(filtered_clinical_excel_df[dataField_2], dataField_2)
count3 = create_count_df(filtered_clinical_excel_df[dataField_3], dataField_3)
count5 = create_count_df(filtered_clinical_excel_df[dataField_5], dataField_5)
count6 = create_count_df(filtered_clinical_excel_df[dataField_6], dataField_6)
count7 = create_count_df(filtered_clinical_excel_df[dataField_7], dataField_7)
count8 = create_count_df(filtered_clinical_excel_df[dataField_8], dataField_8)
count9 = create_count_df(filtered_clinical_excel_df[dataField_9], dataField_9)
count10 = create_count_df(filtered_clinical_excel_df[dataField_10], dataField_10)

bins = [50, 60, 70, 80, 90, 100]
labels = ['50-60', '60-70', '70-80', '80-90', '90-100']

filtered_clinical_excel_df['AGE_GROUP'] = pd.cut(filtered_clinical_excel_df['AGE'], bins=bins, labels=labels, right=False)
count4 = filtered_clinical_excel_df['AGE_GROUP'].value_counts().reset_index()
count4.columns = ['Value', 'Count']
count4['DataField'] = 'AGE_GROUP'

# Concatenate all counts into a single DataFrame
all_counts = pd.concat([count1, count2, count3, count4, count5, count6, count7, count8, count9, count10], ignore_index=True)

# Save all counts to a single CSV file
output_file = "C:\\Users\\ksp57\\Clinical Variables\\all_counts_fromAllColumns.csv"
all_counts.to_csv(output_file, index=False)