#Clinical data merge QC SNP data
#Kiana Prany

#This file should iterate through the QC.fam file to extract all of the ParticipantIDs(PTID) to a list
#This list will be iterated throug the merged excel clinical data file of ADNI1/GO/2/3

import pandas as pd

#read in clinical csv
clinical_excel_csv = "C:\\Users\\ksp57\\Clinical Variables\\ADNIMERGE_25Jul2024.csv"
clinical_excel_df = pd.read_csv(clinical_excel_csv,low_memory=False)

#read in QC.fam
QC_fam = "C:\\Users\\ksp57\\ADNI_SNP_QC\\ADNI_final_merge\\final_merge.fam"
QC_fam_df = pd.read_csv(QC_fam, sep='\\s+', header=None)

#extract second row IDs turn into list of strings
PTID = QC_fam_df[1].astype(str).tolist()

#filers rows from clinical data to match only ids from qc
filtered_clinical_excel_df = clinical_excel_df[clinical_excel_df['PTID'].astype(str).isin(PTID)]

#keep first instance if duplicate of PTID
filtered_clinical_excel_df = filtered_clinical_excel_df.drop_duplicates(subset = 'PTID')


#writes and saves output final to csv
output_file = "C:\\Users\\ksp57\\Clinical Variables\\filtered_AllColumns_ADNIMERGE.csv"
filtered_clinical_excel_df.to_csv(output_file, index=False)
