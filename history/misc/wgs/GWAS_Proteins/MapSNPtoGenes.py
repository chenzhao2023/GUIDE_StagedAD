#This file will use the complete quality control merged snp dataset from ADNI 1/GO/2. 
#   A list of these snp ids will be created and mapped to the corresponding snps from the GWAS catelog
#Kiana Prany

#Input: final_merge.bim
#       gwas_catalog_v1.0.2-associations_e112_r2024-07-27.tsv
#Output: filtered_correspondingGenes.csv

import pandas as pd

finalMerge_bim = 'C:\\Users\\ksp57\\ADNI_SNP_QC\\ADNI_final_merge\\final_merge.bim'
finalMerge_data = pd.read_csv(finalMerge_bim, sep='\\s+', header=None)

#List of snp ids extracted from bim file (second collumn)
snpIds = finalMerge_data[1].to_list()

gwasCatelog = "C:\\Users\\ksp57\\GWAS_Proteins\\gwas_catalog_v1.0.2-associations_e112_r2024-07-27.tsv"
#gwasCatelog_data = pd.read_csv(gwasCatelog, sep='\\s+')

#Load the GWAS Catalog data with error handling for irregularities
try:
    gwasCatelog_data = pd.read_csv(gwasCatelog, sep='\t', low_memory=False)
except pd.errors.ParserError as e:
    print("Error reading the GWAS Catalog file:", e)
    gwasCatelog_data = pd.read_csv(gwasCatelog, sep='\t', error_bad_lines=False, warn_bad_lines=True, low_memory=False)


filtered_gwas = gwasCatelog_data[gwasCatelog_data['SNPS'].isin(snpIds)]

corresponding_genes = filtered_gwas['MAPPED_GENE'].unique()

filtered_gwas.to_csv('filtered_correspondingGenes.csv', index = False)
