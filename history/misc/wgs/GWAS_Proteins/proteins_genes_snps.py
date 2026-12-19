import pandas as pd

# Load the Excel file
excel_file_path = 'C:\\Users\\ksp57\\GWAS_Proteins\\idmapping_2024_08_08.xlsx'
excel_data = pd.read_excel(excel_file_path)

# Load the CSV file
gwas_file_path = 'C:\\Users\\ksp57\\GWAS_Proteins\\filtered_correspondingGenes.csv'
gwas_data = pd.read_csv(gwas_file_path)

# Function to get Ensembl ID based on priority
def get_ensembl_id(row):
    if pd.notna(row['SNP_GENE_IDS']) and row['SNP_GENE_IDS'] != '':
        return row['SNP_GENE_IDS']
    elif pd.notna(row['UPSTREAM_GENE_ID']) and row['UPSTREAM_GENE_ID'] != '':
        return row['UPSTREAM_GENE_ID']
    elif pd.notna(row['DOWNSTREAM_GENE_ID']) and row['DOWNSTREAM_GENE_ID'] != '':
        return row['DOWNSTREAM_GENE_ID']
    return None
# Map the Ensembl IDs
gwas_data['Mapped_ID'] = gwas_data.apply(get_ensembl_id, axis=1)

# Exclude rows where all gene IDs are blank
gwas_data = gwas_data[gwas_data['Mapped_ID'].notna()]

# Merge with the Ensembl IDs from the Excel file, keeping only matches
mapped_data = gwas_data.merge(excel_data[['Ensembl']], left_on='Mapped_ID', right_on='Ensembl', how='inner')

# Save the mapped data to a new CSV file
mapped_data.to_csv('mapped_data.csv', index=False)
