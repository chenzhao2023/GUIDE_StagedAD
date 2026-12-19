ADNI1 and ADNIGO/2 SNP Data Preprocessing


Downloaded original datasets from ADNI1 and ADNIGO/2 studies. These datasets are named ADNI_1_GWAS_Plink, ADNI_GO_2_OmniExpress, ADNI_GO2_2nd.

PLINK Software package release v1.9

Quality Control Steps to run individually on all three datasets.
 -Call Rate per SNP >=90%, Call rate per participant >=90%
	.\plink --bfile "<path_to_folder>\ADNI_1_GWAS_Plink\ADNI_cluster_01_forward_757LONI" --geno 0.1 --mind 0.1 --make-bed --out "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc1"

 -Gender Check
	.\plink --bfile "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc1\ADNI_1_GWAS_Plink_qc1" --check-sex --out "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_sexcheck"

 -Minor allele frequency (MAF) >=5%
	.\plink --bfile "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc1\ADNI_1_GWAS_Plink_qc1" --maf 0.05 --make-bed --out "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc2"

 -Hardy-Weinberg equilibrium test of p <=10^-6
	 .\plink --bfile "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc2\ADNI_1_GWAS_Plink_qc2" --hwe 1e-6 --make-bed --out "<path_to_folder>\ksp57\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc3"

 -Sibling pair identification
	.\plink --bfile "<path_to_folder>\ksp57\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc3\ADNI_1_GWAS_Plink_qc3" --genome --out "<path_to_folder>\ksp57\ADNI_SNP_QC\ADNI_1_GWAS_Plink_genome"

 -Population stratification
	 .\plink --bfile "<path_to_folder>\ksp57\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc3\ADNI_1_GWAS_Plink_qc3" --pca --out "<path_to_folder>\ADNI_SNP_QC\ADNI_1_GWAS_Plink_pca"

Merge Two Datasets
.\plink --bfile "C:\Users\ksp57\ADNI_SNP_QC\ADNI_1_GWAS_Plink_qc3\ADNI_1_GWAS_Plink_qc3" --bmerge "<path_to_folder>\ADNI_SNP_QC\ADNI_GO_2nd_qc3\ADNI_GO_2nd_qc3" --make-bed --out "<path_to_folder>\ADNI_SNP_QC\merge_step1"
Merge with Last Dataset
.\plink --bfile "C:\Users\ksp57\ADNI_SNP_QC\merge_step1" --bmerge "<path_to_folder>\ADNI_SNP_QC\ADNI_GO_2_OmniExpress_qc3\ADNI_GO_2_OmniExpress_qc3" --make-bed --out "<path_to_folder>\ADNI_SNP_QC\final_merge"
