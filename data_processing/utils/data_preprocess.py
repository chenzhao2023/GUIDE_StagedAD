import nibabel as nib
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import pandas as pd
import nibabel as nib
import cv2
import SimpleITK as sitk
from joblib import Parallel, delayed
import networkx as nx

from scipy.spatial.distance import cdist
from radiomics import featureextractor
from tqdm import tqdm
from glob import glob

def visualize_nxn_slices(img_data, n=4, cmap="gray"):
    assert len(img_data.shape) == 3
    num_slices = n**2
    slice_indices = np.linspace(0, img_data.shape[2] - 1, num_slices, dtype=int)

    fig, axes = plt.subplots(n, n, figsize=(12, 12))

    for ax, idx in zip(axes.flat, slice_indices):
        ax.imshow(img_data[:, :, idx].T, cmap=cmap, origin="lower")
        ax.set_title(f"Slice {idx}")
        ax.axis("off")

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()

def parse_freesurfer_lut(lut_path):
    """parse FreeSurferColorLUT.txt file"""
    id_to_name = {}
    if not os.path.exists(lut_path):
        raise FileNotFoundError(f"FreeSurfer LUT file not found at: {lut_path}")

    with open(lut_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    label_id = int(parts[0])
                    label_name = parts[1]
                    id_to_name[label_id] = label_name
                except ValueError:
                    continue
    if not id_to_name:
        raise ValueError(f"Failed to parse any entries from FreeSurfer LUT file: {lut_path}")
    return id_to_name


def visualize_graph_3d(g):
    node_names = list(g.nodes())
    centroids = np.array([g.nodes[n]['centroid_voxel'] for n in node_names])

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], c='red', s=50, depthshade=True)

    # Plot edges
    for i, n1 in enumerate(node_names):
        for j, n2 in enumerate(node_names):
            if i >= j:
                continue
            if g.has_edge(n1, n2):
                #if g.edges[n1, n2]['weight'] > 0.03:
                p1 = centroids[i]; p2 = centroids[j]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], c='blue', alpha=0.3)

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Brain connectivity graph (ROI centroids)')
    plt.show()


def get_radoimics_features(img):
    image_sitk = sitk.GetImageFromArray(img)
    mask_array = np.array(img>0).astype(np.uint8)
    if len(np.unique(mask_array)) == 1:
        mask_array = np.ones_like(img).astype(np.uint8)
    mask_sitk = sitk.GetImageFromArray(mask_array)
    extractor = featureextractor.RadiomicsFeatureExtractor()
    features = extractor.execute(image_sitk, mask_sitk)
    return features


REQUIRED_RADIOMICS_FEATURES = [
    "diagnostics_Image-original_Mean", "diagnostics_Image-original_Minimum", "diagnostics_Image-original_Maximum", "diagnostics_Mask-original_VoxelNum", "diagnostics_Mask-original_VolumeNum",
    
    "original_shape_Elongation", "original_shape_MajorAxisLength", "original_shape_Maximum2DDiameterColumn", "original_shape_Maximum2DDiameterRow", "original_shape_Maximum2DDiameterSlice",
    "original_shape_Maximum3DDiameter", "original_shape_MeshVolume", "original_shape_MinorAxisLength", "original_shape_Sphericity", "original_shape_SurfaceArea",
    "original_shape_SurfaceVolumeRatio", "original_shape_VoxelVolume", 
    
    "original_firstorder_10Percentile", "original_firstorder_90Percentile", "original_firstorder_Energy",
    "original_firstorder_Entropy", "original_firstorder_InterquartileRange", "original_firstorder_Kurtosis", "original_firstorder_Maximum", "original_firstorder_MeanAbsoluteDeviation",
    "original_firstorder_Mean", "original_firstorder_Median", "original_firstorder_Minimum", "original_firstorder_Range", "original_firstorder_RobustMeanAbsoluteDeviation", "original_firstorder_RootMeanSquared",
    "original_firstorder_Skewness", "original_firstorder_TotalEnergy", "original_firstorder_Uniformity", "original_firstorder_Variance", 
    
    "original_glcm_Autocorrelation",
    "original_glcm_ClusterProminence", "original_glcm_ClusterShade", "original_glcm_ClusterTendency", "original_glcm_Contrast", "original_glcm_Correlation",
    "original_glcm_DifferenceAverage", "original_glcm_DifferenceEntropy", "original_glcm_DifferenceVariance", "original_glcm_Id",
    "original_glcm_Idm", "original_glcm_Idmn", "original_glcm_Idn", "original_glcm_Imc1", "original_glcm_Imc2", "original_glcm_InverseVariance",
    "original_glcm_JointAverage", "original_glcm_JointEnergy", "original_glcm_JointEntropy", "original_glcm_MCC", "original_glcm_MaximumProbability",
    "original_glcm_SumAverage", "original_glcm_SumEntropy", "original_glcm_SumSquares", 
    
    "original_gldm_DependenceEntropy", "original_gldm_DependenceNonUniformity",
    "original_gldm_DependenceNonUniformityNormalized", "original_gldm_DependenceVariance", "original_gldm_GrayLevelNonUniformity", "original_gldm_GrayLevelVariance",
    "original_gldm_HighGrayLevelEmphasis", "original_gldm_LargeDependenceEmphasis", "original_gldm_LargeDependenceHighGrayLevelEmphasis", "original_gldm_LargeDependenceLowGrayLevelEmphasis",
    "original_gldm_LowGrayLevelEmphasis", "original_gldm_SmallDependenceEmphasis", "original_gldm_SmallDependenceHighGrayLevelEmphasis", "original_gldm_SmallDependenceLowGrayLevelEmphasis",
    
    "original_glrlm_GrayLevelNonUniformity", "original_glrlm_GrayLevelNonUniformityNormalized", "original_glrlm_GrayLevelVariance", "original_glrlm_HighGrayLevelRunEmphasis",
    "original_glrlm_LongRunEmphasis", "original_glrlm_LongRunHighGrayLevelEmphasis", "original_glrlm_LongRunLowGrayLevelEmphasis", "original_glrlm_LowGrayLevelRunEmphasis", "original_glrlm_RunEntropy",
    "original_glrlm_RunLengthNonUniformity", "original_glrlm_RunLengthNonUniformityNormalized", "original_glrlm_RunPercentage", "original_glrlm_RunVariance",
    "original_glrlm_ShortRunEmphasis", "original_glrlm_ShortRunHighGrayLevelEmphasis", "original_glrlm_ShortRunLowGrayLevelEmphasis", 
    
    "original_glszm_GrayLevelNonUniformity",
    "original_glszm_GrayLevelNonUniformityNormalized", "original_glszm_GrayLevelVariance", "original_glszm_HighGrayLevelZoneEmphasis", "original_glszm_LargeAreaEmphasis",
    "original_glszm_LargeAreaHighGrayLevelEmphasis", "original_glszm_LargeAreaLowGrayLevelEmphasis", "original_glszm_LowGrayLevelZoneEmphasis", "original_glszm_SizeZoneNonUniformity",
    "original_glszm_SizeZoneNonUniformityNormalized", "original_glszm_SmallAreaEmphasis", "original_glszm_SmallAreaHighGrayLevelEmphasis", "original_glszm_SmallAreaLowGrayLevelEmphasis",
    "original_glszm_ZoneEntropy", "original_glszm_ZonePercentage", "original_glszm_ZoneVariance", 
    
    "original_ngtdm_Busyness", "original_ngtdm_Coarseness", "original_ngtdm_Complexity", "original_ngtdm_Contrast", "original_ngtdm_Strength"
]


def process_image(image_id, freesurfer_data_path, data_save_path, label_id_to_name):
    # Skip if missing data or already processed
    if not os.path.isdir(f"{freesurfer_data_path}/{image_id}"):
        return
    if os.path.isfile(f"{data_save_path}/{image_id}.pkl"):
        return

    aseg_path = f"{freesurfer_data_path}/{image_id}/mri/aparc+aseg.mgz"
    brain_path = f"{freesurfer_data_path}/{image_id}/mri/brain.mgz"
    if not (os.path.isfile(aseg_path) and os.path.isfile(brain_path)):
        return

    try:
        # ---- 1. Load aparc+aseg and brain volume ----
        aseg_img = nib.load(aseg_path)
        aseg_data = aseg_img.get_fdata().astype(int)

        brain_img = nib.load(brain_path)
        brain_data = brain_img.get_fdata()
        affine = aseg_img.affine

        # ---- 2. Create graph ----
        g = nx.Graph()
        unique_labels = np.unique(aseg_data)
        unique_labels = [lbl for lbl in unique_labels if lbl != 0]

        for lbl in unique_labels:
            mask = (aseg_data == lbl)
            coords = np.argwhere(mask)
            if coords.size == 0:
                continue

            min_z, min_y, min_x = coords.min(axis=0)
            max_z, max_y, max_x = coords.max(axis=0) + 1
            cropped_img = brain_data[min_z:max_z, min_y:max_y, min_x:max_x] * \
                          mask[min_z:max_z, min_y:max_y, min_x:max_x]

            centroid_voxel = coords.mean(axis=0)
            centroid_mm = nib.affines.apply_affine(affine, centroid_voxel)
            roi_name = label_id_to_name.get(lbl, f"Unknown_{lbl}")

            try:
                features = get_radoimics_features(cropped_img)
                feat_vec = [features.get(key, 0) for key in REQUIRED_RADIOMICS_FEATURES]
                feat = np.array(feat_vec)
            except:
                feat = np.zeros(len(REQUIRED_RADIOMICS_FEATURES))

            g.add_node(
                lbl,
                name=roi_name,
                centroid_voxel=centroid_voxel.tolist(),
                centroid_mm=centroid_mm.tolist(),
                feature=feat
            )

        # ---- 3. Save graph ----
        with open(f'{data_save_path}/{image_id}.pkl', 'wb') as f:
            pickle.dump(g, f)

    except Exception as e:
        print(f"Error processing {image_id}: {e}")


def read_stats_file(stats_path):
    """
    Parse a FreeSurfer .stats file (aseg.stats, lh.aparc.stats, rh.aparc.stats, etc.)
    into a pandas DataFrame.
    """
    with open(stats_path, 'r') as f:
        lines = f.readlines()
    
    # Find header
    col_headers = None
    data_lines = []
    for line in lines:
        if line.startswith('# ColHeaders'):
            # remove '#' and split into column names
            col_headers = line.strip().split()[2:]
        elif not line.startswith('#') and line.strip():
            data_lines.append(line.strip().split())
    
    if col_headers is None:
        raise ValueError(f"Could not find column headers in {stats_path}")
    
    # Create dataframe
    df = pd.DataFrame(data_lines, columns=col_headers)
    
    # Convert numeric columns where possible
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except ValueError:
            pass  # keep strings
    
    return df


def filter_subject(df_mri, label_key, label_column):
    #df_mri.map({'CN': 0, 'AD': 1})
    if label_column == "AD-CN":
        df_mri[label_key] = df_mri[label_key].map({'CN': 0, 'AD': 1})
    elif label_column == "AD-MCI":
        df_mri[label_key] = df_mri[label_key].map({'MCI': 0, 'AD': 1})
    elif label_column == "CN-MCI":
        df_mri[label_key] = df_mri[label_key].map({'CN': 0, 'MCI': 1})
    
    return df_mri