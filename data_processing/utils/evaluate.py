import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score


## evaluation using exhaustive search for best threshold
def __evaluate_results__(df_results, threshold=0.95):
    df_summary = pd.DataFrame(columns=["test_sample", "test_label", "predict"])
    for patient_id in np.unique(df_results['test_sample']):
        df = df_results[df_results['test_sample']==patient_id].copy()
        df['match'] = df['predict'] >= threshold
        label_counts = df[df['match']].groupby('template_label').size()
        predicted_label = label_counts.idxmax() if not label_counts.empty else 0
        # if predicted_label is None:
        #     predicted_label = 1
        #     prob = df['predict'].mean()
        # else:
        #     if predicted_label == 0:
        #         prob = 1 - df[df['match']]['predict'].mean()
        #     elif predicted_label == 1:
        #         prob = df[df['match']]['predict'].mean()

        data_row = {"test_sample": patient_id, "test_label": df['test_label'].values[0], "predict": predicted_label}
        df_summary = pd.concat([df_summary, pd.DataFrame([data_row])], ignore_index=True)
    return df_summary

def find_best_threshold(df_results, metric="f1", thresholds=None, gap=10):
    if thresholds is None:
        mean_predict = df_results['predict'].mean()
        std_predict = df_results['predict'].std()
        thresholds = np.linspace(mean_predict - 2 * std_predict, mean_predict + 2 * std_predict, 10)

    best_threshold = None
    best_score = -1
    scores = []

    for t in thresholds:
        df_summary = __evaluate_results__(df_results, threshold=t)

        y_true, y_pred = list(df_summary["test_label"].values), list(df_summary["predict"].values)
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)  # Handles division by zero
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sensitivity = recall_score(y_true, y_pred, zero_division=0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        if metric == "f1":
            score = f1
        elif metric == "sensitivity":
            score = sensitivity
        elif metric == "specificity":
            score = specificity
        elif metric == "acc":
            score = accuracy
        
        if score > best_score:
            best_score = score
            best_threshold = t
            # print_str = f"test @ epoch {max_epoch}, acc = {accuracy}, precision = {precision}, f1 = {f1}, sensitivity = {sensitivity}, specificity = {specificity}"

    # print(f"Best threshold = {best_threshold:.3f}, {metric} = {best_score:.4f}")
    # print(print_str)
    return best_threshold, pd.DataFrame(scores, columns=["threshold", metric])


def evaluate_results(df_results, threshold=0.95):
    df_summary = pd.DataFrame(columns=["test_sample", "test_label", "predict", "prob"])
    for patient_id in np.unique(df_results['test_sample']):
        df = df_results[df_results['test_sample']==patient_id].copy()
        df['match'] = df['predict'] >= threshold
        label_counts = df[df['match']].groupby('template_label').size()
        predicted_label = label_counts.idxmax() if not label_counts.empty else None
        if predicted_label is None:
            predicted_label = 1

        data_row = {"test_sample": patient_id, "test_label": df['test_label'].values[0], "predict": predicted_label}
        df_summary = pd.concat([df_summary, pd.DataFrame([data_row])], ignore_index=True)
    return df_summary


def plot_losses(path, loss_train, loss_test, n_eval):
    plt.figure(figsize=(8, 6))
    plt.plot(loss_train, label="Train Loss", marker='o')
    plt.plot(range(0, len(loss_train), n_eval), loss_test, label="Test Loss", marker='x')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Testing Loss")
    plt.legend()
    plt.grid(True)
    
    save_path = os.path.join(path, "loss.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()