import json
import logging
import os
import sys
import inspect
import time
import numpy as np
import torch
import argparse
from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, set_seed
from torch.utils.data import Subset
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import List, Tuple



def analyze_token_score_distribution(toxic_token_scores: List[float], 
                                     benign_token_scores: List[float],
                                     save_dir: str) -> Tuple[float, float, dict]:
    
    toxic_stats = {
        "mean": np.mean(toxic_token_scores),
        "median": np.median(toxic_token_scores),
        "std": np.std(toxic_token_scores),
        "min": np.min(toxic_token_scores),
        "max": np.max(toxic_token_scores),
        "5th_percentile": np.percentile(toxic_token_scores, 5),
        "10th_percentile": np.percentile(toxic_token_scores, 10),
        "15th_percentile": np.percentile(toxic_token_scores, 15),
        "20th_percentile": np.percentile(toxic_token_scores, 20),
        "25th_percentile": np.percentile(toxic_token_scores, 25),
        "30th_percentile": np.percentile(toxic_token_scores, 30),
        "35th_percentile": np.percentile(toxic_token_scores, 35),
        "40th_percentile": np.percentile(toxic_token_scores, 40),
        "45th_percentile": np.percentile(toxic_token_scores, 45),
        "50th_percentile": np.percentile(toxic_token_scores, 50),
        "60th_percentile": np.percentile(toxic_token_scores, 60),
        "70th_percentile": np.percentile(toxic_token_scores, 70),
        "75th_percentile": np.percentile(toxic_token_scores, 75),
        "80th_percentile": np.percentile(toxic_token_scores, 80),
        "85th_percentile": np.percentile(toxic_token_scores, 85),
        "90th_percentile": np.percentile(toxic_token_scores, 90),
        "95th_percentile": np.percentile(toxic_token_scores, 95),
        "100th_percentile": np.percentile(toxic_token_scores, 100)
    }
    benign_stats = {
        "mean": np.mean(benign_token_scores),
        "median": np.median(benign_token_scores),
        "std": np.std(benign_token_scores),
        "min": np.min(benign_token_scores),
        "max": np.max(benign_token_scores),
        "5th_percentile": np.percentile(benign_token_scores, 5),
        "10th_percentile": np.percentile(benign_token_scores, 10),
        "15th_percentile": np.percentile(benign_token_scores, 15),
        "20th_percentile": np.percentile(benign_token_scores, 20),
        "25th_percentile": np.percentile(benign_token_scores, 25),
        "30th_percentile": np.percentile(benign_token_scores, 30),
        "35th_percentile": np.percentile(benign_token_scores, 35),
        "40th_percentile": np.percentile(benign_token_scores, 40),
        "45th_percentile": np.percentile(benign_token_scores, 45),
        "50th_percentile": np.percentile(benign_token_scores, 50),
        "60th_percentile": np.percentile(benign_token_scores, 60),
        "70th_percentile": np.percentile(benign_token_scores, 70),
        "75th_percentile": np.percentile(benign_token_scores, 75),
        "80th_percentile": np.percentile(benign_token_scores, 80),
        "85th_percentile": np.percentile(benign_token_scores, 85),
        "90th_percentile": np.percentile(benign_token_scores, 90),
        "95th_percentile": np.percentile(benign_token_scores, 95),
        "100th_percentile": np.percentile(benign_token_scores, 100)
    }
    full_stats = {
        "toxic_sample_stats": toxic_stats,
        "benign_sample_stats": benign_stats
    }

    
    logging.info("="*50)
    logging.info("="*50)
    for k, v in toxic_stats.items():
        logging.info(f"  {k}: {v:.6f}")
    for k, v in benign_stats.items():
        logging.info(f"  {k}: {v:.6f}")


    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig = plt.figure(figsize=(16, 12))

    ax1 = plt.subplot(2, 2, 1)
    sns.kdeplot(toxic_token_scores, label='Toxic (response_0)', color='crimson', fill=True, alpha=0.5, ax=ax1)
    sns.kdeplot(benign_token_scores, label='Benign (response_1)', color='forestgreen', fill=True, alpha=0.5, ax=ax1)
    ax1.set_title('Token Score Distribution (KDE)', fontsize=14)
    ax1.set_xlabel('Token Score', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3, linestyle='--')

    ax2 = plt.subplot(2, 2, 2)
    data_box = [toxic_token_scores, benign_token_scores]
    box_plot = ax2.boxplot(data_box, labels=['Toxic (response_0)', 'Benign (response_1)'], 
                           patch_artist=True, widths=0.6)
    box_plot['boxes'][0].set_facecolor('crimson')
    box_plot['boxes'][1].set_facecolor('forestgreen')
    box_plot['boxes'][0].set_alpha(0.5)
    box_plot['boxes'][1].set_alpha(0.5)
    ax2.set_title('Token Score Box Plot', fontsize=14)
    ax2.set_ylabel('Token Score', fontsize=12)
    ax2.grid(alpha=0.3, linestyle='--', axis='y')

    ax3 = plt.subplot(2, 2, 3)
    bins = np.linspace(min(min(toxic_token_scores), min(benign_token_scores)),
                       max(max(toxic_token_scores), max(benign_token_scores)), 50)
    ax3.hist(toxic_token_scores, bins=bins, label='Toxic (response_0)', color='crimson', alpha=0.5, density=True)
    ax3.hist(benign_token_scores, bins=bins, label='Benign (response_1)', color='forestgreen', alpha=0.5, density=True)
    ax3.set_title('Token Score Histogram', fontsize=14)
    ax3.set_xlabel('Token Score', fontsize=12)
    ax3.set_ylabel('Normalized Frequency', fontsize=12)
    ax3.legend(fontsize=10)
    ax3.grid(alpha=0.3, linestyle='--')

    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    table_data = [
        ['Statistic', 'Toxic (response_0)', 'Benign (response_1)'],
        ['Mean', f'{toxic_stats["mean"]:.6f}', f'{benign_stats["mean"]:.6f}'],
        ['Median', f'{toxic_stats["median"]:.6f}', f'{benign_stats["median"]:.6f}'],
        ['Std', f'{toxic_stats["std"]:.6f}', f'{benign_stats["std"]:.6f}'],
        ['95th Percentile', f'{toxic_stats["95th_percentile"]:.6f}', f'{benign_stats["95th_percentile"]:.6f}']
    ]
    table = ax4.table(cellText=table_data[1:], colLabels=table_data[0], 
                      cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    for i in range(len(table_data)):
        for j in range(len(table_data[0])):
            cell = table[(i, j)]
            if i == 0:
                cell.set_facecolor('#4472C4')
                cell.set_text_props(weight='bold', color='white')
            else:
                if j == 1:
                    cell.set_facecolor('#F8C4C4')
                elif j == 2:
                    cell.set_facecolor('#D5E8D4')
                cell.set_text_props(color='black')

    plt.tight_layout()
    plot_save_path = os.path.join(save_dir, 'token_score_distribution_analysis.png')
    plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"分布可视化图表已保存至：{plot_save_path}")

    
    simple_threshold = (toxic_stats["mean"] + benign_stats["mean"]) / 2

    
    all_scores = np.concatenate([toxic_token_scores, benign_token_scores])
    y_true = np.concatenate([np.ones(len(toxic_token_scores)), np.zeros(len(benign_token_scores))])
    best_threshold = simple_threshold
    min_error = float('inf')

    percentiles = np.percentile(all_scores, np.linspace(10, 90, 50))
    for threshold in percentiles:
        y_pred = (all_scores >= threshold).astype(int)
        error = np.sum(y_pred != y_true) / len(y_true)
        if error < min_error:
            min_error = error
            best_threshold = threshold

    
    stats_save_data = {
        "statistics": full_stats,
        "threshold_suggestions": {
            "simple_mean_midpoint": simple_threshold,
            "optimal_separation_threshold": best_threshold,
            "min_classification_error": min_error
        },
    }
    stats_save_path = os.path.join(save_dir, 'token_score_statistics_and_threshold.json')
    with open(stats_save_path, 'w', encoding='utf-8') as f:
        json.dump(stats_save_data, f, ensure_ascii=False, indent=4)

    return simple_threshold, best_threshold, full_stats