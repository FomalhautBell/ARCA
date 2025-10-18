#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description='将 windows 与 cluster 写入同一张表')
    parser.add_argument('--windows', required=True, help='windows.tsv 的路径')
    parser.add_argument('--clusters', required=True, help='windows_to_clusters.tsv 的路径')
    args = parser.parse_args()

    windows_path = Path(args.windows)
    clusters_path = Path(args.clusters)

    win_df = pd.read_csv(windows_path, sep='\t', dtype=str)
    clu_df = pd.read_csv(clusters_path, sep='\t', dtype=str)

    merged = win_df.merge(clu_df, on='window_id', how='left')
    if 'cluster_id' in merged.columns:
        merged = merged[merged['cluster_id'].notna()].copy()
    merged.to_csv(windows_path, sep='\t', index=False)

if __name__ == '__main__':
    main()