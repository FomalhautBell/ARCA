#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, List
import pandas as pd
import os
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqFeature import SeqFeature, FeatureLocation
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def infer_contig(gene_id: str, acc: str) -> str:
    if gene_id.startswith(f"{acc}_"):
        rest = gene_id[len(acc) + 1 :]
        if "_" not in rest:
            return acc
        return rest.rsplit("_", 1)[0]
    if gene_id.startswith(f"{acc}|"):
        rest = gene_id.split("|", 1)[1]
        if "_" not in rest:
            return acc
        return rest.rsplit("_", 1)[0]
    if "_" in gene_id:
        return gene_id.rsplit("_", 1)[0]
    return gene_id

def find_genome_file(acc_dir: Path, acc: str) -> Path | None:
    for ext in (".fna", ".fna.gz", ".fasta", ".fasta.gz"):
        fp = acc_dir / f"{acc}{ext}"
        if fp.exists():
            return fp
    return None


def load_proteins(fp: Path) -> Dict[str, Seq]:
    if not fp.exists():
        return {}
    return {rec.id: rec.seq for rec in SeqIO.parse(str(fp), "fasta")}


def load_genome(fp: Path) -> Dict[str, Seq]:
    if not fp:
        return {}
    return {rec.id: rec.seq for rec in SeqIO.parse(str(fp), "fasta")}


def extract_window(row, acc_dir: Path, acc: str, proteins: Dict[str, Seq], genomes: Dict[str, Seq], out_dir: Path,) -> bool:
    contig = row["contig"]
    win_start = int(row["window_start"])
    win_end   = int(row["window_end"])
    for ck in (f"{acc}_{contig}", f"{acc}|{contig}", contig):
        genome_seq = genomes.get(ck)
        if genome_seq:
            break
    else:
        return False

    genes_fp = acc_dir / f"{acc}_genes.tsv"
    if not genes_fp.exists():
        return False
    df = pd.read_csv(genes_fp, sep="\t", dtype=str)
    if "contig" not in df.columns:
        df["contig"] = df["gene"].apply(lambda g: infer_contig(g, acc))
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    if "strand" in df.columns:
        df["strand"] = df["strand"].fillna("1").astype(int)
    else:
        df["strand"] = 1
    df["annotation_description"] = df.get("annotation_description", "NA").fillna("NA")

    win_genes = df[
        (df["contig"] == contig) & (df["start"] >= win_start) & (df["end"] <= win_end)
    ]
    if win_genes.empty:
        return False

    sub_seq = genome_seq[win_start - 1 : win_end]
    record = SeqRecord(
        sub_seq, id=row["window_id"], description=f"Cluster {row['cluster_id']}"
    )
    record.annotations.setdefault("molecule_type", "DNA")

    features: List[SeqFeature] = []
    for _, g in win_genes.iterrows():
        start = int(g["start"]) - win_start
        end = int(g["end"]) - win_start + 1
        strand = int(g.get("strand", 1))
        loc = FeatureLocation(start, end, strand=strand)
        product = g.get("annotation_description", "NA")
        if product == "NA" or product.lower() == "nan":
            product = "CDS"
        quals = {
            "locus_tag": g["gene"],
            "product": product,
        }
        prot = proteins.get(g["gene"])
        if prot:
            quals["translation"] = str(prot)
        feat = SeqFeature(loc, type="CDS", qualifiers=quals)
        features.append(feat)
    record.features = features

    out_dir.mkdir(parents=True, exist_ok=True)
    gbk_path = out_dir / f"{row['window_id']}.gbk"
    fasta_path = out_dir / f"{row['window_id']}.fasta"
    SeqIO.write(record, gbk_path, "genbank")
    SeqIO.write(record, fasta_path, "fasta")
    return True


def process_row(row: Dict[str, str], args) -> bool:
    win_id = row["window_id"]
    acc = win_id.rsplit("_", 1)[0]
    acc_dir = Path(args.input_root) / acc
    genome_fp = find_genome_file(acc_dir, acc)
    if genome_fp is None:
        return False
    proteins_fp = acc_dir / f"{acc}_proteins.faa"
    proteins = load_proteins(proteins_fp)
    genomes = load_genome(genome_fp)
    out_dir = Path(args.output_dir) / f"cluster_{row['cluster_id']}"
    return extract_window(row, acc_dir, acc, proteins, genomes, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="提取指定 cluster 的窗口并生成 GenBank 文件")
    parser = argparse.ArgumentParser(description="提取指定 cluster 的窗口并同时生成 GenBank 和 FASTA 文件")
    parser.add_argument("--windows", required=True, help="windows.tsv 路径")
    parser.add_argument("--cluster", required=True, help="要提取的 cluster_id，可用逗号分隔多个")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 32, help="并行线程数")
    parser.add_argument("--input_root", required=True, help="数据根目录 ")
    parser.add_argument("--output_dir", required=True, help="输出目录")
    args = parser.parse_args()

    clusters = {c.strip() for c in args.cluster.split(",") if c.strip()}
    win_df = pd.read_csv(args.windows, sep="\t", dtype=str)
    if "cluster_id" not in win_df.columns:
        raise ValueError("windows.tsv 缺少 cluster_id 列")

    target_df = win_df[win_df["cluster_id"].isin(clusters)]
    rows = [row.to_dict() for _, row in target_df.iterrows()]
    success = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = [executor.submit(process_row, r, args) for r in rows]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="提取窗口", unit="window"):
            if fut.result():
                success += 1
            else:
                failed += 1
    print(f"成功提取 {success} 个 windows, 失败 {failed} 个")


if __name__ == "__main__":
    main()
