#!/usr/bin/env python3
import os
import glob
import argparse
import warnings
from typing import Optional, Tuple, Dict, Any, List, Set
import pandas as pd
import numpy as np
from scipy import stats
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# -----------------------
# Enhanced BED territory handling
# -----------------------
def compute_capture_mb(bed_path: str, merge_overlaps: bool = True) -> Tuple[float, Dict[str, Any]]:
    """
    Compute capture territory with overlap handling and validation.
    Returns territory size and metadata for QC.
    """
    bed = pd.read_csv(bed_path, sep="\t", header=None, comment="#", dtype={0: str, 1: int, 2: int})
    if bed.shape[1] < 3:
        raise ValueError(f"BED file appears malformed: {bed_path}")
    
    bed.columns = ["chr", "start", "end"] + [f"col{i}" for i in range(4, bed.shape[1] + 1)]
    
    # Validate coordinates
    invalid_coords = bed[bed["start"] >= bed["end"]]
    if not invalid_coords.empty:
        logger.warning(f"Found {len(invalid_coords)} invalid intervals (start >= end)")
        bed = bed[bed["start"] < bed["end"]]
    
    # Handle overlapping intervals if requested
    original_intervals = len(bed)
    original_bases = int((bed["end"] - bed["start"]).sum())
    
    if merge_overlaps:
        # Simple merge by chromosome
        merged_intervals = []
        for chrom in bed["chr"].unique():
            chrom_bed = bed[bed["chr"] == chrom].sort_values("start")
            merged = []
            for _, row in chrom_bed.iterrows():
                if not merged or row["start"] > merged[-1][1]:
                    merged.append([row["start"], row["end"]])
                else:
                    merged[-1][1] = max(merged[-1][1], row["end"])
            merged_intervals.extend([[chrom, start, end] for start, end in merged])
        
        merged_bed = pd.DataFrame(merged_intervals, columns=["chr", "start", "end"])
        total_bases = int((merged_bed["end"] - merged_bed["start"]).sum())
        final_intervals = len(merged_bed)
    else:
        total_bases = original_bases
        final_intervals = original_intervals
    
    metadata = {
        "original_intervals": original_intervals,
        "final_intervals": final_intervals,
        "original_bases": original_bases,
        "merged_bases": total_bases,
        "overlap_detected": original_bases != total_bases
    }
    
    return total_bases / 1_000_000.0, metadata

# --------------------------------------------
# Enhanced variant classification
# --------------------------------------------
class TMBClassifier:
    """Enhanced mutation classifier for TMB calculation."""
    
    # More precise clinical categories based on current literature
    HIGH_IMPACT = {
        "stop_gained", "stop_lost", "start_lost", 
        "frameshift_variant", "splice_acceptor_variant", 
        "splice_donor_variant", "transcript_ablation"
    }
    
    MODERATE_IMPACT = {
        "missense_variant", "inframe_insertion", "inframe_deletion",
        "splice_region_variant", "protein_altering_variant"
    }
    
    LOW_IMPACT = {
        "synonymous_variant", "stop_retained_variant", 
        "incomplete_terminal_codon_variant"
    }
    
    # Expanded set for research purposes
    CODING_VARIANTS = HIGH_IMPACT | MODERATE_IMPACT | {
        "coding_sequence_variant", "exon_variant",
        "mature_miRNA_variant"
    }
    
    NON_CODING = {
        "3_prime_UTR_variant", "5_prime_UTR_variant",
        "intron_variant", "upstream_gene_variant",
        "downstream_gene_variant", "regulatory_region_variant"
    }
    
    @classmethod
    def classify_variant(cls, consequence: str) -> Dict[str, bool]:
        """Classify a single variant consequence."""
        if pd.isna(consequence):
            return {"high_impact": False, "moderate_impact": False, "coding": False, "clinical_tmb": False}
        
        cons_lower = str(consequence).lower()
        
        # Check for multiple consequences (common in VEP annotations)
        consequences = [c.strip() for c in cons_lower.replace(",", "&").split("&")]
        
        high_impact = any(any(hi in c for hi in cls.HIGH_IMPACT) for c in consequences)
        moderate_impact = any(any(mi in c for mi in cls.MODERATE_IMPACT) for c in consequences)
        coding = high_impact or moderate_impact or any(any(cv in c for cv in cls.CODING_VARIANTS) for c in consequences)
        
        # Clinical TMB typically uses high + moderate impact only
        clinical_tmb = high_impact or moderate_impact
        
        return {
            "high_impact": high_impact,
            "moderate_impact": moderate_impact,
            "coding": coding,
            "clinical_tmb": clinical_tmb
        }

# --------------------------------------------
# Enhanced QC and filtering
# --------------------------------------------
class VariantQC:
    """Quality control for variant calls."""
    
    def __init__(self, min_depth: int = 20, min_vaf: float = 0.05, 
                 max_germline_vaf: float = 0.45, max_vaf: float = 0.95):
        self.min_depth = min_depth
        self.min_vaf = min_vaf
        self.max_germline_vaf = max_germline_vaf
        self.max_vaf = max_vaf
    
    def apply_qc(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Apply quality control filters and return QC statistics."""
        initial_count = len(df)
        stats = {"initial": initial_count}
        
        # Filter by PASS
        if "_pass" in df.columns:
            df_filtered = df[df["_pass"]].copy()
            stats["after_pass_filter"] = len(df_filtered)
        else:
            df_filtered = df.copy()
            stats["after_pass_filter"] = initial_count
        
        # Depth filtering
        if "_dp" in df.columns and df["_dp"].notna().any():
            depth_mask = df_filtered["_dp"] >= self.min_depth
            df_filtered = df_filtered[depth_mask]
            stats["after_depth_filter"] = len(df_filtered)
        else:
            stats["after_depth_filter"] = len(df_filtered)
            logger.warning("No depth information available for filtering")
        
        # VAF filtering (remove likely germline and artifacts)
        if "_vaf" in df.columns and df["_vaf"].notna().any():
            # Remove very low VAF (artifacts) and high VAF (likely germline)
            vaf_mask = (
                (df_filtered["_vaf"] >= self.min_vaf) & 
                ((df_filtered["_vaf"] <= self.max_germline_vaf) | (df_filtered["_vaf"] >= self.max_vaf))
            )
            df_filtered = df_filtered[vaf_mask]
            stats["after_vaf_filter"] = len(df_filtered)
        else:
            stats["after_vaf_filter"] = len(df_filtered)
            logger.warning("No VAF information available for filtering")
        
        return df_filtered, stats

# --------------------------------------------
# Enhanced variant loading with validation
# --------------------------------------------
def load_variants_from_excel(excel_path: str, qc_params: Optional[Dict] = None) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """Load variants with enhanced validation and QC."""
    xlsx = pd.ExcelFile(excel_path)
    target_sheet = choose_sheet_with_seq_ontology(xlsx)
    if target_sheet is None:
        raise ValueError(f"No sheets found in {excel_path}")
    
    df = pd.read_excel(excel_path, sheet_name=target_sheet)
    logger.info(f"Loaded {len(df)} variants from {excel_path}")
    
    # Store original column names for reporting
    original_columns = df.columns.tolist()
    
    # Normalize helpful flags (existing code...)
    cols_lower = {c.lower().strip(): c for c in df.columns}
    
    # Enhanced filter column detection
    filter_col = None
    for possible in ["filter", "pass", "qual_filter", "variant_filter"]:
        if possible in cols_lower:
            filter_col = cols_lower[possible]
            break
    
    if filter_col:
        df["_pass"] = df[filter_col].astype(str).str.upper().eq("PASS")
    else:
        df["_pass"] = True
        logger.warning("No FILTER column detected, assuming all variants PASS")
    
    # Enhanced sequence ontology detection
    seq_col_name = None
    for pattern in ["sequence ontology", "consequence", "variant_classification", 
                   "effect", "annotation", "most_severe_consequence"]:
        matches = [c for c in df.columns if pattern.lower() in str(c).lower()]
        if matches:
            seq_col_name = matches[0]
            break
    
    if not seq_col_name:
        raise ValueError("Could not locate consequence/annotation column")
    
    # Enhanced VAF detection
    vaf_col = None
    for pattern in ["variant allele fraction", "vaf", "allele_frequency", "tumor_vaf"]:
        if pattern in cols_lower:
            vaf_col = cols_lower[pattern]
            break
    
    if vaf_col:
        df["_vaf"] = pd.to_numeric(df[vaf_col], errors="coerce")
    else:
        df["_vaf"] = np.nan
        logger.warning("No VAF column detected")
    
    # Enhanced depth detection (existing logic but with more patterns...)
    depth_col = None
    for pattern in ["dp", "depth", "read_depth", "total_depth", "coverage"]:
        if pattern in cols_lower:
            depth_col = cols_lower[pattern]
            break
    
    if depth_col:
        df["_dp"] = pd.to_numeric(df[depth_col], errors="coerce")
    else:
        # Try to compute from allelic depths
        ad_col = None
        for pattern in ["allelic_depths", "ad", "ref_alt_depths"]:
            if pattern in cols_lower:
                ad_col = cols_lower[pattern]
                break
        
        if ad_col:
            def ad_to_dp(x):
                try:
                    if pd.isna(x):
                        return np.nan
                    parts = str(x).replace(";", ",").split(",")
                    nums = [float(p) for p in parts if p.strip() not in ("", "nan", ".", "NA")]
                    return np.nansum(nums) if nums else np.nan
                except Exception:
                    return np.nan
            
            df["_dp"] = df[ad_col].apply(ad_to_dp)
        else:
            df["_dp"] = np.nan
            logger.warning("No depth column detected")
    
    # Apply QC if parameters provided
    qc_stats = {}
    if qc_params:
        qc = VariantQC(**qc_params)
        df, qc_stats = qc.apply_qc(df)
    
    # Deduplication with better coordinate handling
    df = perform_deduplication(df)
    
    metadata = {
        "original_columns": original_columns,
        "sheet_name": target_sheet,
        "seq_col_name": seq_col_name,
        "vaf_col": vaf_col,
        "depth_col": depth_col,
        "qc_stats": qc_stats
    }
    
    return df, seq_col_name, metadata

def perform_deduplication(df: pd.DataFrame) -> pd.DataFrame:
    """Enhanced deduplication with better coordinate parsing."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    
    # Try multiple coordinate formats
    coord_patterns = [
        ("chr:pos", "ref/alt"), ("chr_pos", "ref_alt"), 
        ("chrom:pos", "ref:alt"), ("chromosome", "position", "reference", "alternate")
    ]
    
    dedup_cols = []
    
    for pattern in coord_patterns:
        if len(pattern) == 2:  # chr:pos and ref/alt format
            chrpos_col = next((cols_lower[c] for c in cols_lower if c in pattern[0].lower()), None)
            refalt_col = next((cols_lower[c] for c in cols_lower if c in pattern[1].lower()), None)
            
            if chrpos_col and refalt_col:
                # Parse chr:pos
                cp = df[chrpos_col].astype(str).str.split("[: -]", n=1, expand=True)
                if cp.shape[1] == 2:
                    df["_chr"] = cp[0].str.replace("chr", "", case=False)
                    df["_pos"] = pd.to_numeric(cp[1], errors="coerce")
                
                # Parse ref/alt
                ra = df[refalt_col].astype(str).str.replace(" ", "").str.split("/", n=1, expand=True)
                if ra.shape[1] == 2:
                    df["_ref"] = ra[0]
                    df["_alt"] = ra[1]
                
                dedup_cols = [c for c in ["_chr", "_pos", "_ref", "_alt"] if c in df.columns]
                break
        
        elif len(pattern) == 4:  # separate columns
            col_mapping = {}
            for i, col_name in enumerate(["_chr", "_pos", "_ref", "_alt"]):
                found_col = next((cols_lower[c] for c in cols_lower if pattern[i] in c), None)
                if found_col:
                    col_mapping[col_name] = found_col
            
            if len(col_mapping) >= 3:  # Need at least chr, pos, and one allele
                for new_col, orig_col in col_mapping.items():
                    if new_col == "_pos":
                        df[new_col] = pd.to_numeric(df[orig_col], errors="coerce")
                    elif new_col == "_chr":
                        df[new_col] = df[orig_col].astype(str).str.replace("chr", "", case=False)
                    else:
                        df[new_col] = df[orig_col].astype(str)
                
                dedup_cols = list(col_mapping.keys())
                break
    
    # Perform deduplication if we found coordinate columns
    if dedup_cols:
        initial_count = len(df)
        df = df.drop_duplicates(subset=dedup_cols)
        final_count = len(df)
        if initial_count != final_count:
            logger.info(f"Removed {initial_count - final_count} duplicate variants")
    
    return df

def choose_sheet_with_seq_ontology(xlsx: pd.ExcelFile) -> Optional[str]:
    """Enhanced sheet selection logic."""
    # First priority: sheets with sequence ontology
    for sh in xlsx.sheet_names:
        try:
            df = pd.read_excel(xlsx, sheet_name=sh, nrows=0)  # Just headers
            if any("sequence ontology" in str(c).lower() for c in df.columns):
                return sh
        except Exception:
            continue
    
    # Second priority: sheets with other annotation columns
    for sh in xlsx.sheet_names:
        try:
            df = pd.read_excel(xlsx, sheet_name=sh, nrows=0)
            annotation_patterns = ["consequence", "effect", "annotation", "variant_classification"]
            if any(any(pattern in str(c).lower() for pattern in annotation_patterns) for c in df.columns):
                return sh
        except Exception:
            continue
    
    # Fallback: first sheet that's not obviously metadata
    for sh in xlsx.sheet_names:
        if not any(word in sh.lower() for word in ["summary", "metadata", "info", "readme"]):
            return sh
    
    return xlsx.sheet_names[0] if xlsx.sheet_names else None

# --------------------------------
# Enhanced TMB calculation with confidence intervals
# --------------------------------
def compute_tmb_with_confidence(counts: int, territory_mb: float, 
                               confidence_level: float = 0.95) -> Dict[str, float]:
    """Compute TMB with confidence intervals using Poisson statistics."""
    if territory_mb <= 0:
        return {"tmb": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}
    
    tmb = counts / territory_mb
    
    # Poisson confidence interval
    alpha = 1 - confidence_level
    ci_lower = stats.chi2.ppf(alpha/2, 2*counts) / (2 * territory_mb) if counts > 0 else 0
    ci_upper = stats.chi2.ppf(1-alpha/2, 2*(counts+1)) / (2 * territory_mb)
    
    return {
        "tmb": round(tmb, 3),
        "ci_lower": round(ci_lower, 3),
        "ci_upper": round(ci_upper, 3)
    }

# Main computation function would be updated to use these enhancements...
def compute_tmb_for_excel(excel_path: str, capture_mb: float, 
                         qc_params: Optional[Dict] = None,
                         confidence_level: float = 0.95) -> Tuple[str, Dict[str, Any]]:
    """Enhanced TMB computation with improved classification and QC."""
    
    df, seq_col_name, metadata = load_variants_from_excel(excel_path, qc_params)
    
    # Apply enhanced classification
    classifier = TMBClassifier()
    
    # Classify all variants
    classifications = df[seq_col_name].apply(classifier.classify_variant)
    class_df = pd.DataFrame(classifications.tolist())
    
    # Count variants in each category
    categories = {
        "clinical_tmb": class_df["clinical_tmb"].sum(),
        "high_impact": class_df["high_impact"].sum(),
        "moderate_impact": class_df["moderate_impact"].sum(),
        "coding": class_df["coding"].sum()
    }
    
    # Compute TMB with confidence intervals for each category
    tmb_results = {}
    for category, count in categories.items():
        tmb_results[category] = compute_tmb_with_confidence(
            count, capture_mb, confidence_level
        )
    
    # Generate enhanced report
    base = os.path.splitext(os.path.basename(excel_path))[0]
    out_txt = os.path.join(os.path.dirname(excel_path), f"{base}.TMB_enhanced.txt")
    
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"Enhanced TMB Analysis Report\n")
        f.write(f"=" * 50 + "\n\n")
        f.write(f"Input Excel: {os.path.basename(excel_path)}\n")
        f.write(f"Sheet analyzed: {metadata['sheet_name']}\n")
        f.write(f"Consequence column: {seq_col_name}\n")
        f.write(f"Capture territory: {capture_mb:.3f} Mb\n")
        f.write(f"Confidence level: {confidence_level:.0%}\n\n")
        
        if metadata["qc_stats"]:
            f.write("Quality Control Summary:\n")
            f.write("-" * 25 + "\n")
            for step, count in metadata["qc_stats"].items():
                f.write(f"{step.replace('_', ' ').title()}: {count}\n")
            f.write("\n")
        
        f.write("TMB Results by Category:\n")
        f.write("-" * 25 + "\n")
        for category, results in tmb_results.items():
            count = categories[category]
            f.write(f"\n{category.replace('_', ' ').title()}:\n")
            f.write(f"  Mutations: {count}\n")
            f.write(f"  TMB: {results['tmb']:.3f} mut/Mb\n")
            f.write(f"  95% CI: ({results['ci_lower']:.3f} - {results['ci_upper']:.3f})\n")
    
    # Return summary data
    row_data = {
        "sample_file": os.path.basename(excel_path),
        "capture_mb": round(capture_mb, 3),
        "total_variants": len(df),
        **{f"{cat}_count": categories[cat] for cat in categories},
        **{f"{cat}_{key}": results[key] for cat, results in tmb_results.items() for key in results},
        "seq_col": seq_col_name,
        "report_path": out_txt
    }
    
    return out_txt, row_data

def main():
    """Enhanced main function with robust automatic processing."""
    ap = argparse.ArgumentParser(
        description="Enhanced TMB calculator with clinical-grade QC and statistics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--dir", type=str, default=os.getcwd(), 
                   help="Directory to scan for Excel files")
    ap.add_argument("--bed", type=str, default=None, 
                   help="BED file path (auto-detected if not provided)")
    ap.add_argument("--summary", type=str, default="TMB_enhanced_summary.csv", 
                   help="Output summary CSV filename")
    ap.add_argument("--min-depth", type=int, default=20, 
                   help="Minimum read depth for variant inclusion")
    ap.add_argument("--min-vaf", type=float, default=0.05, 
                   help="Minimum VAF for variant inclusion")
    ap.add_argument("--max-germline-vaf", type=float, default=0.45, 
                   help="Maximum VAF to avoid germline variants")
    ap.add_argument("--confidence", type=float, default=0.95, 
                   help="Confidence level for TMB intervals")
    ap.add_argument("--merge-bed-overlaps", action="store_true", default=True,
                   help="Merge overlapping BED intervals")
    ap.add_argument("--no-qc", action="store_true", 
                   help="Skip quality control filtering")
    
    args = ap.parse_args()
    
    # Validate directory
    scan_dir = os.path.abspath(args.dir)
    if not os.path.isdir(scan_dir):
        raise SystemExit(f"ERROR: Directory not found: {scan_dir}")
    
    logger.info(f"Scanning directory: {scan_dir}")
    
    # Auto-detect BED file
    bed_path = args.bed
    if bed_path is None:
        beds = glob.glob(os.path.join(scan_dir, "*.bed"))
        if len(beds) == 0:
            raise SystemExit("ERROR: No BED file provided and none found in directory. Use --bed PATH.")
        elif len(beds) > 1:
            # Prefer capture/exome BED files
            preferred = [b for b in beds if any(k in os.path.basename(b).lower() 
                        for k in ["exome", "capture", "target", "panel"])]
            bed_path = preferred[0] if preferred else beds[0]
            logger.info(f"Multiple BED files found, selected: {os.path.basename(bed_path)}")
        else:
            bed_path = beds[0]
    
    if not os.path.isfile(bed_path):
        raise SystemExit(f"ERROR: BED file not found: {bed_path}")
    
    # Compute capture territory
    try:
        capture_mb, bed_metadata = compute_capture_mb(bed_path, args.merge_bed_overlaps)
        logger.info(f"BED file: {os.path.basename(bed_path)}")
        logger.info(f"Capture territory: {capture_mb:.3f} Mb")
        if bed_metadata["overlap_detected"]:
            logger.info(f"Overlaps merged: {bed_metadata['original_intervals']} → {bed_metadata['final_intervals']} intervals")
    except Exception as e:
        raise SystemExit(f"ERROR: Failed to process BED file: {e}")
    
    # Find Excel files (exclude temporary files)
    excel_patterns = ["*.xlsx", "*.xls"]
    excel_files = []
    for pattern in excel_patterns:
        excel_files.extend(glob.glob(os.path.join(scan_dir, pattern)))
    
    # Filter out temporary files and system files
    excel_files = [f for f in excel_files if not os.path.basename(f).startswith(("~", "."))]
    
    if not excel_files:
        raise SystemExit(f"ERROR: No Excel files found in {scan_dir}")
    
    logger.info(f"Found {len(excel_files)} Excel file(s) to process")
    
    # Setup QC parameters
    qc_params = None if args.no_qc else {
        "min_depth": args.min_depth,
        "min_vaf": args.min_vaf,
        "max_germline_vaf": args.max_germline_vaf,
        "max_vaf": 0.95  # Fixed upper bound for somatic variants
    }
    
    # Process each Excel file
    summary_rows = []
    successful_files = 0
    failed_files = []
    
    for excel_file in excel_files:
        logger.info(f"Processing: {os.path.basename(excel_file)}")
        try:
            report_path, summary_data = compute_tmb_for_excel(
                excel_file, capture_mb, qc_params, args.confidence
            )
            
            # Add metadata to summary
            summary_data.update({
                "bed_file": os.path.basename(bed_path),
                "qc_applied": not args.no_qc,
                "min_depth_used": args.min_depth if qc_params else "N/A",
                "min_vaf_used": args.min_vaf if qc_params else "N/A"
            })
            
            summary_rows.append(summary_data)
            successful_files += 1
            logger.info(f"✓ Generated report: {os.path.basename(report_path)}")
            
        except Exception as e:
            logger.error(f"✗ Failed to process {os.path.basename(excel_file)}: {e}")
            failed_files.append((excel_file, str(e)))
    
    # Generate comprehensive summary
    if summary_rows:
        summary_path = os.path.join(scan_dir, args.summary)
        summary_df = pd.DataFrame(summary_rows)
        
        # Add summary statistics
        summary_stats = {
            "analysis_timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_files_found": len(excel_files),
            "files_processed_successfully": successful_files,
            "files_failed": len(failed_files),
            "bed_file_used": os.path.basename(bed_path),
            "capture_territory_mb": capture_mb,
            "qc_parameters_applied": not args.no_qc,
            "confidence_level": args.confidence
        }
        
        # Write main summary
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"✓ Summary written: {summary_path}")
        
        # Write analysis metadata
        metadata_path = os.path.join(scan_dir, "TMB_analysis_metadata.txt")
        with open(metadata_path, "w") as f:
            f.write("TMB Analysis Metadata\n")
            f.write("=" * 30 + "\n\n")
            for key, value in summary_stats.items():
                f.write(f"{key.replace('_', ' ').title()}: {value}\n")
            
            if failed_files:
                f.write(f"\nFailed Files ({len(failed_files)}):\n")
                f.write("-" * 20 + "\n")
                for file_path, error in failed_files:
                    f.write(f"{os.path.basename(file_path)}: {error}\n")
            
            f.write(f"\nBED File Statistics:\n")
            f.write("-" * 20 + "\n")
            for key, value in bed_metadata.items():
                f.write(f"{key.replace('_', ' ').title()}: {value}\n")
        
        logger.info(f"✓ Analysis metadata written: {metadata_path}")
        
        # Print summary to console
        print(f"\n{'='*60}")
        print(f"TMB ANALYSIS COMPLETE")
        print(f"{'='*60}")
        print(f"Files processed: {successful_files}/{len(excel_files)}")
        print(f"Capture territory: {capture_mb:.3f} Mb")
        print(f"Summary file: {args.summary}")
        
        if successful_files > 0:
            print(f"\nTMB Summary Statistics:")
            print(f"Clinical TMB range: {summary_df['clinical_tmb_tmb'].min():.1f} - {summary_df['clinical_tmb_tmb'].max():.1f} mut/Mb")
            print(f"Mean Clinical TMB: {summary_df['clinical_tmb_tmb'].mean():.1f} ± {summary_df['clinical_tmb_tmb'].std():.1f} mut/Mb")
        
        if failed_files:
            print(f"\nFailed files: {len(failed_files)}")
            for file_path, _ in failed_files:
                print(f"  - {os.path.basename(file_path)}")
        
        print(f"\n✓ Analysis complete. Check individual .TMB_enhanced.txt files for detailed results.")
        
    else:
        logger.error("No files were processed successfully")
        raise SystemExit("ERROR: No TMB calculations completed")

if __name__ == "__main__":
    main()