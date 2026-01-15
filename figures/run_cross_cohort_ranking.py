#!/usr/bin/env python3
"""
Script to generate cross-cohort ranking summary across all cancer types.

This script aggregates rankings from multiple cohorts and creates a comprehensive
visualization showing which methods perform best across different metric categories.
"""

import sys
from pathlib import Path

# Add the figures directory to the path so we can import compare_metrics
figures_dir = Path(__file__).parent
sys.path.insert(0, str(figures_dir))

import argparse
from compare_metrics import create_cross_cohort_ranking_summary


def main():
    parser = argparse.ArgumentParser(
        description='Generate cross-cohort ranking summary for all cancer types'
    )
    parser.add_argument(
        '--cohort_dirs',
        nargs='+',
        required=True,
        help='Paths to cohort result directories (e.g., results/bladder results/gbm)'
    )
    parser.add_argument(
        '--output_dir',
        required=True,
        help='Output directory for the summary figure'
    )
    
    args = parser.parse_args()
    
    # Verify all cohort directories exist
    cohort_dirs = []
    for cohort_dir in args.cohort_dirs:
        cohort_path = Path(cohort_dir)
        if not cohort_path.exists():
            print(f"Warning: Cohort directory {cohort_dir} does not exist, skipping...")
            continue
        cohort_dirs.append(str(cohort_path))
    
    if not cohort_dirs:
        print("ERROR: No valid cohort directories found. Exiting.")
        return 1
    
    print(f"\n{'='*70}")
    print(f"CROSS-COHORT RANKING ANALYSIS")
    print(f"{'='*70}")
    print(f"\nAnalyzing {len(cohort_dirs)} cohorts:")
    for cohort_dir in cohort_dirs:
        cohort_name = Path(cohort_dir).name
        print(f"  - {cohort_name}")
    
    print(f"\nOutput directory: {args.output_dir}")
    print(f"\n{'='*70}\n")
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate cross-cohort ranking summary
    try:
        rankings_df = create_cross_cohort_ranking_summary(cohort_dirs, str(output_path))
        
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}\n")
        print("Average Rankings Across All Cohorts:")
        print(rankings_df.to_string())
        print(f"\n{'='*70}")
        print("✅ Cross-cohort ranking analysis complete!")
        print(f"{'='*70}\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ ERROR: Failed to generate cross-cohort ranking summary")
        print(f"Error message: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

