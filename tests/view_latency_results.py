#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Brainboxes Limited
# This file is part of Brainboxes Rock Paper Scissors AI Vision System Demo
#
# View and compare latency test results
# Run with: python tests/view_latency_results.py

import json
import os
import argparse
from datetime import datetime

RESULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "latency_results.json")


def load_results():
    """Load latency results from file."""
    if not os.path.exists(RESULTS_FILE):
        print(f"No results file found at: {RESULTS_FILE}")
        print("Run the latency tests first: pytest tests/test_latency.py -v -s")
        return None
    
    with open(RESULTS_FILE, 'r') as f:
        return json.load(f)


def format_ms(value):
    """Format milliseconds for display."""
    if value is None:
        return "N/A"
    return f"{value:.3f}ms"


def show_latest(results):
    """Show the most recent test run results."""
    if not results or not results.get("runs"):
        print("No results available.")
        return
    
    latest = results["runs"][-1]
    timestamp = latest["timestamp"]
    system = latest["system_info"]
    measurements = latest["measurements"]
    
    print(f"\n{'='*70}")
    print(f"LATENCY TEST RESULTS - {timestamp}")
    print(f"{'='*70}")
    print(f"Platform: {system['platform']} {system['platform_release']} ({system['machine']})")
    print(f"Python: {system['python_version']}")
    print(f"Embedded ARM: {system['is_embedded_arm']}")
    print(f"{'='*70}\n")
    
    # Group by test class
    by_class = {}
    for key, data in measurements.items():
        test_class = data["test"]
        if test_class not in by_class:
            by_class[test_class] = []
        by_class[test_class].append(data)
    
    for test_class, metrics in by_class.items():
        print(f"\n{test_class}")
        print("-" * 50)
        for m in metrics:
            p95 = format_ms(m.get('p95_ms'))
            print(f"  {m['metric']:35} {format_ms(m['mean_ms']):>10} ± {format_ms(m['std_ms']):>8}  (P95: {p95})")


def compare_runs(results, run1_idx=-2, run2_idx=-1):
    """Compare two test runs."""
    if not results or not results.get("runs"):
        print("No results available.")
        return
    
    runs = results["runs"]
    if len(runs) < 2:
        print("Need at least 2 runs to compare. Run the tests again after making changes.")
        return
    
    try:
        old = runs[run1_idx]
        new = runs[run2_idx]
    except IndexError:
        print(f"Invalid run indices. Available runs: 0 to {len(runs)-1}")
        return
    
    print(f"\n{'='*80}")
    print(f"LATENCY COMPARISON")
    print(f"{'='*80}")
    print(f"OLD: {old['timestamp']} ({old['system_info']['platform']})")
    print(f"NEW: {new['timestamp']} ({new['system_info']['platform']})")
    print(f"{'='*80}\n")
    
    # Find common metrics
    old_metrics = old["measurements"]
    new_metrics = new["measurements"]
    
    common_keys = set(old_metrics.keys()) & set(new_metrics.keys())
    
    if not common_keys:
        print("No common metrics found between runs.")
        return
    
    print(f"{'Metric':<45} {'Old':>10} {'New':>10} {'Δ':>10} {'Change':>10}")
    print("-" * 85)
    
    improvements = []
    regressions = []
    
    for key in sorted(common_keys):
        old_mean = old_metrics[key]["mean_ms"]
        new_mean = new_metrics[key]["mean_ms"]
        
        delta = new_mean - old_mean
        if old_mean > 0:
            pct_change = (delta / old_mean) * 100
        else:
            pct_change = 0
        
        # Color indicator
        if pct_change < -5:
            indicator = "✅"  # Improved
            improvements.append((key, old_mean, new_mean, pct_change))
        elif pct_change > 5:
            indicator = "❌"  # Regressed
            regressions.append((key, old_mean, new_mean, pct_change))
        else:
            indicator = "➖"  # Unchanged
        
        metric_name = key.split(":")[-1]
        print(f"{metric_name:<45} {old_mean:>8.3f}ms {new_mean:>8.3f}ms {delta:>+8.3f}ms {pct_change:>+8.1f}% {indicator}")
    
    print(f"\n{'='*80}")
    print(f"Summary: {len(improvements)} improvements, {len(regressions)} regressions")
    
    if improvements:
        print("\n✅ Top Improvements:")
        for key, old, new, pct in sorted(improvements, key=lambda x: x[3])[:5]:
            print(f"   {key.split(':')[-1]}: {old:.3f}ms → {new:.3f}ms ({pct:+.1f}%)")
    
    if regressions:
        print("\n❌ Regressions:")
        for key, old, new, pct in sorted(regressions, key=lambda x: -x[3])[:5]:
            print(f"   {key.split(':')[-1]}: {old:.3f}ms → {new:.3f}ms ({pct:+.1f}%)")


def list_runs(results):
    """List all available test runs."""
    if not results or not results.get("runs"):
        print("No results available.")
        return
    
    runs = results["runs"]
    print(f"\n{'='*70}")
    print(f"AVAILABLE TEST RUNS ({len(runs)} total)")
    print(f"{'='*70}\n")
    
    print(f"{'Index':<6} {'Timestamp':<26} {'Platform':<15} {'Metrics':<10}")
    print("-" * 60)
    
    for i, run in enumerate(runs):
        ts = run["timestamp"][:19]  # Trim microseconds
        platform = run["system_info"]["platform"]
        num_metrics = len(run["measurements"])
        print(f"{i:<6} {ts:<26} {platform:<15} {num_metrics:<10}")


def main():
    parser = argparse.ArgumentParser(description="View and compare latency test results")
    parser.add_argument("--latest", "-l", action="store_true", help="Show latest results (default)")
    parser.add_argument("--compare", "-c", action="store_true", help="Compare last two runs")
    parser.add_argument("--compare-runs", "-r", nargs=2, type=int, metavar=("OLD", "NEW"),
                        help="Compare specific runs by index")
    parser.add_argument("--list", action="store_true", help="List all available runs")
    
    args = parser.parse_args()
    
    results = load_results()
    if results is None:
        return
    
    if args.list:
        list_runs(results)
    elif args.compare:
        compare_runs(results)
    elif args.compare_runs:
        compare_runs(results, args.compare_runs[0], args.compare_runs[1])
    else:
        show_latest(results)


if __name__ == "__main__":
    main()
