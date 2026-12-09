#!/usr/bin/env python3
"""Reproduce the detector-cell plots from mapped HDF5."""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = {
    "full_direct": ("Direct compression", "#333333"),
    "full_em_only": ("EM only", "#1f77b4"),
    "full_hadronic_only": ("Hadronic only", "#ff7f0e"),
    "full_both": ("EM + hadronic", "#2ca02c"),
}
READOUTS = ("ECalBarrelCollection", "ECalEndcapCollection", "HCalBarrelCollection")
KEY_DTYPE = np.dtype([("event", "i8"), ("cell", "u8")])


def read_mapped(path):
    with h5py.File(path, "r") as f:
        events = np.unique(f["geometry_shift/per_event/event_id"][:])
        group = f["geometry_shift/after/cells"]
        names = group["readout_names"].asstr()[:]
        readout_ids = group["readout"][:]
        energy = group["energy"][:].astype(float)
        keys = np.empty(len(energy), dtype=KEY_DTYPE)
        keys["event"] = group["event"][:]
        keys["cell"] = group["cell"][:]
    if not events.size or not np.all(np.isin(keys["event"], events)):
        raise ValueError(f"{path}: missing event IDs")
    if not np.all(np.isfinite(energy)) or np.any(energy < 0):
        raise ValueError(f"{path}: invalid cell energies")
    by_readout = {}
    for name in READOUTS:
        mask = np.isin(readout_ids, np.flatnonzero(names == name))
        by_readout[name] = keys[mask], energy[mask]
    return events, by_readout


def bins(arrays, count=40, log=False):
    values = [a for a in arrays if a.size]
    lo = min(a.min() for a in values)
    hi = max(a.max() for a in values)
    if log:
        if lo == hi:
            lo, hi = lo / 2, hi * 2
        return np.geomspace(lo, hi, count + 1)
    if lo == hi:
        pad = max(abs(lo) * .05, .5)
        lo, hi = lo - pad, hi + pad
    return np.linspace(lo, hi, count + 1)


def plot_histograms(readout, events, datasets, outdir):
    stats = {}
    for method, data in datasets.items():
        keys, energy = data[readout]
        positive = energy > 0
        energies = energy[positive]
        i = np.searchsorted(events, keys["event"][positive])
        counts = np.bincount(i, minlength=len(events))
        totals = np.bincount(i, weights=energies, minlength=len(events))
        stats[method] = energies, counts, totals
    arrays = list(zip(*stats.values()))
    edges = [
        bins(arrays[0], 60, log=True) if any(a.size for a in arrays[0]) else None,
        bins(arrays[1]),
        bins(arrays[2]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for method, (energies, counts, totals) in stats.items():
        label, color = METHODS[method]
        style = dict(histtype="step", linewidth=1.8, color=color, label=label)
        if edges[0] is not None:
            axes[0].hist(energies, bins=edges[0],
                         weights=np.full(energies.size, 1 / len(events)), **style)
        axes[1].hist(counts, bins=edges[1], **style)
        axes[2].hist(totals, bins=edges[2], **style)
    if edges[0] is not None:
        axes[0].set(xscale="log", yscale="log")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(.5, .5, "No positive cell energies", ha="center",
                     transform=axes[0].transAxes)
        axes[1].legend(fontsize=8)
    axes[0].set(title="Cell-energy spectrum", xlabel="Summed cell energy [input units]",
                ylabel="Cells / event / bin")
    axes[1].set(title="Hit-cell multiplicity", xlabel="Number of cells with E > 0",
                ylabel="Events / bin")
    axes[2].set(title="Total mapped energy", xlabel="Mapped energy per event [input units]",
                ylabel="Events / bin")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle(f"{readout} — {len(events)} events")
    save_figure(fig, outdir / f"{readout}_cell_comparison.png")


def compare(events, original, processed):
    ref_keys, ref_energy = original
    test_keys, test_energy = processed
    # The union aligns both showers by (event, cell). Missing cells have zero energy.
    keys, inverse = np.unique(np.concatenate((ref_keys, test_keys)), return_inverse=True)
    split = len(ref_keys)
    ref = np.bincount(inverse[:split], weights=ref_energy, minlength=len(keys))
    test = np.bincount(inverse[split:], weights=test_energy, minlength=len(keys))
    i = np.searchsorted(events, keys["event"])
    ref_total = np.bincount(i, weights=ref, minlength=len(events))
    test_total = np.bincount(i, weights=test, minlength=len(events))
    diff = np.bincount(i, weights=np.abs(test - ref), minlength=len(events))
    score = np.full(len(events), np.nan)
    np.divide(diff, ref_total, out=score, where=ref_total > 0)
    return ref_total, test_total, diff, score


def save_figure(fig, output):
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Saved: {output}")


def plot_cdf(events, original, datasets, outdir):
    tag = "original_100GeV_10ns"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True,
                             constrained_layout=True)
    for ax, readout in zip(axes, ("HCalBarrelCollection", "ECalBarrelCollection")):
        csv_path = outdir / f"{readout}_vs_{tag}.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["method", "event_id", "reference_energy", "test_energy",
                             "sum_abs_cell_energy_diff", "normalized_cell_diff"])
            for method, data in datasets.items():
                ref, test, diff, score = compare(events, original[readout], data[readout])
                writer.writerows((method, *row) for row in zip(events, ref, test, diff, score))
                values = np.sort(100 * score[np.isfinite(score)])
                if not values.size:
                    continue
                cumulative = 100 * np.arange(1, values.size + 1) / values.size
                median, p95 = np.percentile(values, [50, 95])
                label, color = METHODS[method]
                ax.step(np.r_[0, values], np.r_[0, cumulative], where="post", color=color,
                        label=f"{label} (median {median:.1f}%, p95 {p95:.1f}%)")
                print(f"{readout} | {label}: median {median:.2f}%, p95 {p95:.2f}% "
                      f"({values.size}/{events.size} events)")
        print(f"Saved: {csv_path}")
        ax.set(title=readout.removesuffix("Collection"), ylim=(0, 101),
               xlabel="Normalized cell-energy difference [%]")
        ax.set_xlim(left=0)
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend(fontsize=8, loc="lower right")
        else:
            ax.text(.5, .5, "No events with positive reference energy", ha="center",
                    transform=ax.transAxes)
    axes[0].set_ylabel("Events at or below this difference [%]")
    fig.suptitle("CLD 100 GeV, 10 ns | Relative to uncompressed reference")
    save_figure(fig, outdir / f"cell_energy_diff_vs_{tag}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapped-dir", type=Path, default=Path("mapped_geometry"))
    parser.add_argument("--outdir", type=Path, default=Path("plots_mapped_cells"))
    args = parser.parse_args()
    events, original = read_mapped(args.mapped_dir / "original_100GeV_10ns_mapped.h5")
    datasets = {}
    for method in METHODS:
        test_events, data = read_mapped(args.mapped_dir / f"{method}_mapped.h5")
        if not np.array_equal(events, test_events):
            raise SystemExit(f"{method}: event IDs differ from the uncompressed reference")
        datasets[method] = data
    args.outdir.mkdir(parents=True, exist_ok=True)
    for readout in READOUTS:
        plot_histograms(readout, events, datasets, args.outdir)
    plot_cdf(events, original, datasets, args.outdir)


if __name__ == "__main__":
    main()
