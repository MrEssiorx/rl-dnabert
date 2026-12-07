"""Widths of the source peak calls and their geometric relation to RLBase consensus.

Run from repo/ after placing the RLBase-data samplesForConsensus.tsv and its
247 S9.6/dRNH broadPeak files in data/individual_peaks/. Source URLs are
https://rlbase-data.s3.amazonaws.com/peaks/{experiment}_hg38.broadPeak .
The source files are private local inputs; artifacts/ holds derived summaries.
"""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd

    from rloops_llm_research.data.sources import CONSENSUS_MANIFEST, RLBASE_PEAKS
    from rloops_llm_research.files import sha256
    from rloops_llm_research.intervals import CANONICAL_CHROMOSOMES, overlap_bounds, overlap_bp, read_bed

    root = CONSENSUS_MANIFEST.parent
    manifest = pd.read_csv(CONSENSUS_MANIFEST, sep="\t")
    manifest = manifest[manifest.ip_type.isin(["S9.6", "dRNH"])].copy()
    assert len(manifest) == 247 and manifest.experiment.is_unique
    assert manifest.groupby("ip_type").size().to_dict() == {"S9.6": 191, "dRNH": 56}

    def summary(widths):
        q = np.quantile(widths, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
        return dict(n=len(widths), q25=q[0], median=q[1], q75=q[2], q90=q[3],
                    q95=q[4], q99=q[5], pct_ge_2500=100*np.mean(widths >= 2500),
                    pct_ge_5000=100*np.mean(widths >= 5000))

    return (
        CANONICAL_CHROMOSOMES, RLBASE_PEAKS, manifest, mo, np, overlap_bounds,
        overlap_bp, pd, read_bed, root, sha256, summary,
    )


@app.cell
def _(CANONICAL_CHROMOSOMES, RLBASE_PEAKS, read_bed, summary):
    consensus = {}
    consensus_summary = []
    for cons_mode, path in RLBASE_PEAKS.items():
        raw = read_bed(path, chromosomes=CANONICAL_CHROMOSOMES)
        raw = raw.sort_values(["chrom", "start"])
        raw["width"] = raw.end - raw.start
        assert (raw.width > 0).all()
        consensus[cons_mode] = raw.reset_index(drop=True)
        consensus_summary.append(dict(ip_type=cons_mode, **summary(raw.width.to_numpy())))
    return consensus, consensus_summary


@app.cell
def _(CANONICAL_CHROMOSOMES, np, pd, root, sha256, summary):
    def read_source_sample(sample):
        path = root / f"{sample.experiment}_hg38.broadPeak"
        peaks = pd.read_csv(
            path, sep="\t", header=None, usecols=[0, 1, 2, 8],
            names=["chrom", "start", "end", "qscore"],
        )
        q_filtered = peaks.qscore > 1.3
        n_all_q = int(q_filtered.sum())
        peaks = peaks[q_filtered & peaks.chrom.isin(CANONICAL_CHROMOSOMES)].copy()
        peaks["width"] = peaks.end - peaks.start
        if peaks.empty or (peaks.width <= 0).any():
            raise ValueError(f"No valid canonical peaks or invalid width: {path}")
        widths = peaks.width.to_numpy(dtype=np.int32)
        audit = dict(
            experiment=sample.experiment, study=sample.study, PMID=sample.PMID,
            mode=sample.mode, ip_type=sample.ip_type, manifest_numPeaks=sample.numPeaks,
            s3_numPeaks=n_all_q, matches_manifest=n_all_q == sample.numPeaks,
            sha256=sha256(path), **summary(widths),
        )
        return peaks, widths, audit

    return (read_source_sample,)


@app.cell
def _(np, overlap_bounds, overlap_bp):
    def strongest_source_hits(source, consensus_peaks, experiment):
        """One strongest source interval for each intersected consensus peak."""
        for chrom, group in source.groupby("chrom", sort=False):
            local = consensus_peaks[consensus_peaks.chrom == chrom]
            if local.empty:
                continue
            intervals = group.sort_values("start")[["start", "end"]].to_numpy(dtype=np.int64)
            starts, ends = intervals.T
            if np.any(starts[1:] < ends[:-1]):
                raise ValueError(f"Overlapping source broadPeaks: {experiment}, {chrom}")
            local_starts = local.start.to_numpy(dtype=np.int64)
            local_ends = local.end.to_numpy(dtype=np.int64)
            left, right = overlap_bounds(starts, ends, local_starts, local_ends)
            local_idx = local.index.to_numpy()
            for row in np.flatnonzero(right > left):
                start, end = int(local_starts[row]), int(local_ends[row])
                candidates = slice(left[row], right[row])
                bp = overlap_bp(start, end, starts[candidates], ends[candidates])
                best = int(np.argmax(bp))
                source_index = left[row] + best
                key = (experiment, chrom, int(starts[source_index]), int(ends[source_index]))
                yield local_idx[row], bp[best] / (end - start), end - start, key

    return (strongest_source_hits,)


@app.cell
def _(consensus, manifest, np, pd, read_source_sample, strongest_source_hits, summary):
    # Source files matching the archived manifest are used for attribution.
    # Each complete broadPeak set is an upper bound on the original random
    # 5000-peak subsample. Mismatched files remain in the audit, not here.
    max_fraction = {source_mode: np.zeros(len(source_table), dtype=np.float32)
                    for source_mode, source_table in consensus.items()}
    n_supporting_samples = {source_mode: np.zeros(len(source_table), dtype=np.uint16)
                            for source_mode, source_table in consensus.items()}
    n_source_ge95 = {source_mode: np.zeros(len(source_table), dtype=np.uint16)
                     for source_mode, source_table in consensus.items()}
    n_source_ge80 = {source_mode: np.zeros(len(source_table), dtype=np.uint16)
                     for source_mode, source_table in consensus.items()}
    expected_selected_ge95 = {source_mode: np.zeros(len(source_table), dtype=np.float32)
                              for source_mode, source_table in consensus.items()}
    expected_selected_ge80 = {source_mode: np.zeros(len(source_table), dtype=np.float32)
                              for source_mode, source_table in consensus.items()}
    mode_carriers = {(row.ip_type, row.mode): np.zeros(len(consensus[row.ip_type]), dtype=np.uint16)
                     for row in manifest[["ip_type", "mode"]].drop_duplicates().itertuples()}
    unique_covering_peaks = {(cover_threshold, row.ip_type, row.mode): set()
                            for cover_threshold in (0, 2500, 5000)
                            for row in manifest[["ip_type", "mode"]].drop_duplicates().itertuples()}
    per_sample = []
    pooled = {"S9.6": [], "dRNH": []}
    for rec in manifest.itertuples():
        peaks, widths, audit = read_source_sample(rec)
        per_sample.append(audit)
        if not audit["matches_manifest"]:
            continue
        pooled[rec.ip_type].append(widths)
        selection_probability = 5000 / audit["s3_numPeaks"]
        for idx, fraction, width, key in strongest_source_hits(peaks, consensus[rec.ip_type], rec.experiment):
            max_fraction[rec.ip_type][idx] = max(max_fraction[rec.ip_type][idx], fraction)
            n_supporting_samples[rec.ip_type][idx] += 1
            if fraction >= 0.8:
                n_source_ge80[rec.ip_type][idx] += 1
                expected_selected_ge80[rec.ip_type][idx] += selection_probability
            if fraction >= 0.95:
                n_source_ge95[rec.ip_type][idx] += 1
                expected_selected_ge95[rec.ip_type][idx] += selection_probability
                mode_carriers[(rec.ip_type, rec.mode)][idx] += 1
                if fraction > 0.95:
                    for cover_threshold in (0, 2500, 5000):
                        if width > cover_threshold:
                            unique_covering_peaks[(cover_threshold, rec.ip_type, rec.mode)].add(key)

    sample_table = pd.DataFrame(per_sample)
    pooled_widths = {pooled_mode: np.concatenate(arrays) for pooled_mode, arrays in pooled.items()}
    pooled_summary = pd.DataFrame(dict(ip_type=pooled_mode, n_samples=len(pooled[pooled_mode]),
                                       **summary(pooled_widths[pooled_mode]))
                                  for pooled_mode in pooled_widths)
    return expected_selected_ge80, expected_selected_ge95, max_fraction, mode_carriers, n_source_ge80, n_source_ge95, n_supporting_samples, pooled_summary, pooled_widths, sample_table, unique_covering_peaks


@app.cell
def _(consensus, np, pooled_widths):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for column, plot_mode in enumerate(("S9.6", "dRNH")):
        for row, (label, values) in enumerate((
            ("Отдельные эксперименты", pooled_widths[plot_mode]),
            ("Консенсус", consensus[plot_mode].width.to_numpy()),
        )):
            sizes, counts = np.unique(values, return_counts=True)
            axes[row, column].step(sizes, np.cumsum(counts) / counts.sum(), where="post", linewidth=2)
            axes[row, column].set_title(f"{plot_mode}: {label} (n={len(values):,})")
            axes[row, column].grid(alpha=0.25)
            axes[row, column].set_xscale("log")
    for axis in axes[:, 0]:
        axis.set_ylabel("Доля пиков с длиной ≤ x")
    for axis in axes[1, :]:
        axis.set_xlabel("Длина пика, bp (логарифмическая шкала)")
    fig.suptitle("ECDF длин исходных и консенсусных пиков")
    fig.tight_layout()
    fig
    return


@app.cell
def _(
    consensus, expected_selected_ge80, expected_selected_ge95, max_fraction,
    n_source_ge80, n_source_ge95, n_supporting_samples, pd,
):
    out = []
    for attrib_mode, attrib_table in consensus.items():
        attrib_frame = attrib_table.copy()
        attrib_frame.insert(0, "ip_type", attrib_mode)
        attrib_frame["max_source_overlap_fraction"] = max_fraction[attrib_mode]
        attrib_frame["n_source_samples_overlapping"] = n_supporting_samples[attrib_mode]
        attrib_frame["n_source_samples_covering_80pct"] = n_source_ge80[attrib_mode]
        attrib_frame["expected_selected_samples_covering_80pct"] = expected_selected_ge80[attrib_mode]
        attrib_frame["n_source_samples_covering_95pct"] = n_source_ge95[attrib_mode]
        attrib_frame["expected_selected_samples_covering_95pct"] = expected_selected_ge95[attrib_mode]
        out.append(attrib_frame)
    attribution = pd.concat(out, ignore_index=True)
    return (attribution,)


@app.cell
def _(attribution, pd):
    by_mode = []
    for (attrib_group_mode, width_group), subset in attribution.groupby(
        ["ip_type", pd.cut(attribution.width, [0, 2500, 5000, 10000, float("inf")],
                           labels=["<2.5kb", "2.5-5kb", "5-10kb", ">=10kb"])], observed=True
    ):
        by_mode.append(dict(ip_type=attrib_group_mode, width_group=str(width_group), n=len(subset),
                            median_max_fraction=subset.max_source_overlap_fraction.median(),
                            pct_source_ge_80=100*(subset.max_source_overlap_fraction >= 0.8).mean(),
                            pct_source_ge_95=100*(subset.max_source_overlap_fraction >= 0.95).mean(),
                            median_n_samples=subset.n_source_samples_overlapping.median(),
                            median_n_cover80=subset.n_source_samples_covering_80pct.median(),
                            median_expected_selected_cover80=subset.expected_selected_samples_covering_80pct.median(),
                            median_n_cover95=subset.n_source_samples_covering_95pct.median(),
                            median_expected_selected_cover95=subset.expected_selected_samples_covering_95pct.median()))
    by_mode = pd.DataFrame(by_mode)
    return (by_mode,)


@app.cell
def _(attribution, consensus, mode_carriers, pd, unique_covering_peaks):
    carrier_summary = []
    for (carrier_group, carrier_mode), carrier_counts in mode_carriers.items():
        long_mask = consensus[carrier_group].width.to_numpy() >= 5000
        long_counts = carrier_counts[long_mask]
        carrier_summary.append(dict(ip_type=carrier_group, mode=carrier_mode,
                                    n_long_consensus=len(long_counts),
                                    pct_with_carrier=100*(long_counts > 0).mean(),
                                    median_n_carriers=float(pd.Series(long_counts).median()),
                                    mean_n_carriers=float(long_counts.mean())))
    carrier_summary = pd.DataFrame(carrier_summary)
    long_summary = []
    for bound_group, threshold, missing_samples in [("S9.6", 28, 5), ("dRNH", 8, 1)]:
        long_peaks = attribution[(attribution.ip_type == bound_group) & (attribution.width >= 5000)]
        for coverage in [80, 95]:
            carriers = long_peaks[f"n_source_samples_covering_{coverage}pct"]
            expected = long_peaks[f"expected_selected_samples_covering_{coverage}pct"]
            long_summary.append(dict(ip_type=bound_group, coverage_pct=coverage, n=len(long_peaks),
                                     threshold=threshold, n_missing_samples=missing_samples,
                                     pct_with_carrier=100*(carriers > 0).mean(),
                                     median_n_carriers=carriers.median(),
                                     median_expected_selected=expected.median(),
                                     pct_upper_bound_below_threshold=100*((carriers + missing_samples) < threshold).mean()))
    long_summary = pd.DataFrame(long_summary)
    covering_modes = pd.DataFrame(
        [(width_cutoff, cover_group, cover_mode, len(peak_set))
         for (width_cutoff, cover_group, cover_mode), peak_set in unique_covering_peaks.items()],
        columns=["consensus_width_gt_bp", "ip_type", "mode", "n_unique_covering_peaks"])
    covering_modes["pct_within_ip_type"] = (
        100 * covering_modes.n_unique_covering_peaks /
        covering_modes.groupby(["consensus_width_gt_bp", "ip_type"]).n_unique_covering_peaks.transform("sum"))
    covering_modes["pct_combined"] = (
        100 * covering_modes.n_unique_covering_peaks /
        covering_modes.groupby("consensus_width_gt_bp").n_unique_covering_peaks.transform("sum"))
    covering_modes = covering_modes.sort_values(["consensus_width_gt_bp", "ip_type", "n_unique_covering_peaks"],
                                                 ascending=[True, True, False])
    return carrier_summary, covering_modes, long_summary


@app.cell
def _(attribution, by_mode, carrier_summary, covering_modes, long_summary, pooled_summary, sample_table):
    sample_table.to_csv("artifacts/source_peak_widths_by_sample.tsv", sep="\t", index=False)
    sample_table.loc[~sample_table.matches_manifest,
                     ["experiment", "study", "mode", "ip_type", "manifest_numPeaks", "s3_numPeaks", "sha256"]].to_csv(
                         "artifacts/source_peak_mismatches.tsv", sep="\t", index=False)
    pooled_summary.to_csv("artifacts/source_peak_widths_pooled.tsv", sep="\t", index=False)
    attribution.rename(columns={"chrom": "chr"}).to_csv(
        "artifacts/consensus_source_overlap.tsv", sep="\t", index=False,
    )
    by_mode.to_csv("artifacts/consensus_source_overlap_summary.tsv", sep="\t", index=False)
    carrier_summary.to_csv("artifacts/long_consensus_carrier_modes.tsv", sep="\t", index=False)
    long_summary.to_csv("artifacts/long_consensus_support_bounds.tsv", sep="\t", index=False)
    covering_modes.to_csv("artifacts/covering_source_peaks_by_mode.tsv", sep="\t", index=False)
    return


@app.cell
def _(consensus_summary, mo, pd, pooled_summary, sample_table):
    _mismatches = sample_table.loc[
        ~sample_table.matches_manifest, ["experiment", "mode", "manifest_numPeaks", "s3_numPeaks"],
    ]
    _sample_medians = (
        sample_table[sample_table.matches_manifest].groupby("mode")
        .median(numeric_only=True)[["median", "q90"]].reset_index()
    )
    mo.vstack([
        mo.md("## Ширины консенсусных и исходных пиков"),
        mo.ui.table(pd.DataFrame(consensus_summary), selection=None),
        mo.ui.table(pooled_summary, selection=None),
        mo.md("### Медианы по способу измерения"),
        mo.ui.table(_sample_medians, selection=None),
        mo.md("### Несовпадения с манифестом RLBase"),
        mo.ui.table(_mismatches, selection=None),
    ])
    return


@app.cell
def _(by_mode, carrier_summary, covering_modes, long_summary, mo):
    mo.vstack([
        mo.md("## Поддержка консенсуса отдельными экспериментами"),
        mo.ui.table(by_mode, selection=None),
        mo.md("### Поддержка длинных пиков"),
        mo.ui.table(carrier_summary, selection=None),
        mo.ui.table(long_summary, selection=None),
        mo.md("### Исходные пики, покрывающие более 95% консенсусного пика"),
        mo.ui.table(covering_modes, selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
