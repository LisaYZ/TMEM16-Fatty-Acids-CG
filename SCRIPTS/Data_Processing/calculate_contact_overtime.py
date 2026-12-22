from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'Raw_Data'

contacts = RAW / 'contact_overtime'
aa_replicates = [np.load(contacts / f'AAD_count_REP{i}.npy') for i in (1, 2, 3)]
sta_replicates = [np.load(contacts / f'STA_count_REP{i}.npy') for i in (1, 2, 3)]

frame_interval_us = 5 / 1000
window = 250
kernel = np.ones(window) / window
frame_rate = 0.005  # microsecond per frame
replicates = [aa_replicates, sta_replicates]
averaging_time_points = [10, 20, 30, 40]
averaging_frames = [int(time_point / frame_rate) for time_point in averaging_time_points]
region_means = {}
for label, lip in zip(["AA", "SA"], replicates):
    region_means[label] = []
    for start_frame, end_frame in zip(averaging_frames[:-1], averaging_frames[1:]):
        replicate_means = [rep[start_frame:end_frame].mean() for rep in lip]
        region_means[label].append(np.mean(replicate_means))
        print(
            f"{label}: overall average from {start_frame * frame_rate:g} to "
            f"{end_frame * frame_rate:g} us: {region_means[label][-1]:.2f}"
        )

for label, replicate_counts in zip(['AA', 'SA'], replicates):
    raw_mean = np.mean(replicate_counts, axis=0)
    raw_time_us = np.arange(len(raw_mean)) * frame_interval_us

    smoothed_replicates = np.asarray(
        [np.convolve(counts, kernel, mode="valid") for counts in replicate_counts]
    )
    smoothed_mean = np.mean(smoothed_replicates, axis=0)
    smoothed_sem = np.std(smoothed_replicates, axis=0, ddof=1) / np.sqrt(
        smoothed_replicates.shape[0]
    )
    # Use the midpoint of the rolling window: i + (window - 1) / 2.
    window_center_us = (
        np.arange(len(smoothed_mean)) + (window - 1) / 2
    ) * frame_interval_us
    time = np.arange(smoothed_replicates.shape[1]) * frame_rate
    np.savez_compressed(contacts / f'{label}_contact_plot.npz',
        raw_time_us=raw_time_us, raw_mean=raw_mean, window_center_us=window_center_us,
        smoothed_mean=smoothed_mean, smoothed_sem=smoothed_sem, window=window,
        frame_interval_us=frame_interval_us, smoothed_replicates=smoothed_replicates,
        time=time, averaging_time_points=averaging_time_points, region_means=region_means[label])
