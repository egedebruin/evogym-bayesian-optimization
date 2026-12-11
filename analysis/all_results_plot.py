import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
import plot
from multiprocessing import Pool, cpu_count

# Style configuration similar to baseline_plot.py
def set_style():
    sns.set_theme(style="whitegrid")
    rcParams.update({
        "font.family": "serif",
        "font.serif": ["Georgia"],
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.linewidth": 1.2,
        "lines.linewidth": 2.2
    })

def downsample_mean(x, w):
    x = np.asarray(x)
    if w <= 1:
        return x
    return np.array([
        np.mean(x[i:i + w]) for i in range(0, len(x), w)
    ])

def get_all_result_folders(root_dir):
    result_folders = []
    for root, dirs, files in os.walk(root_dir):
        if "individuals.txt" in files and "populations.txt" in files:
            result_folders.append(root)
    return result_folders

def group_folders(folders):
    groups = {}
    # Pattern to match _repetition-N at the end of the folder name
    pattern = re.compile(r"(.*)_repetition-\d+$")
    
    for folder in folders:
        match = pattern.match(folder)
        if match:
            group_name = match.group(1)
            if group_name not in groups:
                groups[group_name] = []
            groups[group_name].append(folder)
        else:
            # If no repetition pattern, treat as its own group
            if folder not in groups:
                groups[folder] = []
            groups[folder].append(folder)
    return groups

def process_folder(folder):
    """Worker function to load data from a single folder."""
    print(folder, flush=True)
    data = plot.get_data(folder)
    if data is not None:
        mean_vals = np.nanmean(data, axis=1)
        return folder, mean_vals
    return folder, None

def main():
    set_style()
    results_dir = "results"
    
    # Get all top-level folders in results
    top_level_folders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))]
    
    if not top_level_folders:
        print(f"No folders found in {results_dir}")
        return

    for top_folder in top_level_folders:
        current_results_dir = os.path.join(results_dir, top_folder)
        print(f"Processing top-level folder: {current_results_dir}")
        
        all_folders = get_all_result_folders(current_results_dir)
        
        if not all_folders:
            print(f"No result folders found in {current_results_dir}")
            continue

        grouped_data = group_folders(all_folders)
        
        # Flatten folders for parallel processing
        all_folders_to_process = []
        for folders in grouped_data.values():
            all_folders_to_process.extend(folders)
        
        print(f"Loading data from {len(all_folders_to_process)} folders using 5 processes...")
        
        # Use 5 processes as requested by user
        num_processes = min(5, cpu_count())
        
        folder_to_curve = {}
        with Pool(processes=num_processes) as pool:
            results = pool.map(process_folder, all_folders_to_process)
            for folder, curve in results:
                if curve is not None:
                    folder_to_curve[folder] = curve

        if not folder_to_curve:
            print(f"No data loaded for {current_results_dir}")
            continue

        plt.figure(figsize=(20, 8))
        
        # Sort group names for consistent legend
        for group_name in sorted(grouped_data.keys()):
            folders = grouped_data[group_name]
            curves = []
            max_gens = 0
            
            for folder in folders:
                if folder in folder_to_curve:
                    curve = folder_to_curve[folder]
                    curves.append(curve)
                    max_gens = max(max_gens, len(curve))
            
            if not curves:
                continue
                
            # Pad curves to max_gens with NaNs if they are shorter
            padded_curves = []
            for c in curves:
                if len(c) < max_gens:
                    padded = np.full(max_gens, np.nan)
                    padded[:len(c)] = c
                    padded_curves.append(padded)
                else:
                    padded_curves.append(c)
            
            curves_array = np.array(padded_curves)
            
            # Calculate statistics
            mean_vals = np.nanmedian(curves_array, axis=0)
            q25 = np.nanpercentile(curves_array, 25, axis=0)
            q75 = np.nanpercentile(curves_array, 75, axis=0)
            
            # Assuming constants from baseline_plot.py for x-axis scaling
            pop_size = 100
            evals_per_gen = 50
            x_vals = np.arange(1, max_gens + 1) * evals_per_gen * pop_size
            
            # Include first folder name (subfolder of results) in the label
            # group_name is like 'results/journal/some_experiment'
            parts = os.path.normpath(group_name).split(os.sep)
            
            # Try to find 'results' in parts and take everything after it
            try:
                results_idx = parts.index("results")
                label = "/".join(parts[results_idx + 1:])
            except ValueError:
                label = os.path.basename(group_name)
            
            line, = plt.plot(x_vals, mean_vals, label=label)
            plt.fill_between(x_vals, q25, q75, color=line.get_color(), alpha=0.1)

        plt.xlabel("Evaluations")
        plt.ylabel("Fitness")
        plt.title(f"Performance over Generations - {top_folder} (Averaged over Repetitions)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        plt.tight_layout()
        
        output_path = f"analysis/all_results_plot_{top_folder}.png"
        plt.savefig(output_path)
        print(f"Plot saved to {output_path}")
        plt.close() # Close to free memory and avoid overlapping plots

if __name__ == "__main__":
    main()
