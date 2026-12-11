import h5py
import pandas as pd
import matplotlib.pyplot as plt
import logomaker
import sys
import os

# Keep text as editable vector paths/fonts in Illustrator/Inkscape rather than rasterizing
plt.rcParams["svg.fonttype"] = "none"

folder = sys.argv[1]
h5_filename = sys.argv[2]
h5_path = f"{folder}/{h5_filename}"
condition = sys.argv[3]

output_folder = f"{folder}/{condition}_modisco_results/svg_output"
os.makedirs(output_folder, exist_ok=True)

with h5py.File(h5_path, "r") as f:
    for metacluster in ["pos_patterns", "neg_patterns"]:
        if metacluster not in f:
            continue
        
        for pattern_name in f[metacluster].keys():
            # Load the CWM (shape: length x 4)
            cwm = f[metacluster][pattern_name]["contrib_scores"][:]
            df = pd.DataFrame(cwm, columns=["A", "C", "G", "T"])
            
            # Optional: Trim flanking low-information bases (matches modisco report's -t flag)
            ic = df.abs().sum(axis=1)
            active = ic > (0.1 * ic.max())
            df = df.loc[active.idxmax() : active[::-1].idxmax()].reset_index(drop=True)

            fig, ax = plt.subplots(figsize=(max(4, len(df) * 0.35), 2.2))
            logo = logomaker.Logo(
                df,
                ax=ax,
                shade_below=0.5,
                fade_below=0.5,
            )
            
            # Clean styling for publication figures
            logo.style_spines(visible=False)
            logo.style_spines(spines=["left", "bottom"], visible=True)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_ylabel("Contribution")
            ax.set_title(f"{metacluster} - {pattern_name}")
            
            fig.tight_layout()
            fig.savefig(f"{output_folder}/{condition}_{metacluster}_{pattern_name}_cwm.svg", format="svg")
            plt.close(fig)