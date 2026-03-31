import os
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

def get_filtered_run_data(root_dir, tags, selected_runs=None, keyword=None):
    """
    Finds event files and filters them by specific names or keywords.
    """
    all_runs = {}
    
    for root, dirs, files in os.walk(root_dir):
        if any(f.startswith('events.out.tfevents') for f in files):
            run_name = os.path.relpath(root, root_dir)
            
            # --- FILTER LOGIC ---
            # 1. If specific runs are named, only take those
            if selected_runs and not any(sel in run_name for sel in selected_runs):
                continue
            
            # 2. If no specific runs, but a keyword is provided, filter by keyword
            if not selected_runs and keyword and keyword not in run_name:
                continue
            
            print(f"Loading: {run_name}...")
            
            ea = event_accumulator.EventAccumulator(root, size_guidance={event_accumulator.SCALARS: 0})
            ea.Reload()
            
            run_data = {}
            for tag in tags:
                if tag in ea.Tags()['scalars']:
                    events = ea.Scalars(tag)
                    run_data[tag] = pd.DataFrame([(e.step, e.value) for e in events], 
                                                 columns=['step', 'value'])
            
            if run_data:
                all_runs[run_name] = run_data
                
    return all_runs

# --- Configuration ---
ROOT_LOG_DIR = './tensor_logs' 

# 1. OPTION A: Specify exact folder fragments you want (e.g., specific timestamps or sub-folders)
# Set to [] if you want to use the keyword filter instead.
SELECTED_RUNS = ["nmpc_training_2026.02.13_21:12:14", "nmpc_training_2026.02.14_20:26:03"] ## Best ones so far: "nmpc_2026.02.14_22:36:45", "nmpc_training_2026.02.13_21:12:14"

# 2. OPTION B: Filter by keyword (only used if SELECTED_RUNS is empty)
KEYWORD_FILTER = "transf_normOut" 

# Metrics to extract
''' 
    "Loss/Train", "Loss/Validation", "Loss/Val_OutState", "Loss/Val_Thrust",
    "Cstm_Loss/Unweighted", "Cstm_Loss/Rates_Only", "Cstm_Loss/Thrust_Only"
'''
COMPARISON_METRICS = ["Loss/Val_OutState", "Cstm_Loss/Rates_Only"]
SMOOTHING = 0.0
HIGHLIGHT_UNWEIGHTED = False #Allows to show unweighted validation loss as the main validation loss metric
SINGLE_RUN_TRAIN_VS_VAL = False #Allows plot the train and validation loss into 1 graph

if __name__ == "__main__":
    data = get_filtered_run_data(ROOT_LOG_DIR, COMPARISON_METRICS, SELECTED_RUNS, KEYWORD_FILTER)
    
    if not data:
        print("No matches found.")
    elif SINGLE_RUN_TRAIN_VS_VAL:
        # --- MODE: SINGLE RUN TRAIN VS VALIDATION ---
        run_name = list(data.keys())[0] # Take the first run found
        display_name = " / ".join(run_name.split(os.sep)[-2:])
        metrics = data[run_name]
        
        plt.figure(figsize=(10, 6))
        
        # Plot Train (Standard Blue)
        if "Loss/Train" in metrics:
            df = metrics["Loss/Train"]
            smoothed = df['value'].ewm(alpha=1-SMOOTHING).mean()
            color = 'tab:blue' # Standard matplotlib "first" color
            plt.plot(df['step'], smoothed, label="Training Loss", color=color, linewidth=2)
            plt.plot(df['step'], df['value'], alpha=0.15, color=color)

        # Plot Validation (Standard Orange)
        if "Loss/Validation" in metrics:
            df = metrics["Loss/Validation"]
            smoothed = df['value'].ewm(alpha=1-SMOOTHING).mean()
            color = 'tab:orange' # Standard matplotlib "second" color
            plt.plot(df['step'], smoothed, label="Validation Loss", color=color, linewidth=2)
            plt.plot(df['step'], df['value'], alpha=0.15, color=color)

        plt.title(f"Train vs Validation: {display_name}")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.show()
    else:
        # Prepare plot list
        plot_metrics = [m for m in COMPARISON_METRICS]
        if HIGHLIGHT_UNWEIGHTED:
            if "Loss/Validation" in plot_metrics: plot_metrics.remove("Loss/Validation")
            if "Cstm_Loss/Unweighted" in plot_metrics: plot_metrics.remove("Cstm_Loss/Unweighted")
            plot_metrics.insert(0, "Combined_Loss")

        fig, axes = plt.subplots(len(plot_metrics), 1, figsize=(12, 5 * len(plot_metrics)))
        if len(plot_metrics) == 1: axes = [axes]

        for i, metric in enumerate(plot_metrics):
            ax = axes[i]
            
            for run_name, metrics_dict in data.items():
                display_name = " / ".join(run_name.split(os.sep)[-2:])
                
                if HIGHLIGHT_UNWEIGHTED and metric == "Combined_Loss":
                    # 1. Plot Unweighted (Main) first to establish the color
                    if "Cstm_Loss/Unweighted" in metrics_dict:
                        df_unw = metrics_dict["Cstm_Loss/Unweighted"]
                        smoothed_unw = df_unw['value'].ewm(alpha=1-SMOOTHING).mean()
                        
                        # We grab the color assigned by matplotlib automatically
                        line, = ax.plot(df_unw['step'], smoothed_unw, 
                                        label=f"{display_name} (Unweighted)", 
                                        linewidth=2.5)
                        current_color = line.get_color() # Save the color!
                        
                        # Plot raw data with the same color, very faded
                        ax.plot(df_unw['step'], df_unw['value'], alpha=0.1, color=current_color)

                        # 2. Plot Weighted (Ghost) using the SAME color
                        if "Loss/Validation" in metrics_dict:
                            df_val = metrics_dict["Loss/Validation"]
                            smoothed_val = df_val['value'].ewm(alpha=1-SMOOTHING).mean()
                            
                            ax.plot(df_val['step'], smoothed_val, 
                                    linestyle='--', 
                                    alpha=0.5,
                                    color=current_color, 
                                    label=f"{display_name} (Weighted)")
                    
                    ax.set_title("Validation: Unweighted (Solid) vs Weighted (Dashed)", fontweight='bold')

                elif metric in metrics_dict:
                    # Standard plotting for other metrics
                    df = metrics_dict[metric]
                    smoothed = df['value'].ewm(alpha=1-SMOOTHING).mean()
                    line, = ax.plot(df['step'], smoothed, label=display_name, linewidth=2)
                    ax.plot(df['step'], df['value'], alpha=0.15, color=line.get_color())
                    ax.set_title(f"Comparison: {metric}", fontweight='bold')

            ax.set_xlabel("Epochs")
            ax.set_ylabel("Value")
            ax.legend(loc='upper right', fontsize='x-small', ncol=2) # ncol=2 helps keep legend compact
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelbottom=True)

        plt.tight_layout()
        plt.show()