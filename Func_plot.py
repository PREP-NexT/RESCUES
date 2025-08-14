
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

def cal_amFa(tot, dir):
    mask_both_zero = (tot == 0) & (dir == 0)
    mask_only_totLossNonZero = (tot != 0) & (dir == 0)
    
    amFa = np.where(mask_both_zero, 0, np.where(mask_only_totLossNonZero, tot, tot / dir))
    
    result = pd.DataFrame(amFa, index=tot.index, columns=tot.columns)
    
    return result


def cal_data(df, prefix, suffix):
    columns = df.columns[df.columns.str.startswith(prefix) & df.columns.str.endswith(suffix)]
    subset = df[columns]
    
    mean_values = np.mean(subset, axis=1)
    std_errors = np.std(subset, axis=1) / np.sqrt(subset.shape[1])
    
    return mean_values, std_errors

# plot line figure
def plot_line(ax, index, data_m, data_se, cmin, cmax, label, color, linestyle='-', fill_alpha=0.2):
    ax.plot(index, data_m, label=label, color=color, linewidth=2, linestyle=linestyle)
    ax.fill_between(index, data_m - 1.96 * data_se, data_m + 1.96 * data_se, alpha=fill_alpha, color=color, lw=0.6)
    ax.set_ylim(cmin, cmax)

    # def format_y_ticks(value, _):
    #     return f"{int(value):,}"

    # # Set y-axis tick formatter
    # ax.yaxis.set_major_formatter(FuncFormatter(format_y_ticks))
    # ax.yaxis.set_major_locator(MultipleLocator(1))
        # ax.set_yticklabels([])
    # ax.grid(axis='y', linestyle='--', linewidth=0.5)
    # Function to format y-axis ticks as integers



def plot_bubble(ax, index, data_m, amin, amax, label, color, marker='o', markersize=8, linestyle='-'):
    ax_secondary = ax.twinx()
    ax_secondary.scatter(index, data_m, label=label, marker=marker, s=markersize**2, facecolors='white', edgecolors=color, linestyle=linestyle)
    ax_secondary.set_ylim(amin, amax)
    # ax_secondary.set_yticklabels([])

