import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import expon
import matplotlib.patheffects as path_effects
from enzyme.colors import cmap

go_unit = 200
ms_to_s = 1/1000
lambda_inv = 10 * go_unit * ms_to_s
resolution = 100

x = np.linspace(0, 50, 500) * go_unit * ms_to_s
pdf = expon.pdf(x, scale=lambda_inv)

example_trials = [1, 3]
example_pdfs = expon.pdf(example_trials, scale=lambda_inv)

n_trials_per_context = 20
n_contexts = 4
total_trials = n_trials_per_context * n_contexts

# Use cmap from enzyme instead of plt.cm.cool
rand_ctxs = np.random.rand(n_contexts)
rand_ctxs -= rand_ctxs.min()
rand_ctxs /= rand_ctxs.max()
rand_ctxs /= 2 
rand_ctxs += .3

colors = cmap(rand_ctxs)
colors_repeated = np.repeat(colors, n_trials_per_context, 0)

trial_durations = np.random.exponential(scale=lambda_inv, size=total_trials)

# Randomize the order of contexts
context_order = np.random.permutation(n_contexts)
rand_ctxs_shuffled = rand_ctxs[context_order]
colors_shuffled = colors[context_order]
colors_repeated_shuffled = np.repeat(colors_shuffled, n_trials_per_context, 0)

# Create figure with 2 rows, 1 column
fig, axs = plt.subplots(2, 1, figsize=(4, 4), layout='constrained', sharex=True, height_ratios=[1, 0.4])

# Panel D: Raster flipped vertical with θ annotations
ax = axs[0]
x_offset = np.arange(total_trials)
for i in range(total_trials):
    ax.bar(x_offset[i], trial_durations[i], width=1, color=colors_repeated_shuffled[i])


ax.set_ylabel('trial length (s)')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add white rectangle patch behind inset to make it float
from matplotlib.patches import Rectangle
white_patch = Rectangle((0.55, 0.55), 0.43, 0.43, transform=ax.transAxes, 
                       facecolor='white', edgecolor='none', zorder=5)
ax.add_patch(white_patch)

# Add small inset showing exponential distribution
inset_ax = ax.inset_axes([0.6, 0.6, 0.35, 0.35])  # [x, y, width, height] in axes coordinates
inset_ax.set_zorder(10)  # Make sure inset appears above the white patch
inset_ax.plot(x, pdf, 'k-', lw=1.5)
inset_ax.fill_between(x, pdf, color='lightcyan', alpha=0.7)
inset_ax.set_xlim([0, 8])
inset_ax.set_ylim([0, 0.5])
# inset_ax.set_xlabel('time (s)', fontsize=8)
# inset_ax.set_ylabel('density', fontsize=8)
inset_ax.tick_params(labelsize=6)
inset_ax.spines['top'].set_visible(False)
inset_ax.spines['right'].set_visible(False)
# Add sampling annotation in top right corner
inset_ax.text(0.95, 0.95, r'$\sim \mathrm{Exp}(\lambda)$', transform=inset_ax.transAxes, 
              fontsize=9, ha='right', va='top')
# Remove tick labels from top panel
inset_ax.set_xticklabels([])
inset_ax.set_yticklabels([])

# New panel: Theta as horizontal lines
ax_theta = axs[1]
for ctx in range(n_contexts):
    start = ctx * n_trials_per_context
    end = start + n_trials_per_context
    # Draw horizontal line for this context's theta value
    ax_theta.hlines(rand_ctxs_shuffled[ctx], start, end-1, colors=colors_shuffled[ctx], linewidth=4)

ax_theta.set_xlim([0, total_trials])
ax_theta.set_ylim([0, 1])
ax_theta.set_xlabel('trials')
ax_theta.set_ylabel(r'$\theta$')
ax_theta.spines['top'].set_visible(False)
ax_theta.spines['right'].set_visible(False)

plt.show()