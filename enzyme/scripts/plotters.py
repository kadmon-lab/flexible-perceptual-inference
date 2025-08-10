from typing import NamedTuple
from matplotlib import transforms
from matplotlib.patches import Wedge
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from enzyme.colors import *
from enzyme.plot_helper import fill_between, no_autoscale, plot_rasterplot
from enzyme.scripts.plot_config import *
from enzyme.src.bayes.utils import evaluate_actions

import logging
logger = logging.getLogger(__name__)

def batch_to_MU_STD(all_data, data_field, agent_name, agent_num):
    d = all_data[agent_name][data_field]
    if isinstance(d, (float, int)):
        data = np.zeros(agent_num)
    else:
        size = d.shape
        if len(size) == 1:
            data = np.zeros((agent_num, size[0]))
        if len(size) == 2:
            data = np.zeros((agent_num, size[0], size[1]))

    for a in range(agent_num):
        name = agent_name
        if a > 0:
            name = name + "_" + str(a) 
        data[a] = all_data[name][data_field]
    return data.mean(0), data.std(0), data

def batch_to_concat(all_data, data_field, agent_name, agent_num):
    data = all_data[agent_name][data_field]
    for a in range(1, agent_num):
        name = agent_name + "_" + str(a) 
        next_data = all_data[name][data_field]
        data = np.concatenate((data, next_data), axis = -1)
    return data

def batch_to_concat_group(all_data, data_fields, agent_name, agent_num, index):
    reference_field = data_fields[0] # must not be index field
    init_inds = np.zeros(agent_num, dtype = int)
    next_len = len(all_data[agent_name][reference_field])

    for a in range(1, agent_num):
        name = agent_name + "_" + str(a) 
        init_inds[a] = init_inds[a-1] + next_len
        next_len = len(all_data[name][reference_field])

    datas = np.zeros(len(data_fields), dtype = object)
    for d_i, (data_field, is_index) in enumerate(zip(data_fields, index)):
        data = all_data[agent_name][data_field]
        for a in range(1, agent_num):
            init = is_index * init_inds[a]
            name = agent_name + "_" + str(a) 
            next_data = all_data[name][data_field] + init
            data = np.concatenate((data, next_data), axis = -1)
        datas[d_i] = data
    return [data for data in datas]

def batch_to_object_array(all_data, data_field, agent_name, agent_num):
    data = np.empty(agent_num, dtype = object)
    for a in range(agent_num):
        name = agent_name
        if a > 0:
            name = name + "_" + str(a) 
        data[a] = all_data[name][data_field]
    return data

def plot_heatmap_and_dists(agent, ax_Q_heatmap, ax_x_hist, ax_y_hist, 
        batch = False, agent_name = None, agent_num = None, all_data = None, ylim = None, return_bayes_DV = False):

    PGOs = agent["PGO_range"]
    PGO_N = len(PGOs)

    for ax in [ax_Q_heatmap, ax_x_hist, ax_y_hist]:
        ax.cla()

    # axes
    ax_x_hist.sharex(ax_Q_heatmap)
    ax_y_hist.sharey(ax_Q_heatmap)
    logger.info("collecting variables")
    Y_var = "QDIFF_flat" 
    if batch:
        vars = [Y_var, "bayes_DV", "consec_inds", "PGO_inds_for_heatmap", "ACT_inds", "GO_inds"]
        index = [False]*4 + [True, True]
        Y, x, consec_flat, PGO_flat, ACT_inds, GO_inds = batch_to_concat_group(\
                        all_data, vars, agent_name, agent_num, index)
    else:
        x = agent["bayes_DV"]
        consec_flat = agent["consec_inds"]
        ACT_inds = agent["ACT_inds"] 
        Y = agent[Y_var]
        GO_inds  = agent["GO_inds"]
        PGO_flat = agent["PGO_inds_for_heatmap"]

    upres = 1 


    # x
    bayes_res = .01/upres
    bayes_bin_edges = np.arange(-2, .5, bayes_res)
    bayes_bin_centers = (bayes_bin_edges[1:] + bayes_bin_edges[:-1]) / 2

    # y
    net_res = .1/upres
    net_bin_edges = np.arange(-12, 5, net_res)
    net_bin_centers =  (net_bin_edges[1:] + net_bin_edges[:-1]) / 2


    consec = 10
    GO_hist = []
    logger.info("getting heatmaps")

    INDS = np.arange(x.size)
    GO_where = np.isin(INDS, GO_inds)
    ACT_where = np.isin(INDS, ACT_inds)

    for c in range(consec):
        where_c = (consec_flat == (c+1))
        H, _, _ = np.histogram2d(x[GO_where & where_c & ~ACT_where], 
                                 Y[GO_where & where_c & ~ACT_where], 
                                 bins=(bayes_bin_edges, net_bin_edges), 
                                 density=False,  # ensures things sum to 1 if True
                                 )
        GO_hist.append(H)

    GO_hist = np.stack(GO_hist, axis=0)  # (c, nx, ny)
    GO_hist /= GO_hist.sum()

    # now ACT_hist
    ACT_hist, _, _ = np.histogram2d(x[ACT_where], 
                                 Y[ACT_where], 
                                 bins=(bayes_bin_edges, net_bin_edges), 
                                 density=False)  # (nx, ny)
    ACT_hist /= ACT_hist.sum()  # we don't get a proper density
    
    import matplotlib.patches as mpatches
    from matplotlib.ticker import MaxNLocator
    from sklearn.linear_model import LinearRegression
    from scipy.ndimage import gaussian_filter

    smooth_GO = gaussian_filter(GO_hist, sigma = 2, 
                                # axes=(-2, -1)
                                )
    
    smooth_ACT = gaussian_filter(ACT_hist, sigma = 1)

    ax = ax_Q_heatmap
    ax.cla()
    R_alph = .6
    green = [(1, 0, 0, 0), (0, 1, 0)] 
    red =[(1, 0, 0, 0), (1, 0, 0, R_alph)]
    n_bins = 100  

    vmax_GO =.00006 
    vmax_ACT = .002

    logger.info("plotting heatmaps")
    for vmax, data, cmap_name in zip([vmax_GO, vmax_ACT], [smooth_GO, smooth_ACT], ["black_to_green", "black_to_red"]):
        if cmap_name == "black_to_green":
            for c in range(consec):
                color = plt.cm.RdYlGn(1-.8*(c/consec)**3)
                color = [(color[0], color[1], color[2], .01), (color[0], color[1], color[2], 1)]
                cm = LinearSegmentedColormap.from_list(cmap_name, color, N=n_bins)
                # ax.imshow(data[c].T, cmap=cm, vmax = vmax, aspect='auto', extent=(net_uniques.min(), net_uniques.max()
                ax.pcolormesh(bayes_bin_centers, net_bin_centers, data[c].T, 
                              cmap=cm, rasterized=True,
                              vmax = vmax)
        else:
            cm = LinearSegmentedColormap.from_list(cmap_name, red, N=n_bins)
            # ax.imshow(data.T, cmap=cm, vmax=vmax, aspect='auto')
            ax.pcolormesh(bayes_bin_centers, net_bin_centers, data.T, cmap=cm, vmax=vmax, rasterized=True)
        
    ax.axhline(0, c = 'r', linestyle = '--', alpha = .5)
    ax.axvline(0, c = 'r', linestyle = '--', alpha = .5)
    ax.set_xlabel(r"Bayesian distance from threshold $\delta(\mathcal{P}_t)$")
    ax.set_ylabel(r"network output $Q_t$")
    ax.set_xlim([-.7, x[ACT_where].max()])
    if ylim is not None: 
        ax.set_ylim(ylim)
    
    """ show p(action)
    ax.axvline(-.84, c = 'k', linewidth = 2, zorder = 100)
    from matplotlib import colors as C
    transformed_Y = net_targs 
    transformed_Y = 1 / (1 + np.exp(-2 * transformed_Y))
    X_mesh, Y_mesh = np.meshgrid([-.9, -.86], transformed_Y)  
    norm = C.Normalize(vmin=-.1, vmax=.5)
    
    ax.pcolormesh(X_mesh, Y_mesh,
        np.vstack([transformed_Y, transformed_Y]).T, 
        cmap= plt.cm.YlOrRd, norm=norm, shading='auto')
    ax.set_xticks([]);    ax.set_yticks([])
    """
    logger.info("getting regression")

    """ GO cue regresssion """
    F = LinearRegression().fit(Y[GO_inds][:, None], x[GO_inds][:, None])
    R2 = F.score(Y[GO_inds][:, None], x[GO_inds][:, None])


    ax.text(0.5, 0.1, f" $R^2$ = {R2:.2f}", transform=ax.transAxes, ha='center', va='center', bbox=dict(boxstyle="round,pad=0.3", edgecolor="black", facecolor="white", alpha=.7))
    ax.plot(F.predict(net_bin_centers[:,None]).squeeze(), net_bin_centers, color= 'k', alpha =.8)  # @ JS: Now everything is in data coordinates, but I'm still too stupid to draw the 45° line. Probably you see it straightaway!

    # replace with subfig.suptitle if needed
    # ax.text(.5, 1.1, f"decision variables", ha='center', va='bottom', transform=ax.transAxes, fontsize=plt.rcParams['axes.titlesize'])

    # distributions on top of heatmap
    PGO_range = PGOs.astype(float)
    PGO_COLOR = cmap_cool(PGO_range) 
    logger.info("getting histograms")

    X_hist = []
    Y_hist = []
    for p_i, p in enumerate(PGO_range):
        H, _ = np.histogram(x[(PGO_flat == p) & ACT_where], bayes_bin_edges, density=False)
        H = H / H.sum()
        H = gaussian_filter(H, sigma = 2)
        X_hist.append(H)

        H, _ = np.histogram(Y[(PGO_flat == p) & ACT_where], net_bin_edges, density=False)
        H = H / H.sum()
        H = gaussian_filter(H, sigma = 2)
        Y_hist.append(H)

    X_hist = np.stack(X_hist, 0)  # (PGO, ...)
    Y_hist = np.stack(Y_hist, 0)  # (PGO, ...)


    logger.info("plotting histograms")
    for p_i, p in enumerate(PGO_range):
        # For x histogram
        inds_x = np.where(X_hist[p_i] > 0.002)[0]
        xax_x = bayes_bin_centers[inds_x]
        yax_x = X_hist[p_i, inds_x]
        ax_x_hist.fill_between(xax_x, 0, yax_x, color=PGO_COLOR[p_i], alpha=0.6)
        ax_x_hist.plot(xax_x, yax_x, color=PGO_COLOR[p_i], alpha=.8,  linewidth = 1)  # Adding normal line
        
        # For y histogram
        inds_y = np.where(Y_hist[p_i] > 0.002)[0]
        xax_y = net_bin_centers[inds_y]
        yax_y = Y_hist[p_i, inds_y]
        ax_y_hist.fill_betweenx(xax_y, 0, yax_y, color=PGO_COLOR[p_i], alpha=0.6)
        ax_y_hist.plot(yax_y, xax_y, color=PGO_COLOR[p_i], alpha=.8, linewidth = 1)  # Adding normal line

    ax_x_hist.set_xticks([])
    ax_x_hist.set_yticks([])
    ax_x_hist.tick_params(axis='both', which='both', length=0)
    ax_x_hist.spines['top'].set_visible(False)
    ax_x_hist.spines['right'].set_visible(False)
    ax_x_hist.spines['left'].set_visible(False)
    ax_x_hist.spines['bottom'].set_visible(False)

    ax_y_hist.set_xticks([])
    ax_y_hist.set_yticks([])
    ax_y_hist.tick_params(axis='both', which='both', length=0)
    ax_y_hist.spines['top'].set_visible(False)
    ax_y_hist.spines['right'].set_visible(False)
    ax_y_hist.spines['left'].set_visible(False)
    ax_y_hist.spines['bottom'].set_visible(False)


    for tick in ax_x_hist.get_xticklabels() + ax_x_hist.get_yticklabels():
        tick.set_visible(False)
    for tick in ax_y_hist.get_xticklabels() + ax_y_hist.get_yticklabels():
        tick.set_visible(False)

    if return_bayes_DV:
        bayes_DV_all = x
        bayes_DV_at_act = x[ACT_where]
        bayes_DV_pre_act = x[~ACT_where]
        bayes_pre_act_PGO = PGO_flat[~ACT_where]
        bayes_at_act_PGO = PGO_flat[ACT_where]
        return bayes_DV_at_act, bayes_at_act_PGO, bayes_DV_pre_act, bayes_pre_act_PGO, bayes_DV_all, PGO_flat

def plot_learning(ax, GOs_2, training_first_waits, testing_first_waits, **largs):
    # plot_first_adapt(ax, np.array([.3, .7]), training_first_waits, testing_first_waits, marker=marker_mice)

    largs = dict(linewidth=1, edgecolor='k', capsize=2, width=.9)
    pads = [0, 0]
    PGOs_ = np.array([.3, .7])
    pos = [[0, 3], 
        [1, 4]]
    pos_flat_sort = np.sort(np.array(pos).flatten())

    def mode_kde(data):
        kde = stats.gaussian_kde(data.flatten())
        x = np.linspace(data.min(), data.max(), 1000)
        y = kde(x)
        mode = x[np.argmax(y)]
        return mode

    SY_trains = []
    MY_trains = []
    SY_tests = []
    MY_tests = []

    for i_GO, PGO in enumerate():
        i_GO = np.argmin(np.abs(PGOs_ - PGO))
        c = cmap(PGO)

        if training_first_waits is not None:
            train_waits = training_first_waits[:,i_GO]
            
            MY_train = np.nanmean(train_waits, axis=0)
            SY_train = np.nanstd(train_waits, axis=0) / np.sqrt(train_waits.shape[0])
            SY_trains.append(SY_train)
            MY_trains.append(MY_train)

            # compute the mode after kde smoothing
            mode = mode_kde(train_waits)


            ax.bar(pos[i_GO][0], mode, color=c, alpha=.4, **largs, linestyle='--', yerr=SY_train)

        test_waits = testing_first_waits[:, i_GO]
        MY_test = np.nanmean(test_waits, axis=0)
        SY_test = np.nanstd(test_waits, axis=0) / np.sqrt(test_waits.shape[0])
        SY_tests.append(SY_test)
        MY_tests.append(MY_test)

        mode = mode_kde(test_waits)
        ax.bar(pos[i_GO][1], mode, color=c, alpha=1., **largs, linestyle='-', yerr=SY_test)


    # calculate p-values
    pvals = []
    for i_GO, PGO in enumerate(PGOs_2):
        i_GO = np.argmin(np.abs(PGOs_ - PGO))
        test_waits_PGO = testing_first_waits[:, i_GO]
        train_waits_PGO = training_first_waits[:, i_GO]

        pval = stats.ttest_ind(test_waits_PGO, train_waits_PGO, axis=0, equal_var=False).pvalue
        print(pval)
        pvals.append(pval)

        

    # make blended transform
    trans = transforms.blended_transform_factory(
        ax.transData, ax.transAxes)

    strings = ['ns', r'$\ast$', r'$\ast\ast$', r'$\ast\ast\ast$', r'$\ast\ast\ast\ast$']
    thsds = [1., .05, .01, .001, .0001]

    pad_ = .1
    pad__ = .125

    # train
    ax.plot([pos_flat_sort[0], pos_flat_sort[0], pos_flat_sort[1], pos_flat_sort[1]], [1-pad__, 1-pad_, 1-pad_, 1-pad__], 'k-', lw=1, transform=trans)
    ax.text((pos_flat_sort[0] + pos_flat_sort[1]) / 2, 1-pad_ + .01, 
            strings[np.where(pvals[0] < thsds)[0][-1]],  # get the index of the p-values that are below the threshold
            ha='center', va='bottom', transform=trans)

    # test
    ax.plot([pos_flat_sort[2], pos_flat_sort[2], pos_flat_sort[3], pos_flat_sort[3]], [1-pad__, 1-pad_, 1-pad_, 1-pad__], 'k-', lw=1, transform=trans)
    ax.text((pos_flat_sort[2] + pos_flat_sort[3]) / 2, 1-pad_ + .01, 
            strings[np.where(pvals[1] < thsds)[0][-1]],  # get the index of the p-values that are below the threshold
            ha='center', va='bottom', transform=trans)
            


    ax.margins(y=.2)
    ax.set_xticks([])
    ax.set_xticklabels([])
    ax.set_ylabel(r"$\tau_w$")

def plot_t_wait_dist(ax, PGOs_data, t_waits, pad=0., bins=None, bw_method=None, mode_mode='raw', dist_mode="hist", alpha_fill=.2, PGO_local = None, **largs,):
    """
    t_wait = N_PGO, N_mice, 
    """
    from matplotlib.mlab import GaussianKDE

    metrics = {}
    class Metrics(NamedTuple):
        mode: float
        mean: float
        std: float
        std_l: float
        std_r: float

    PGOs = PGO_show if PGO_local is None else PGO_local
    if PGOs_data.ndim == 1 and not hasattr(t_waits[0], '__len__'):
        PGOs_unique = np.unique(PGOs_data, return_index=True)[0].astype(float)
        t_waits_flat = t_waits.astype(float)
        if bins is None: 
            bins = np.concatenate([PGOs_unique - .01, [PGOs_unique[-1] + .01]])
        PGO_idcs = np.digitize(PGOs_data, bins=bins)
        t_waits = [t_waits_flat[PGO_idcs == i] for i in range(1, len(PGOs_unique) + 1)]
        PGOs_data = np.round(bins, 1)
    
    for i_GO, PGO in enumerate(PGOs):
        c = cmap_cool(PGO)

        handles, labels = [], []
        i_GO = np.argmin(np.abs(PGOs_data - PGO))
        t_waits_ = t_waits[i_GO]
        t_waits_ = t_waits_[~np.isnan(t_waits_)]

        PGO = PGOs_data[i_GO]

        # estimate a de nsity
        kde = GaussianKDE(t_waits_, bw_method=bw_method)
        x = np.linspace(t_waits_.min(), t_waits_.max(), 100)
        y = kde(x)
        

        # get the most frequent value
        if mode_mode == 'raw':
            mode, count = stats.mode(t_waits_)
            # print(mode, count)
            mode = mode
        else:
            mode = x[np.argmax(y)]

        mean = np.mean(t_waits_)
        std = np.std(t_waits_)
        std_r = (t_waits_ - mean)[t_waits_ > mean].std()
        std_l = (t_waits_ - mean)[t_waits_ < mean].std()

        offset = 0.
        # print(len(mice.all_trial_waits[:, i_mice]))
        if dist_mode == 'violin':
            vplot_kwargs = dict(
                points=60,
                widths=0.1,
                showmeans=False,
                showextrema=False,
                showmedians=False,
            )
            
            parts = ax.violinplot([t_waits_], positions=[PGO + pad], vert=False, **dict(vplot_kwargs, bw_method=bw_method))
            for pc in parts['bodies']:
                pc.set_facecolor(c)
                # pc.set_edgecolor('black')
                pc.set_alpha(.2)


            ax.plot(mode, PGO + pad, color=(c, .8), markerfacecolor=(c, 1.),  markeredgecolor=mec, **largs)
            ax.set_yticks(PGOs)
            ax.set_yticklabels(PGOs)
            ax.set_ylabel(r"$\theta$", rotation=0, va="center", labelpad=6.)

        elif dist_mode == 'hist':
            n, x = np.histogram(t_waits_, bins=np.arange(0, 30, 1), density=True)


            bin_centers = 0.5*(x[1:]+x[:-1])
            ax.plot(bin_centers, n, color=c, alpha=.5)
            ax.fill_between(bin_centers, 0, n, color=c, alpha=alpha_fill)
            ax.set_ylabel(r'$P(\tau_w$)')
            ax.set_yticks([])
        elif dist_mode == 'kde':
            ax.plot(x, y, color=c, alpha=.5)
            ax.fill_between(x, 0, y, color=c, alpha=alpha_fill)
            ax.set_ylabel(r'$P(\tau_w$)')
            ax.set_yticks([])
        else:
            raise ValueError
        
       
        metrics[PGO] = Metrics(mode, mean, std, std_l, std_r)


    ax.dataLim.x1 = xlim_dist_wait
    ax.dataLim.x0 = 0
    ax.xaxis.set_major_locator(plt.MaxNLocator(1))
    ax.autoscale_view()

    
    ax.set_xlabel(r"waiting time $\tau_w$")

    return metrics


def plot_first_adapt(ax, PGOs, training_first_waits=None, testing_first_waits=None, **largs):
    bar_width = 0.35
    pos = np.arange(len(PGOs_2))

    for p, PGO in enumerate(PGOs_2):

        if training_first_waits is not None:
            training_means = np.nanmean(training_first_waits[:, (PGOs[:, None] == PGOs_2[None, :]).any(1)], axis=0)
            training_std = np.nanstd(training_first_waits[:, (PGOs[:, None] == PGOs_2[None, :]).any(1)], axis=0) / np.sqrt(training_first_waits.shape[0])
            ax.bar(0 - bar_width/2, training_means, bar_width, yerr=training_std, label='Pre-Training', color='lightblue', capsize=5)

        if testing_first_waits is not None:
            testing_means = np.nanmean(testing_first_waits[:, (PGOs[:, None] == PGOs_2[None, :]).any(1)], axis=0)
            testing_std = np.nanstd(testing_first_waits[:, (PGOs[:, None] == PGOs_2[None, :]).any(1)], axis=0) / np.sqrt(testing_first_waits.shape[0])
            ax.bar(index + bar_width/2, testing_means, bar_width, yerr=testing_std, label='Post-Training', color='lightgreen', capsize=5)

    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"waiting time $\tau_w$")
    ax.set_xticks(index)
    ax.set_xticklabels()
    ax.legend()
    ax.set_title('First Trial')
    


def plot_waiting_time(ax, waiting_times_THETA, world, kde=False):
    THETAS = world.THETAS
    th_var_bins = np.arange(0, 30, 1)

    modes = []
    for ith, theta in enumerate(THETAS):
        n, x = np.histogram(waiting_times_THETA[ith], bins=th_var_bins)

        from scipy import stats
        dataset = waiting_times_THETA[ith]
        if kde and dataset.size > 0:
            pdf = stats.gaussian_kde(waiting_times_THETA[ith], bw_method=1.0)
            x = np.linspace(0, 100, 1000)
            pdf_ = pdf(x)
            mode = x[np.argmax(pdf_)]
        else:
            bin_centers = 0.5*(x[1:]+x[:-1])
            mode = bin_centers[np.argmax(n)]
            # ax.plot(x, pdf(x), color=cmap(ith/(len(THETAS)-1)), alpha=.5)

    t_wait_mu = np.array([np.mean(waiting_times_THETA[ith]) for ith in range(len(THETAS))])
    t_wait_std = np.array([np.std(waiting_times_THETA[ith]) for ith in range(len(THETAS))])
    fill_between(ax, THETAS, y_mean=t_wait_mu, y_std=t_wait_std,)
    # ax.plot(THETAS, modes,  label='mode')
    # ax.errorbar(THETAS, [np.mean(waiting_times_THETA[ith]) for ith in range(len(THETAS))], 
    #             yerr=[np.std(waiting_times_THETA[ith]) for ith in range(len(THETAS))], fmt='o', label='std')
    
    # for ith, theta in enumerate(THETAS):
    #     if len(waiting_times_THETA[ith]) > 0:
    #         parts = ax.violinplot(waiting_times_THETA[ith], positions=[theta], widths=0.1, showmeans=False, showextrema=False, showmedians=True, )
    #         for pc in parts['bodies']:
    #             pc.set_facecolor(cmap(ith/(len(THETAS)-1)))
    #             # pc.set_alpha(1)

    # ax.set_yscale('symlog', linthresh=1)
    ax.legend(loc="upper left")
    ax.set_ylabel("waiting time")
    # ax.dataLim.y0 = 0



""" BEHAVIORAL PLOTTING """
from enzyme import T_ACT_CORR
def plot_reward(ax, t_waits, rewards, world, plot_pooled=False, n_chunks=5, use_sem=False, **largs):
    largs = dict(marker='o', alpha=.5) | largs
    t_waits_range = np.arange(15)
    for ith, theta in enumerate(world.THETAS):
        c = cmap_cool(theta)
        t_wait_opt = world.t_wait_opt__X1(theta)
        # error for single context
        if use_sem:
            # SEM via chunk means std
            chunks_w = np.array_split(t_waits[ith], n_chunks)
            chunks_r = np.array_split(rewards[ith], n_chunks)
            xerr = np.array([cw.mean() for cw in chunks_w]).std()
            yerr = np.array([cr.mean() for cr in chunks_r]).std()
        else:
            xerr = t_waits[ith].std()
            yerr = rewards[ith].std()
        ax.errorbar(x=t_waits[ith].mean(), y=rewards[ith].mean(), xerr=xerr, yerr=yerr, c=c, ls='none', **largs)
        ax.plot(t_wait_opt, world.R_t__x1(t_wait_opt, theta),  c=c, ls='-', marker='^')
        ax.plot(t_waits_range, world.R_t__x1(t_waits_range, theta),  c=c, ls='-')
    # pooled average
    if plot_pooled:
        # model curve averaged over all thetas
        R_pool = np.mean([world.R_t__x1(t_waits_range, theta) for theta in world.THETAS], axis=0)
        ax.plot(t_waits_range, R_pool, ls='-', c='k')
        # data pooled across thetas
        if rewards is not None:
            rewards_concat = np.concatenate(rewards)
            t_waits_concat = np.concatenate(t_waits)
            
            # chunking for pooled data
            rewards_chunked = np.array_split(rewards_concat, n_chunks)
            t_waits_chunked = np.array_split(t_waits_concat, n_chunks)
            
            rewards_chunk_means = np.array([chunk.mean() for chunk in rewards_chunked])
            t_waits_chunk_means = np.array([chunk.mean() for chunk in t_waits_chunked])
            
            rewards_mean = rewards_chunk_means.mean()
            rewards_std = rewards_chunk_means.std()
            t_waits_mean = t_waits_chunk_means.mean()
            t_waits_std = t_waits_chunk_means.std()
            
            # error for pooled context
            if use_sem:
                xerr_p = t_waits_std / np.sqrt(n_chunks)
                yerr_p = rewards_std / np.sqrt(n_chunks)
            else:
                xerr_p = t_waits_std
                yerr_p = rewards_std
            ax.errorbar(t_waits_mean, rewards_mean, xerr=xerr_p, yerr=yerr_p, c='k', ls='none', **largs)

    ax.set_xlabel(r"$t_{wait}$")
    ax.set_ylabel(r"$<R>$")


def plot_t_act(ax, t_waits=None, t_acts=None, world=None, plot_pooled=False, n_chunks=5, use_sem=False, **largs):
    t_waits_range = np.arange(12)
    largs = dict(marker='o', alpha=.5) | largs
    for ith, theta in enumerate(world.THETAS):
        c = cmap_cool(theta)
        t_wait_opt = world.t_wait_opt__X1(theta)
        ax.plot(t_wait_opt, world.t_act(t_wait_opt, theta), c=c, ls='-', marker='^')
        ax.plot(t_waits_range, world.t_act(t_waits_range, theta),  c=c, ls='-')

        if t_waits is not None and t_acts is not None:
            # error for single context
            if use_sem:
                # SEM via chunk means std
                chunks_w = np.array_split(t_waits[ith], n_chunks)
                chunks_a = np.array_split(t_acts[ith], n_chunks)
                xerr = np.array([cw.mean() for cw in chunks_w]).std()
                yerr = np.array([(ca.mean() - T_ACT_CORR) for ca in chunks_a]).std()
            else:
                xerr = t_waits[ith].std()
                yerr = t_acts[ith].std()
            ax.errorbar(x=t_waits[ith].mean(), y=t_acts[ith].mean()-T_ACT_CORR, xerr=xerr, yerr=yerr, c=c, ls='none',)
    # pooled average
    if plot_pooled:
        # theoretical t_act averaged over thetas
        act_pool = np.mean([world.t_act(t_waits_range, theta) for theta in world.THETAS], axis=0)
        ax.plot(t_waits_range, act_pool, ls='-', c='k')
        # data pooled across thetas
        if t_waits is not None and t_acts is not None:
            t_waits_concat = np.concatenate(t_waits)
            t_acts_concat = np.concatenate(t_acts)
            
            # chunking for pooled data
            t_waits_chunked = np.array_split(t_waits_concat, n_chunks)
            t_acts_chunked = np.array_split(t_acts_concat, n_chunks)
            
            t_waits_chunk_means = np.array([chunk.mean() for chunk in t_waits_chunked])
            t_acts_chunk_means = np.array([chunk.mean() - T_ACT_CORR for chunk in t_acts_chunked])
            
            t_waits_mean = t_waits_chunk_means.mean()
            t_waits_std = t_waits_chunk_means.std()
            t_acts_mean = t_acts_chunk_means.mean()
            t_acts_std = t_acts_chunk_means.std()
            
            # error for pooled context
            if use_sem:
                xerr_p = t_waits_std / np.sqrt(n_chunks)
                yerr_p = t_acts_std / np.sqrt(n_chunks)
            else:
                xerr_p = t_waits_std
                yerr_p = t_acts_std
            ax.errorbar(t_waits_mean, t_acts_mean, xerr=xerr_p, yerr=yerr_p, c='k', ls='none', **largs)
        
    ax.set_xlabel(r"$t_{wait}$")
    ax.set_ylabel(r"$t_{act}$")

def plot_reward_rates(ax, t_waits=None, time_deltas=None, rewards=None, world=None, plot_pooled=False, n_chunks=5, use_sem=False, **largs):
    """ we approximate t_act + ITI as the average of time_deltas """
    twaits_range = np.arange(15)
    largs = dict(marker='o', alpha=.5) | largs
    for ith, theta in enumerate(world.THETAS):
        c = cmap_cool(theta)
        ax.plot(twaits_range, world.r_t__X1(twaits_range, theta), c=c)

        if rewards is not None:
            reward_chunked = np.array_split(rewards[ith], n_chunks)
            time_deltas_chunked = np.array_split(time_deltas[ith], n_chunks)
            r_mean = np.array([rewards_.sum() / (Deltat_-T_ACT_CORR).sum() for rewards_, Deltat_ in zip(reward_chunked, time_deltas_chunked)]).mean()
            r_std = np.array([rewards_.sum() / (Deltat_-T_ACT_CORR).sum() for rewards_, Deltat_ in zip(reward_chunked, time_deltas_chunked)]).std()
            
            # error for single context
            if use_sem:
                # SEM via chunk means std
                chunks_w = np.array_split(t_waits[ith], n_chunks)
                xerr = np.array([cw.mean() for cw in chunks_w]).std()
                yerr = r_std
            else:
                xerr = t_waits[ith].std()
                # raw per-sample rates SD
                raw_rates = rewards[ith] / (time_deltas[ith] - T_ACT_CORR)
                yerr = raw_rates.std()
            ax.errorbar(t_waits[ith].mean(), r_mean, xerr=xerr, yerr=yerr, 
                c=c, ls='none', **largs)

    # pooled average
    if plot_pooled:
        ax.plot(twaits_range, world.r_t__X1(twaits_range), ls="-", c="k")

        if rewards is not None:
            rewards_concat = np.concatenate(rewards)
            time_deltas_concat = np.concatenate(time_deltas)
            t_waits_concat = np.concatenate(t_waits)
            
            rewards_concat_chunked = np.array_split(rewards_concat, n_chunks)
            time_deltas_chunked = np.array_split(time_deltas_concat, n_chunks)
            t_waits_chunked = np.array_split(t_waits_concat, n_chunks)
            
            r_chunk_means = np.array([rewards_.sum() / (Deltat_-T_ACT_CORR).sum() for rewards_, Deltat_ in zip(rewards_concat_chunked, time_deltas_chunked)])
            t_waits_chunk_means = np.array([chunk.mean() for chunk in t_waits_chunked])
            
            r_mean = r_chunk_means.mean()
            r_std = r_chunk_means.std()
            t_waits_mean = t_waits_chunk_means.mean()
            t_waits_std = t_waits_chunk_means.std()
            
            # error for pooled context
            if use_sem:
                xerr_p = t_waits_std
                yerr_p = r_std
            else:
                xerr_p = t_waits_concat.std()
                yerr_p = rewards_concat.std() / (time_deltas_concat-T_ACT_CORR).sum()
            ax.errorbar(t_waits_mean, r_mean, xerr=xerr_p, yerr=yerr_p, 
                c='k', ls='none', **largs)

    ax.set_xlabel(r"$t_{wait}$")
    ax.set_ylabel(r"$r_t$")

def plot_waiting_time_dist(ax, waiting_times_THETA, world, plot_pooled=False, use_sem=False, kde=False, **largs):
    bins = np.arange(0, 30, 1) - .5
    THETAS = world.THETAS
    
    largs_default = dict()
    largs = largs_default | largs
    largs.pop('marker', None)

    for ith, theta in enumerate(THETAS[::max(len(THETAS)//10, 1)]):
        
        n, x = np.histogram(waiting_times_THETA[ith], bins=bins)
        bin_centers = 0.5*(x[1:]+x[:-1])
        

        # kde estimation
        if kde:
            from scipy import stats
            dataset = waiting_times_THETA[ith]
            if dataset.size > 0:
                pdf = stats.gaussian_kde(waiting_times_THETA[ith], bw_method=1.0)
                x = np.linspace(0, 100, 1000)
                ax.plot(x, pdf(x), color=cmap(theta), alpha=1., **largs)
                # ax.plot(bin_centers, n, color=cmap(ith/(len(THETAS)-1)), alpha=.5)
        else:
            ax.plot(bin_centers, n, color=cmap(theta), alpha=.5, **largs)
            
        ax.axvline(np.mean(waiting_times_THETA[ith]), color=cmap(theta), ls=':', alpha=.5, ymax=.1, label="mean" if ith==0 else None)
        mode = bin_centers[np.argmax(n)]
        ax.axvline(mode, color=cmap(theta), alpha=.5, linestyle="--",  ymax=.1, label="mode" if ith==0 else None)
        
        ax.axvline(world.t_wait_opt__X1(theta), color=cmap(theta), alpha=.5, linestyle="-",  ymax=.1, label="optimum"if ith==0 else None, lw=plt.rcParams["lines.linewidth"]*2)
        ax.set_xlabel(r'$t_{wait}$')
        
    # make legend from last handles
    # ax.legend(loc="upper left")
    # pooled distribution across thetas
    if plot_pooled:
        waiting_times_concat = np.concatenate(waiting_times_THETA)
        n, x = np.histogram(waiting_times_concat, bins=bins)
        bin_centers = 0.5*(x[1:]+x[:-1])
        ax.plot(bin_centers, n, c='k', lw=2, label='pooled', **largs)


def plot_behavior(axes=None, tape=None, world=None, fig=None, plot_pooled=False, n_chunks=5, use_sem=True, **largs):
    if axes is None: 
        if fig is None: fig = plt.figure(figsize=(15, 5), constrained_layout=True)
        axes = fig.subplots(1, 4)
    plot_reward(axes[0], tape.t_wait, tape.reward, world, plot_pooled=plot_pooled, n_chunks=n_chunks, use_sem=use_sem, **largs)
    plot_t_act(axes[1], tape.t_wait, tape.t_act, world, plot_pooled=plot_pooled, n_chunks=n_chunks, use_sem=use_sem, **largs)
    plot_reward_rates(axes[2], tape.t_wait, tape.time_delta, tape.reward, world, plot_pooled=plot_pooled, n_chunks=n_chunks, use_sem=use_sem, **largs)
    plot_waiting_time_dist(axes[3], tape.t_wait, world=world, plot_pooled=False, use_sem=use_sem, kde=False, **largs)


def plot_experiences(tapes, world, show_observer=True, fn=None, fig=None, axes=None, **kwargs):
    if fig is None:
        fig = plt.figure(figsize=(25, 17*len(tapes)), layout='none')
        subfigs = fig.subfigures(len(tapes), 1, wspace=0.07, hspace=0.07)
        subfigs = np.atleast_1d(subfigs)

    axes_ = []
    for i, tape in enumerate(tapes):
        _, axes = plot_experience(tape, world, show_observer, fn=fn, fig=subfigs[i], **kwargs)
        axes_.append(axes)
        for ax in axes:
            try:
                ax.sharex(axes_[0][0])
            except:
                pass
    return fig, axes




def plot_experience(tape, world, show_observer=True, fn=None, fig=None, lim=1000, neurons=False, get_theta_var_obs=None, get_theta_var_act=None):

    from enzyme.src.bayes.utils import timeseries_cond
    from enzyme.src.bayes.utils import jtm
    if fn is None:
        fn = lambda x: x
    else:
        tape = fn(tape)
    # plot the inferred context as a heatmap on top of the true context

    logger.info(f"Truncating to {lim} timesteps.")
    T = tape.t.shape[-1]
    tape = jtm(lambda x: x[:lim], tape, cond=timeseries_cond(T))
    tape = jtm(lambda x: x[:, :lim], tape, cond=timeseries_cond(T, axis=1))

    ts = np.arange(tape.s.shape[0])
    thetas = tape.theta
    s = tape.s
    THETAS = world.THETAS

    p_TH = tape.actor_state.p_S_TH.sum(-2)
    theta_mean = tape.actor_state.th_hat
    theta_std = tape.actor_state.th_hat_var**.5
    a = tape.a
    s_hat = tape.actor_state.s_hat
    x = tape.x[..., -1]

    if fig is None:
        fig, axes = plt.subplots(8, 1, figsize=(15, 5), sharex=True, constrained_layout=True)

    if fig.axes == []:
        axes = fig.subplots(8, 1, sharex=True, height_ratios=[1, 1, 1, 1, 1, 1, 1, 1])
    else:
        axes = fig.axes 

    ax_theta, ax_theta_hat, ax_dtheta, ax_s, ax_r, ax5, ax6, ax_neurons = fig.axes
    # make iter out of axes
    axes_iter = iter(axes)

    for ax in fig.axes:
        if hasattr(tape, "where_split"):
            for i in range(tape.where_split.shape[0]):
                if tape.where_split[i]:
                    ax.axvline(i, color='r', linestyle='-', alpha=.5)


    ax_theta = next(axes_iter)
    ax_theta.plot(ts, thetas, alpha=.5, ls='none', marker='o', ms=1, label=r"true $\theta$", zorder=10)

    # Bayes
    # ax1.pcolormesh(ts, THETAS, p_TH.T, cmap='Grays', zorder=-1, alpha=.5)
    ax_theta.plot(ts, theta_mean,  label=r"$\hat \theta$", alpha=.7, zorder=10, lw=plt.rcParams['lines.linewidth']*1.5, color="k"   )
    ax_theta.fill_between(ts, theta_mean - theta_std, theta_mean + theta_std, alpha=.2, color="k", label=r"$\pm \sigma$")

    ax1_ = ax_theta.twinx()
    # ax1_.plot(ts[1:], np.diff(theta_mean, axis=0), alpha=.5, ls='-', color="purple", label=r"$\Delta \hat \theta$")
    ax_theta.set_ylim(-.1, 1.1)

    # diffs
    ax_theta_hat = next(axes_iter)
    ax_theta_hat.plot(np.diff(theta_mean), alpha=.5, ls='-', color="k", label=r"$\Delta \hat \theta$")
    ax_theta_hat.set_ylabel(r"$\Delta \hat \theta$")
    ax_theta_hat.axhline(0, c="k", alpha=.2, zorder=-250)

    # plot mses
    # average mse
    ax_dtheta = next(axes_iter)
    disc = (theta_mean - thetas)
    # ax2.plot(ts, disc, alpha=.5, ls='-', color="purple", label=r"$\Delta \theta$")
    ax_dtheta.set_title("mse")

    # state
    disc_s = (s - s_hat)
    ax_dtheta.plot(ts, disc_s, alpha=.5, ls='-', color="tab:green", label=r"$\Delta s$")

    ax_dtheta.set_ylim(-2.1, 2.1)


    # action and belief
    ax_s = next(axes_iter)
    ax_s_hat = ax_s.twinx()
    use_tr = True
    if not use_tr:
        tr_s = lambda s: s
        ax_s_hat.set_ylabel(r"$\hat s$")
    else:
        from enzyme.src.helper import tr_s
        ax_s_hat.set_ylabel(r"$-\log(1-\hat s)$")

    ax_s.plot(ts[a>0] + .5, a[a>0]*0.5 + .25, alpha=.5, ls='none', marker='*', ms=5, label="action")  # action follows state
    ax_s.plot(ts, x, alpha=1, ls='none', marker='o', ms=3, label="x", color="tab:green", zorder=100)
    # ax3.plot(ts, tr_s(s), marker="+", ms=2, label="x", color="k", zorder=100)

    opt_thsd = world.p_s1_thsd__theta(tape.theta)
    ax_s_hat.plot(ts, tr_s(opt_thsd), alpha=.5, ls='--', label="optimal threshold", color="k")
    
    # inferred threshold    
    ax_s_hat.plot(ts, tr_s(tape.actor_state.threshold), label="inferred threshold", ls='--', color="tab:gray")
    ax_s_hat.plot(ts, tr_s(tape.actor_state.s_hat), label="inferred state", ls='-', color="tab:gray")

    # ax3.set_ylim(-.1, 1.1)

    # get indices where s[0] changed

    trans_ITI = np.where(((np.diff(tape.ITI_counter) > 0) & (tape.ITI_counter[:-1] == -1)) | (np.diff(tape.ITI_counter) < 0))[0]
    trans_s = np.where(np.diff(s.astype(int)) != 0)[0]

    for i in range(len(trans_ITI)-1):
         on = tape.ITI_counter[trans_ITI[i] + 1] >= 0
         if on:
            ax_s.axvspan(trans_ITI[i] + .5, trans_ITI[i + 1] + .5, color='k', alpha=0.15)

    for i in range(len(trans_s)-1):
        on = s[trans_s[i] + 1] == True
        if on:
            ax_s.axvspan(trans_s[i] + .5, trans_s[i+1] + .5, color='tab:green', alpha=0.15)
        else:
            ax_s.axvspan(trans_s[i] + .5, trans_s[i+1] + .5, color="tab:red", alpha=0.15)


             

    # reward rate
    ax_r = next(axes_iter)
    ax_r.plot(ts, world.r_t__X1(world.t_wait_opt__X1(tape.theta), tape.theta), label="optimal reward rate in context", ls="--", c="tab:gray", zorder=-10)
    from enzyme.colors import cmap_cool
    ax_r.margins(y=.2)
    with no_autoscale(ax_r):
        for i_th, theta in enumerate(THETAS):
            c = cmap_cool((i_th / max((THETAS.size - 1),1)))
            sub_ts = ts[tape.theta == theta]
            sub_rewards = tape.r[tape.theta == theta]
            n_sub = len(sub_rewards)
            ax_r.plot(sub_ts, np.cumsum(sub_rewards) / np.clip((np.arange(1, n_sub+1) - T_ACT_CORR), 1, None), 
                     alpha=.5, ms=1, label="avg. obtained reward", c=c, marker="o", ls="none")

    # TODO: add other metrics under scripts/plotters.py/behavior

    # Color the background of the interval

    # get observer metrics

    mse_s = np.mean(np.abs(disc_s))
    mse_theta = np.mean(np.abs(disc))
    logger.info(f"actor: mean mse s: {mse_s:.4f}, mean mse theta: {mse_theta:.4f}")
    ax_dtheta.text(1.0, 1.0, f"actor:\nmse s: {mse_s:.4f}\nmse theta: {mse_theta:.4f}", transform=ax_dtheta.transAxes, ha="right", va="top")

    # for ax in [ax1, ax2, ax3, ax4, ax5]:
    #     ax.set_xlim(100, 200)

    ax_theta.set_title(r"context $\theta_t$")
    ax_s.set_title(r"state $s_t$, cue $x_t$")

    # figlegend to the left of figure using figlegend

    # plt.figlegend(loc="outside center left")





    # get most important neurons
    if show_observer and tape.observer_state is not None:

        hat_s_obs = tape.observer_state.s_hat
        hat_theta_obs = tape.observer_state.th_hat

        hat_theta_var_obs = get_theta_var_obs(tape) if get_theta_var_obs is not None else tape.observer_state.th_hat_var
        hat_theta_var_act = get_theta_var_act(tape) if get_theta_var_act is not None else tape.actor_state.th_hat_var


        ts = np.arange(tape.s.size)


        ax_theta.plot(ts, hat_theta_obs,  c="tab:orange", label=r"$\hat theta$ observer")
        ax_theta.fill_between(ts, hat_theta_obs - np.sqrt(hat_theta_var_obs), hat_theta_obs + np.sqrt(hat_theta_var_obs), alpha=.2, color="tab:orange")
        ax_s.plot(ts, tr_s(hat_s_obs), c="tab:orange", label=r"$\hat s$ observer")

        logger.info(f"observer: mean mse s: {mse_s:.4f}, mean mse theta: {mse_theta:.4f}")
        ax_dtheta.text(1.0, 1.0, ax_dtheta.texts[0].get_text() + "\n"
                    + f"observer:\nmse s: {mse_s:.4f}\nmse theta: {mse_theta:.4f}", transform=ax_dtheta.transAxes, ha="right", va="top")


        ax_theta_hat.plot(np.diff(hat_theta_obs), alpha=.5, ls='-', color="tab:orange", label=r"$\Delta \hat \theta$ observer")
    
        if tape.observer_state.vec_state is not None and neurons:
            ax_neurons = next(axes_iter)
            phi = tape.observer_state.vec_state[0]  # just the net state instead of the key
            
            plot_rasterplot(ax_neurons, np.abs(phi[1][:,0].T), norm=plt.Normalize(0, np.max(np.abs(phi[1][:,0].T))), cmap=plt.get_cmap("Greys"), axis_off=False, tsp=True)

            p = tape.observer._params
            phi = phi[1] # just h activity
            import jax

            w_s = p.w_s.squeeze()

            ws_abs = np.abs(w_s)
            isort_1 = np.flip(np.argsort(np.abs(ws_abs), axis=0))
            w_th_abs = np.abs(p.w_th)
            isort_2 = np.flip(np.argsort(np.abs(w_th_abs), axis=0))
            Phi_sorted_1 = np.abs(phi[:,isort_1])
            Phi_sorted_2 = np.abs(phi[:,isort_2])

            mse_s = np.mean(np.abs(tape.observer_state.s_hat - tape.s))
            mse_theta = np.mean(np.abs((tape.observer_state.th_hat_var - tape.theta)))

            w1_sorted = ws_abs[isort_1]
            w2_sorted = w_th_abs[isort_2]

            from matplotlib.colors import LogNorm, Normalize
            ts = np.arange(tape.s.size)

            n_nrn_show = 5
            norm_1 = Normalize(vmin=np.min(w1_sorted[:n_nrn_show]), vmax=np.max(w1_sorted[:n_nrn_show]))
            norm_2 = Normalize(vmin=np.min(w2_sorted[:n_nrn_show]), vmax=np.max(w2_sorted[:n_nrn_show]))

            if neurons:
                ax_phi_s = ax_s.twinx()
                # for i_n in np.random.permutation(np.arange(Phi_sorted_1.shape[-1]))[:n_nrn_show]:
                #     ax5.plot(ts, Phi_sorted_1[:,i_n],  alpha=0.3, color="k", lw=plt.rcParams['lines.linewidth']/4)

                for i_n in range(n_nrn_show):
                    phi_ = Phi_sorted_1[:,i_n] - np.mean(Phi_sorted_1[:,i_n])
                    phi_ /= np.max(np.abs(phi_))
                    ax_phi_s.plot(ts, phi_, alpha=norm_1(w1_sorted[i_n])*0.3, color="tab:red", lw=plt.rcParams['lines.linewidth']/1, label=r"relevant neurons $\hat s$")


                ax_phi_th = ax_theta.twinx()
                # for i_n in np.random.permutation(np.arange(Phi_sorted_2.shape[-1]))[:n_nrn_show]:
                #     ax1_.plot(ts, Phi_sorted_2[:,i_n],  alpha=0.3, color="k", lw=plt.rcParams['lines.linewidth']/4)
            
                for i_n in range(n_nrn_show):
                    phi_ = Phi_sorted_2[:,i_n] - np.mean(Phi_sorted_2[:,i_n])
                    phi_ /= np.max(np.abs(phi_))
                    ax_phi_th.plot(ts, phi_, alpha=norm_2(w2_sorted[i_n])*0.3, color="tab:red", lw=plt.rcParams['lines.linewidth']/1, label=r"relevant neurons $\hat theta$")



    ax = next(axes_iter)
    ax.cla()
    if tape.observer_state is not None:
        ax.plot(ts, hat_theta_var_act**0.5, label=r"$\sigma(\hat \theta)$", color="k", alpha=.5)

        ax.plot(ts, hat_theta_var_obs**.5, label=r"$\sigma(\hat \theta)$ observer", color="tab:orange", ls="-", alpha=.5)

        mse_std_theta = np.nanmean(np.abs(tape.actor_state.th_hat_var**.5 - hat_theta_var_obs**.5))
        ax.text(1.0, 1.0, f"mse std theta: {mse_std_theta:.4f}"
                , transform=ax.transAxes, ha="right", va="top")
        ax.legend(loc="lower right")


    ax_actor_state = next(axes_iter)
    actor_state = tape.actor_state.misc_state

    if actor_state is not None:
        if type(actor_state) != dict: actor_state = dict(actor_state=actor_state)
        handles, labels = [], []
        i_c = 0
        for k, v in actor_state.items():
            if v.ndim == 1:
                ax____ = ax_actor_state.twinx()
                l, = ax____.plot(ts, v, label=k, c=f"C{i_c}")
                ax____.legend(loc="lower right")
                handles.append(l)
                labels.append(k)
                i_c += 1
        ax_actor_state.legend(handles, labels, loc="lower right")




    fig.suptitle(f"actor [BLACK]: {tape.actor}" + f", observer [ORANGE]: {tape.observer}" if tape.observer else "")

    # get all handles
    handles, labels = [], []
    for ax in axes:
        if ax is not ax_neurons:
            h, l = ax.get_legend_handles_labels()
            handles += h
            labels += l
    # fig.legend(handles, labels, loc='outside center right')
    return fig, axes

def plot_angle_std(ax, x0, y0, dx, dy, dx_std, dy_std, radius=None, std_mode="std", N=None):

    theta_mean = np.arctan2(dy, dx) * (180 / np.pi)

    theta_plus = np.arctan2(dy + dy_std, dx + dx_std) * (180 / np.pi)
    theta_minus = np.arctan2( dy - dy_std, dx - dx_std) * (180 / np.pi)
    theta_std = np.abs((theta_plus - theta_minus) / 2) / (N**.5 if std_mode == "ste" else 1.)

    radius = (dx**2 + dy**2)**.5 if radius is None else radius

    fov = Wedge((x0, y0), radius, theta_mean - theta_std, theta_mean + theta_std, fill=True, edgecolor='blue', color="orange", alpha=.8, zorder=-10)

    ax.add_artist(fov)

def plot_agent_comparison(agent_tapes, thetas, axes=None, num_chunks=5, use_sem=False):
    """
    Plot comparison of agents' reward rate performance.
    Top panel: maximum reward rate vs theta (curves).
    Bottom panel: average max reward rate across thetas as bar chart.

    Parameters:
        agent_tapes: dict mapping agent name to a tape object augmented by evaluate_actions.
        thetas: list or array of theta values corresponding to tape.reward lists.
        axes: optional tuple (ax_top, ax_bottom) of matplotlib axes. If None, creates a new figure and axes.
        num_chunks: number of chunks to split data for computing chunk-based reward rates.

    Returns:
        ax_top, ax_bottom: matplotlib Axes objects.
    """
    # create axes if not provided
    if axes is None:
        fig, (ax_top, ax_bottom) = plt.subplots(2, 1)
    else:
        ax_top, ax_bottom = axes
    # default color cycle
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    agent_names = [f'{tape.actor}' for tape in agent_tapes]
    avg_rates = []
    bottom_errs = []
    # compute max reward rates per theta for each agent
    for idx, tape in enumerate(agent_tapes):
        rates = []
        errs = []
        for j in range(len(thetas)):
            # data for this theta
            rew = np.array(tape.reward[j])
            dt = np.array(tape.time_delta[j]) - T_ACT_CORR
            # raw per-sample rates
            raw_rates = rew / dt
            # split into chunks
            rew_chunks = np.array_split(rew, num_chunks)
            dt_chunks = np.array_split(dt, num_chunks)
            chunk_rates = []
            for r_chunk, d_chunk in zip(rew_chunks, dt_chunks):
                total_time = d_chunk.sum()
                rate = r_chunk.sum() / total_time if total_time > 0 else np.nan
                chunk_rates.append(rate)
            # error for top panel
            if use_sem:
                err_j = np.nanstd(chunk_rates)
            else:
                err_j = np.nanstd(raw_rates)
            errs.append(err_j)
            # record maximum chunk-based rate
            rates.append(np.nanmax(chunk_rates))
        rates = np.array(rates)
        errs = np.array(errs)
        # plot on top panel with errorbars
        ax_top.errorbar(thetas, rates, yerr=errs, fmt='-o', label=f'{tape.actor}', color=colors[idx % len(colors)], capsize=5)
        # average and error for bottom panel
        avg_rate = np.nanmean(rates)
        avg_rates.append(avg_rate)
        if use_sem:
            bottom_errs.append(np.nanstd(rates) / np.sqrt(len(rates)))
        else:
            bottom_errs.append(np.nanstd(rates))
    # configure top panel
    ax_top.set_xlabel('Theta')
    ax_top.set_ylabel('Max Reward Rate')
    ax_top.legend()
    # bottom panel bar chart - sort agents by reward rate
    sorted_indices = np.argsort(avg_rates)[::-1]  # descending order
    sorted_agent_names = [agent_names[i] for i in sorted_indices]
    sorted_avg_rates = [avg_rates[i] for i in sorted_indices]
    sorted_errs = [bottom_errs[i] for i in sorted_indices]

    x = np.arange(len(sorted_agent_names))
    # bottom panel bar chart with errorbars
    ax_bottom.bar(x, sorted_avg_rates, yerr=sorted_errs, capsize=5, color=[colors[sorted_indices[i] % len(colors)] for i in range(len(sorted_agent_names))])
    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(sorted_agent_names)
    ax_bottom.set_xlabel('Agent')
    ax_bottom.set_ylabel('Average Max Reward Rate')
    ax_bottom.dataLim.y1 = np.max(avg_rates)
    ax_bottom.dataLim.y0 = np.min(avg_rates)
    ax_bottom.autoscale_view()
    return ax_top, ax_bottom
