from enzyme.src.main.run_simulation import run_simulation; import torch; 
from enzyme.src.network.Actor_Critic import Actor_Critic;  
from enzyme.src.mouse_task.mouse_task import mouse_task_; 
import bz2; import pickle; import _pickle as c; 
from enzyme.src.mouse_task.data_structures import cage_data_struct
import numpy as np;     import pylab as plt


import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_1samp, ttest_rel, zscore

def manage_data_storage(manager = None, operation = None, path = None, name = None):
    if operation == 'save_behavior':
        data = manager.data.to_dictionary()   
        with bz2.BZ2File(path + name + '.pkbz2', 'w' , compresslevel = 1) as f: 
            c.dump(data, f) 

    elif operation == 'save_matlab':
        manager.data.remove_tensors()
        data = manager.data.to_dictionary()   
        with open(path + name + '.pickle', 'wb') as f: 
            pickle.dump(data, f)    

    elif operation == 'load_pickle':
        with open(path + name + '.pickle', 'rb') as f: 
            data = c.load(f)
        manager.data.from_dictionary(data)
#        manager.sim.preprocess_data(manager)

    elif operation == 'load_pkbz':
        data = c.load(bz2.BZ2File(path + name + '.pkbz2', 'rb'))
        manager.data.from_dictionary(data)
        manager.sim.preprocess_data(manager)

cuda = 'cuda:1' 
mode = 'LSTM'                      # ['LSTM', 'RNN']
handmade = False
get_dynamics_of = 'actor'        # ['actor', 'critic']
subnets = None                     # [None, 'bayes', 'bayes_optim', 'dynamics', 'factorized', 'factorized_optim']
lesion =  []                       # [None, 'INPUT', 'OUTPUT', 'FORGET', 'LTM', 'STM', 'LTM_bound']      # training with bound, testing without bound for OFC
hid_dim = 100
max_traj_steps = 24
give_ctx = False
inp_is_consec = False

train = False
train_recurrent = True
save_weights = False
load_weights = True
pretrained = None 
inp = 'one_hot'
discount =  .5 #.7, .5
lr = .0005 
neg_rew =  -3  

exp_ITI = False
exp_mean = 10
ITI_mean = 15
ITI_PM = 10 
exp_max = 50
W4L = 100 

act_dim = 2
momentum =  1e-3
ent_bonus = .05
value_beta = .01
weight_decay = 1e-3
if inp == 'one_hot':
    inp_dim = 5 
if inp == 'raw' or inp == 'diff':
    inp_dim = 3
inp_dim = inp_dim + give_ctx
from enzyme import PRJ_ROOT
device = cuda if torch.cuda.is_available() else 'cpu'
print(f"device = {device}")
save_path = PRJ_ROOT / str('Data/')

loss_params = {'discount' : discount, 'B_val' : value_beta, 'B_ent': ent_bonus, 'decrease_entropy' : False}
network_params = {'inp_dim': inp_dim, 'hid_dim' : hid_dim, 'act_dim' : act_dim, 'device' : device, 'mode' : mode, 'get_dynamics_of' : get_dynamics_of, 'mechanistic': None,
    'expansion' : None, 'pavlovian_bias' : False, 'lesion': lesion, 'handmade': handmade, 'subnets': subnets, 'argmax' : False, 'exp_ITI': exp_ITI, 'skip_storage' : False,
    'use_vanilla_torch': False, 'train_recurrent' : train_recurrent, 'cost_of_action': 0}

optim_params = {'lr' : lr, 'alpha' : .99, 'eps' : 1e-5, 'weight_decay' : weight_decay, 'momentum' : momentum, 'centered' : True, 'lr_decay': .99} 
agent_params = dict(loss_params, **optim_params, **network_params)  
agent = Actor_Critic(**agent_params)
eps = 200
trials = 20
N = eps * trials 
reps = 10

pre = np.empty(reps, dtype = object)
post = np.empty(reps, dtype = object)
time = np.empty(reps, dtype = object)
pgo = np.empty(reps, dtype = object)
choice = np.empty(reps, dtype = object)

for r in range(reps):
    prefix = f"LSTM_neg_{r}"

    if load_weights:
        net_filename = prefix + '_net.pth'    
        agent.load_state_dict(torch.load(save_path / str(f'{net_filename}'), map_location=torch.device(device)))

    mouse_task_params = {'sim_ID' : 3, 'save_path' : save_path, 'act_dim' : act_dim, 'exp_mean': exp_mean, 'exp_max': exp_max,  'W4L': W4L, 'ITI_mean' : ITI_mean, 'ITI_PM' : ITI_PM, "prem_dur": 0, 'exp_ITI': exp_ITI,
            'store_tensors' : False, 'ignore_action' : False,  'give_ctx': give_ctx, 'inp_is_consec': inp_is_consec, 'plant_type' : 'random', 'end_NOGO': False, 'start_NOGO': True,
            'max_traj_steps': max_traj_steps, 'basis_on' : 'output', 'plant_prob': 0, 'neg_rew' : neg_rew, 'theta_traj' : None}
    manager_params = {'training' : True, 'input': inp, 'skip_first_trial_rew': False, 'device' : device,  'skip_storage': False}  

    """Set up testing parameters"""
    mouse_task_params['PGO_range'] = np.linspace(.1,.9,10)
    mouse_task_params['plant_type'] = 'random'
    mouse_task_params['ignore_action'] = False
    mouse_task_params['start_NOGO'] = True
    mouse_task_params['plant_prob'] = 0
    mouse_task_params['episodes'] = eps
    mouse_task_params['num_trials'] = trials
    mouse_task_params['exp_min'] = 1
    mouse_task_params['neg_rew'] = 0

    """run testing"""
    manager_params['training'] = False
    mouse_task_params['store_tensors'] = True
    testing_sim_params = dict(agent_params, **mouse_task_params, **manager_params)
    testing = run_simulation(mouse_task_, testing_sim_params, agent, plot_episode = True)
    testing.sim.plot_all_episodes(testing)

    testing.sim.preprocess_data(manager = testing, skip_bayes_full = False)
    testing.sim.run_PCA()
    self=testing.sim

    self.get_indices(cross_validation=None, full_prep=True)

    N = len(self.trial_inds)
    G = self.input_flat[1]
    T = self.time_in_trial
    P = self.PGO_flat

    pre_, post_, time_, pgo_, choice_ =\
        [np.empty(N, dtype = object) for _ in range(5)]
    for n in range(N):
        s = self.cum_starts[n]
        a = self.cum_acts[n] + 1
        l = self.nogs[n]
        nog = self.cum_nogs[n]
        dur = self.acts[n].astype(int)+1
        z = np.zeros(dur)
        pre_[n], post_[n], time_[n], pgo_[n], choice_[n] = [z.copy() for _ in range(5)]

        trial_stim = G[s:a]
        for step in range(dur):    
            pre_[n][step] = pre_[n][step-1]
            consec = post_[n][step] = post_[n][step-1]
            if trial_stim[step]:
                post_[n][step] += 1 
            else:
                pre_[n][step] += consec 
                post_[n][step] = 0

        # pre_[n] = G[s:a].cumsum()
        # post_[n][l:] = G[nog:a].cumsum()
        time_[n] = T[s:a]
        pgo_[n] = P[s:a]
        choice_[n][-1] = 1
    pgo[r] = np.hstack(pgo_)
    pre[r] = np.hstack(pre_)
    post[r] = np.hstack(post_)
    time[r] = np.hstack(time_)
    choice[r] = np.hstack(choice_)

# ==== INPUT: your data arrays ====
# Each is np.array of shape (n_agents,), with each element a 1D array of trials
# choice, pgo, pre, post, time = ...


n_agents = len(choice)
predictors = ['pre', 'post', 'time', 'pgo']
colors    = ['C0', 'C1', 'goldenrod', 'purple']

# ==== Run GLMs and collect t-values ====
tvals = []

for agent_id in range(n_agents):
    df = pd.DataFrame({
        'choice': choice[agent_id],
        'pgo':    pgo[agent_id],
        'pre':    pre[agent_id],
        'post':   post[agent_id],
        'time':   time[agent_id]
    })

    try:
        for col in predictors:
            df[col] = zscore(df[col].astype(float))

        model = smf.glm('choice ~ pre + post + time + pgo',
                        data=df, family=sm.families.Binomial()).fit()
        t_series = model.tvalues[predictors]
        tvals.append(t_series)

    except Exception as e:
        print(f"Agent {agent_id} failed: {e}")
        tvals.append(pd.Series([np.nan]*len(predictors), index=predictors))

tval_df = pd.DataFrame(tvals)

means = tval_df.mean()
sems  = tval_df.sem()
x = np.arange(len(means))
xlabels = ["Pre-\n"+r"$\mathit{nogo}$", "Post-\n" + r"$\mathit{nogo}$", 'Time', r'$\theta$']
colors  = ['#3966ad', '#de8046', '#ccb900', '#71008b']

sns.set(style = 'ticks', font_scale=1.3, rc={"axes.edgecolor":"0.15","axes.linewidth":1.3})

fig, ax = plt.subplots(figsize=(3.5, 4))

# Thin bars
bar_width = 0.6
bars = ax.bar(x, means, color=colors, width=bar_width, edgecolor='k', linewidth=1.1, zorder=2)

# Error bars
ax.errorbar(x, means, yerr=sems, fmt='none', ecolor='k', elinewidth=2.2, capsize=8, zorder=8)

# Horizontal line at 0
ax.axhline(0, ls='--', color='gray', lw=1.1, zorder=1)

# Individual t-test stars
for i, predictor in enumerate(tval_df.columns):
    from scipy.stats import ttest_1samp
    y = tval_df[predictor].dropna().values
    tval, pval = ttest_1samp(y, 0)
    star = 'n.s.' if pval > 0.05 else '***' if pval < 0.001 else '**' if pval < 0.01 else '*'
    neg = 0 if tval > 0 else -30
    y_offset = means[i] + sems[i] + 2.6 + neg
    ax.text(x[i], y_offset, star, ha='center', va='bottom', fontsize=15)

# Paired t-test bracket
from scipy.stats import ttest_rel
pre_vals  = tval_df['pre'].dropna()
post_vals = tval_df['post'].dropna()
paired_idx = pre_vals.index.intersection(post_vals.index)
pre_vals  = pre_vals.loc[paired_idx]
post_vals = post_vals.loc[paired_idx]
tval, pval = ttest_rel(pre_vals, post_vals)
star = 'n.s.' if pval > 0.05 else '***' if pval < 0.001 else '**' if pval < 0.01 else '*'
y_bracket = max(means[['pre','post']] + sems[['pre','post']]) + 40
h = 3
x1, x2 = 0, 1
ax.plot([x1, x1, x2, x2], [y_bracket, y_bracket+h, y_bracket+h, y_bracket], color='k', lw=1.3, zorder=7)
ax.text((x1+x2)/2, (y_bracket+h + 2), star, ha='center', va='bottom', fontsize=14)

# X-labels, increased padding
ax.set_xticks(x)
ax.set_xticklabels(xlabels, rotation=0, ha='center', fontsize=10)
ax.tick_params(axis='x')  # label padding here

# Professional y-label and title
ax.set_ylabel("$t$-Statistic (mean ± SEM)", fontsize=10)
ax.set_title(f"Networks (n={n_agents})", fontsize=10, pad=12)
# ax.set_xlim(-0.5, len(means)-0.5)
ax.set_ylim(-100,150)
ax.tick_params(axis='y', labelsize=10)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('net_GLM.svg', format='svg', bbox_inches='tight')
plt.show()

