from enzyme.src.main.run_simulation import run_simulation; import torch; 
from enzyme.src.network.Actor_Critic import Actor_Critic;  
from enzyme.src.mouse_task.mouse_task import mouse_task_; 
import bz2; import pickle; import _pickle as c; 
from enzyme.src.mouse_task.data_structures import cage_data_struct
import numpy as np;     import pylab as plt
from tqdm import tqdm

cuda = 'cuda:1' 
mode = 'LSTM'                      # ['LSTM', 'RNN']
handmade = False
get_dynamics_of = 'actor'        # ['actor', 'critic']
subnets = "bayes_optim"                     # [None, 'bayes', 'bayes_optim', 'dynamics', 'factorized', 'factorized_optim']
lesion =  []                       # [None, 'INPUT', 'OUTPUT', 'FORGET', 'LTM', 'STM', 'LTM_bound']      # training with bound, testing without bound for OFC
hid_dim = 4
max_traj_steps = 24
give_ctx = False
inp_is_consec = False

train = False
train_recurrent = True
save_weights = False
load_weights = False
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
    'expansion' : None, 'pavlovian_bias' : False, 'lesion': lesion, 'handmade': handmade, 'subnets': subnets, 'argmax' : True, 'exp_ITI': exp_ITI, 'skip_storage' : False, 'memory_bias_alpha': .85,
    'use_vanilla_torch': False, 'train_recurrent' : train_recurrent, 'cost_of_action': 0}

optim_params = {'lr' : lr, 'alpha' : .99, 'eps' : 1e-5, 'weight_decay' : weight_decay, 'momentum' : momentum, 'centered' : True, 'lr_decay': .99} 
agent_params = dict(loss_params, **optim_params, **network_params)  
agent = Actor_Critic(**agent_params)
prefix = "LSTM_neg_0"

mouse_task_params = {'sim_ID' : 3, 'save_path' : save_path, 'act_dim' : act_dim, 'exp_mean': exp_mean, 'exp_max': exp_max,  'W4L': W4L, 'ITI_mean' : ITI_mean, 'ITI_PM' : ITI_PM, "prem_dur": 0, 'exp_ITI': exp_ITI,
        'store_tensors' : False, 'ignore_action' : False,  'give_ctx': give_ctx, 'inp_is_consec': inp_is_consec, 'plant_type' : 'random', 'end_NOGO': False, 'start_NOGO': True,
        'max_traj_steps': max_traj_steps, 'basis_on' : 'output', 'plant_prob': 0, 'neg_rew' : neg_rew, 'theta_traj' : None}
manager_params = {'training' : True, 'input': inp, 'skip_first_trial_rew': False, 'device' : device,  'skip_storage': False}  

eps = 5000
PGO_N = 20
"""Set up testing parameters"""
mouse_task_params['PGO_range'] = np.linspace(.1,.9,PGO_N)
mouse_task_params['plant_type'] = 'random'
mouse_task_params['ignore_action'] = False
mouse_task_params['start_NOGO'] = True
mouse_task_params['plant_prob'] = 0
mouse_task_params['episodes'] = eps
mouse_task_params['num_trials'] = 20
mouse_task_params['exp_min'] = 1
mouse_task_params['neg_rew'] = 0

"""run testing"""
manager_params['training'] = False
mouse_task_params['store_tensors'] = True
network_params['hid_dim'] = 4
network_params['subnets'] = "memory_bias"
agent_params = dict(loss_params, **optim_params, **network_params)  
agent = Actor_Critic(**agent_params)
prefix = "LSTM_neg_0"

mouse_task_params = {'sim_ID' : 3, 'save_path' : save_path, 'act_dim' : act_dim, 'exp_mean': exp_mean, 'exp_max': exp_max,  'W4L': W4L, 'ITI_mean' : ITI_mean, 'ITI_PM' : ITI_PM, "prem_dur": 0, 'exp_ITI': exp_ITI,
        'store_tensors' : False, 'ignore_action' : False,  'give_ctx': give_ctx, 'inp_is_consec': inp_is_consec, 'plant_type' : 'random', 'end_NOGO': False, 'start_NOGO': True, ''
        'max_traj_steps': max_traj_steps, 'basis_on' : 'output', 'plant_prob': 0, 'neg_rew' : neg_rew, 'theta_traj' : None}
manager_params = {'training' : True, 'input': inp, 'skip_first_trial_rew': False, 'device' : device,  'skip_storage': False}  

"""Set up testing parameters"""
mouse_task_params['PGO_range'] = np.linspace(.1,.9,PGO_N)
mouse_task_params['plant_type'] = 'random'
mouse_task_params['ignore_action'] = False
mouse_task_params['start_NOGO'] = True
mouse_task_params['plant_prob'] = 0
mouse_task_params['episodes'] = eps
mouse_task_params['num_trials'] = 20
mouse_task_params['exp_min'] = 1
mouse_task_params['neg_rew'] = 0
manager_params['training'] = False
mouse_task_params['store_tensors'] = True

alphs = [.85, .875, .9, .925, .95,.96, .97,.98, .99, .991, .992, .993, .994, .995]
corrs, last_corrs = [np.zeros((len(alphs), 20)) for _ in range(2)]
rates = np.zeros(len(alphs))

for i, a in enumerate(alphs):
    """run testing"""
    network_params['memory_bias_alpha'] = a
    agent_params = dict(loss_params, **optim_params, **network_params)  
    agent = Actor_Critic(**agent_params)
    testing_sim_params = dict(agent_params, **mouse_task_params, **manager_params)
    self = run_simulation(mouse_task_, testing_sim_params, agent, plot_episode = False)
    self.sim.plot_all_episodes(self)
    corrs[i, :] = self.sim.PGO_corr
    last_corrs[i, :] = self.sim.last_PGO_corr
    rates[i] = self.sim.rate_mu.mean()

network_params['subnets'] = "bayes_optim"
agent_params = dict(loss_params, **optim_params, **network_params)  
agent = Actor_Critic(**agent_params)
testing_sim_params = dict(agent_params, **mouse_task_params, **manager_params)
self = run_simulation(mouse_task_, testing_sim_params, agent, plot_episode = False)
self.sim.plot_all_episodes(self)
bayes_corrs = self.sim.PGO_corr
bayes_last_corrs = self.sim.last_PGO_corr
bayes_rates = self.sim.rate_mu.mean()


network_params['subnets'] = None
network_params['hid_dim'] = 100
net_filename =  "LSTM_neg_0_net.pth"
agent_params = dict(loss_params, **optim_params, **network_params)  
agent = Actor_Critic(**agent_params)
agent.load_state_dict(torch.load(save_path / str(f'{net_filename}'), map_location=torch.device(device)))

testing_sim_params = dict(agent_params, **mouse_task_params, **manager_params)
self = run_simulation(mouse_task_, testing_sim_params, agent, plot_episode = False)
self.sim.plot_all_episodes(self)
self.sim.run_PCA()
net_corrs = self.sim.PGO_corr
net_last_corrs = self.sim.last_PGO_corr
net_rates = self.sim.rate_mu.mean()


crossing_times = np.zeros(len(alphs))
for i in range(len(alphs)):
    crossing_times[i] = np.where(corrs[i]>last_corrs[i])[0][0]
bayes_crossing_times = np.where(bayes_corrs >bayes_last_corrs)[0][0]
net_crossing_times = np.where(net_corrs >net_last_corrs)[0][0]
fixed_rates = self.sim.fixed_thresh_rate.mean()

fig, ax = plt.subplots(2, 1, figsize = (5, 5), tight_layout = True)
ax[0].plot(np.array(alphs), rates, '-o', color = 'C3')
ax[0].axhline(net_rates, ls  = '-', color = 'k', linewidth = 2, alpha = .5)
ax[0].axhline(bayes_rates, ls  = '--', color = 'k', linewidth = 2, alpha = .5)
ax[0].axhline(fixed_rates, ls  = 'dotted', color = 'k', linewidth = 2, alpha = .5)
ax[0].set_title(r"$\langle \text{Reward Rate} \rangle_{\theta}$")
ax[0].set_xticks([])
ax[0].set_ylabel(r"$\frac{\text{Reward}}{\text{Time}}$")
ax[0].set_ylim([np.min(rates) * .99, bayes_rates * 1.01])
ax[0].set_xlim([None, 1])

ax[1].plot(np.array(alphs), crossing_times, '-o', color = 'C3')
ax[1].axhline(net_crossing_times, ls  = '-', color = 'k', linewidth = 2, alpha = .5)
ax[1].axhline(bayes_crossing_times, ls  = '--', color = 'k', linewidth = 2, alpha = .5)
ax[1].set_title(r"$\langle \text{Crossing Point} \rangle_{\theta}$")
ax[1].set_xlabel(r"$\alpha$")
ax[1].set_ylabel("Trial")
ax[1].set_ylim([np.min(crossing_times)-1, np.max(crossing_times)+1])
ax[1].set_xlim([None, 1])
ax[1].legend(["linear integrator", "network", "bayes", "fixed"])
plt.savefig("bayes_v_heuristic.svg")
plt.show()

data = {'alpha_rates': rates, 'alph_times': crossing_times, 'bayes_rates': bayes_rates, 'bayes_crossing_times': bayes_crossing_times, 'net_rates': net_rates, 'net_crossing_times': net_crossing_times, 'fixed_rates': fixed_rates}
np.savez('heuristic_rew_rate_data.npz', **data)
# loaded = np.load('heuristic_rew_rate_data.npz')
# data = {k: loaded[k] for k in loaded}