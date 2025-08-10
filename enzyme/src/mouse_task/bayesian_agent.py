import numpy as np; from tqdm import tqdm; import torch
        
class bayesian_independent():
    def __init__(self, device, factorize = False, ctx_approx = True, ITI_approx = True, memory_approx = False, memory_bias = False):
        self.trials_per_block = 20
        self.steps_per_trial = 25 
        self.memory_approx = memory_approx
        self.memory_bias = memory_bias
        self.ctx_approx = ctx_approx
        self.ITI_mean = 14
        self.ITI_PM = 10
        self.exp_mean = 10
        ITI_mean = self.ITI_mean
        ITI_PM = self.ITI_PM 
        if ITI_approx: 
            ITI_PM = 0
            ITI_mean = 1
        print(f"bayes ITI_mean = {ITI_mean} ITI PM = {ITI_PM}, trials_per_block = {self.trials_per_block}")
        print(f"ITI_approx = {ITI_approx}, ctx_approx = {ctx_approx}, memory_approx = {memory_approx}, memory_bias = {memory_bias}")
        
        self.factorize = factorize
        self.device = device

        self.trial_dur = 100
        self.bayes_resolution = 100
        self.delta_max = 2 * ITI_PM
        self.micro_N = 2 + ITI_mean + ITI_PM 
        self.min_leave_time = ITI_mean - ITI_PM - 1 
        self.max_leave_time = ITI_mean + ITI_PM

        self.action_tensor = torch.tensor([0, 1]).to(device)
        self.bayes_range = np.linspace(0, 1, self.bayes_resolution) 
        self.bayes_range_inds = np.arange(self.bayes_resolution)
        self.x_axis = np.arange(self.trial_dur)
        self.get_total_analytical_optim()
        self.init_distributional_vars()
        self.init_memory_buffer()
        
    def init_distributional_vars(self):
        self.joint_dist = np.ones((self.micro_N, self.bayes_resolution))                   # 0 = unsafe, 1 = safe, 2:28 = ITI 
        self.joint_dist = self.joint_dist/self.joint_dist.sum()
        self.T_r = np.eye(self.micro_N)
        self.T_r[0,0] = 0
        self.T_r[1,1] = 0
        self.T_r[2, 0] = 1
        self.T_r[2, 1] = 1
        
        binary = np.array([0,1])
        self.P_X__s_theta = np.zeros((self.micro_N, self.bayes_resolution, 2))                                                                                
        self.P_X__s_theta[:,:,:] = binary[None,:]*self.bayes_range[:,None] + (1-binary)[None:]*(1-self.bayes_range[:,None])       
        self.P_X__s_theta[1] = binary   
        self.P_X__s_theta = self.P_X__s_theta/self.P_X__s_theta.sum(-1, keepdims=True)
        
        """ factorizing """ 
        self.P_X__s_only = self.P_X__s_theta.mean(1)                                                                                 # dims: states x NOGO/GO 
        self.P_x__active_theta_only = self.P_X__s_theta.mean(0)                                                                             # dims: theta x NOGO/GO 
    
        self.T_s = np.zeros((self.micro_N, self.micro_N))
        self.T_s[0, 0] = 1 - 1/self.exp_mean
        self.T_s[0, -1] = 1

        self.T_s[1, 0] = 1/self.exp_mean
        self.T_s[1, 1] = 1

        self.ITI_leave_prob = np.ones(self.max_leave_time)
        for ITI_time in range(self.micro_N-3):        # i is state we transition to 
            if ITI_time < self.min_leave_time:
                self.ITI_leave_prob[ITI_time] = 0
            else:
                self.ITI_leave_prob[ITI_time] = 1/(self.max_leave_time - ITI_time)
            
            self.T_s[ITI_time+3, ITI_time+2] = 1 - self.ITI_leave_prob[ITI_time]
            self.T_s[0, ITI_time+2] = self.ITI_leave_prob[ITI_time]

        self.diag_inds = np.diag_indices(self.bayes_resolution)
        self.switch_prob =  1/(self.trials_per_block * self.steps_per_trial)
        self.T_theta = np.zeros((self.bayes_resolution, self.bayes_resolution))
        self.T_theta[:] = self.switch_prob / (self.bayes_resolution - 1)
        self.T_theta[self.diag_inds] = 1 - self.switch_prob
        self.T_theta = self.T_theta/self.T_theta.sum(0, keepdims=True)
    
    def bayes_forward(self, stim = None, act = None, rew = None):
        if self.memory_approx:
            return self.mem_forward(stim, act, rew)

        self.curr_stim = stim 
        self.curr_act = act 
        self.curr_rew = rew                
        if self.curr_act:
            self.joint_dist = self.T_r @ (self.r_mask(self.curr_rew) * self.joint_dist)
            self.joint_dist = self.joint_dist/self.joint_dist.sum()     
            
        self.update_joint()   
        p_state, belief_est, theta_est = self.to_estimates()
        if np.isnan(theta_est):
            print("THETA NAN OCCURED")
        if np.isnan(belief_est):
            print("STATE NAN OCCURED")
        return p_state[1], theta_est
        
    def to_estimates(self, eps = 1e-12):
        self.p_state = self.joint_dist.sum(-1)
        self.theta_est = (self.bayes_range[None, :] * self.joint_dist).sum()
        self.state_est = -np.log(1-np.clip(self.p_state[1], a_min = eps, a_max = 1-eps))
        return self.p_state, self.state_est, self.theta_est

    def update_joint(self, eps = 1e-12):
        if self.factorize: 
            """ EXPERIMENTAL alternative factorizing method """            
            # p = (1 - self.bayes_range) # self.joint_dist.sum(0)
            # self.sample_theta_ind = np.random.choice(self.bayes_range_inds, p = p/p.sum())
            # PX = self.P_X__s_theta[:, self.sample_theta_ind, self.curr_stim, None] * self.P_x__active_theta_only[None, :,self.curr_stim]
            """ EXPERIMENTAL alternative factorizing method """            
            PX = self.P_X__s_only[:,self.curr_stim, None] * self.P_x__active_theta_only[None, :,self.curr_stim]   
        else:
            PX = self.P_X__s_theta[:,:,self.curr_stim]            

        if self.ctx_approx:
            self.joint_dist = (self.T_s @ self.joint_dist)
            self.joint_dist = (self.T_theta @ self.joint_dist.T).T
        else:    
            self.get_ctx_T()
            
        self.joint_dist = PX * self.joint_dist 
        self.joint_dist = self.joint_dist/self.joint_dist.sum()    
    def r_mask(self, r):
        return np.array([[1-r, r] + [1-r]*self.max_leave_time]).T 

    def get_ctx_T(self):
        delta = 1/self.trials_per_block 
        self.T_theta[:] = delta / (self.bayes_resolution - 1)
        self.T_theta[self.diag_inds] = 1 - delta
        self.T_theta = self.T_theta/self.T_theta.sum(0, keepdims=True)   
        
        T_s =  self.T_s[0, 2:]
        ITI = self.joint_dist[2:]
        correction = (T_s @ (self.T_theta @ ITI.T).T) - (T_s @ ITI)
        self.joint_dist = self.T_s @ self.joint_dist 
        self.joint_dist[0] = self.joint_dist[0] + correction

    def flow_action(self, eps = 1e-12):
        if self.memory_approx:
            return self.mem_action()

        opt_LLH, opt_belief = self.theta_dist_to_optimal_thresh()
        p_state = np.clip(self.joint_dist.sum(-1), a_min = eps, a_max = 1 - eps)
        curr_LLH = -np.log(1-p_state[1])
        Q = curr_LLH - opt_LLH
        Q =  torch.from_numpy(np.array([-Q, Q])).to(self.device).float().squeeze(-1)
        action = curr_LLH >= opt_LLH 
        if action:
            return self.action_tensor[1, None], self.action_tensor, Q  
        return  self.action_tensor[0, None], 1 - self.action_tensor, Q

    def theta_dist_to_optimal_thresh(self, eps = 1e-12):
        denom = self.total_ana_acts + self.ITI_mean
        p_theta = self.joint_dist.sum(0)[:,None]       
        p_theta = p_theta/p_theta.sum()
        weighted_p_safe = (self.total_ana_rews*p_theta).sum(0)
        rew_rate = self.total_ana_rews/denom
        self.weighted_rew_rate = (p_theta*rew_rate).sum(0)
        self.opt_threshold = np.argmax(self.weighted_rew_rate) 
        opt_belief = weighted_p_safe[self.opt_threshold]
        opt_belief_log = -np.log(1-opt_belief)
        return opt_belief_log, opt_belief
 

    """ get optimal belief analytically"""             
    def get_total_analytical_optim(self):
        self.total_ana_acts, self.total_ana_rews = [np.zeros((self.bayes_resolution, self.trial_dur)) for _ in range(2)]
        for self.p_i, self.curr_PGO in enumerate(self.bayes_range):
            self.total_ana_acts[self.p_i], self.total_ana_rews[self.p_i] = self.ana_of_consec_GO()
        mean_belief = self.total_ana_rews.mean(0)
        self.total_ana_rew_rate = self.total_ana_rews/(self.total_ana_acts + self.ITI_mean)
        mean_rew_rate = (self.total_ana_rew_rate).mean(0)
        self.opt_avg_thresh = mean_belief[np.argmax(mean_rew_rate)]

    def ana_of_consec_GO(self):
        action_times, reward_prob = [np.zeros(self.trial_dur) for _ in range(2)]
        a = 1/self.exp_mean 
        b = (1-a) * self.curr_PGO 
        c = (1-a) * (1-self.curr_PGO)
        for j, x in enumerate(self.x_axis):           
            num_loop = sum([(b**k)*(x*a + c*(1+k)) for k in range(x)])
            denom_loop = sum([ c * (b**k) for k in range(x)])            
            num = x*(b**x) + num_loop
            denom = 1-denom_loop
            action_times[j] = num/denom 
            reward_prob[j] = 1 - (b**x)/denom
        return action_times, reward_prob


    """ MEMORY APPROXIMATION BASED POLICY """
    def mem_action(self):
        Q = self.mem_DV / 2
        Q = torch.from_numpy(np.array([-Q, Q]))
        Q = Q.to(self.device).float().squeeze(-1)
        action = self.mem_DV >= 1

        if action:
            return self.action_tensor[1, None], self.action_tensor, Q  
        return  self.action_tensor[0, None], 1 - self.action_tensor, Q

    def init_memory_buffer(self):
        self.max_mem = 40
        self.mem_range = 1 + np.arange(self.max_mem)
        self.a = 1/self.exp_mean                                                                                                                                                     # p(safe)
        self.a_0 = 1 - self.a                                                                                                                                             # 1 - p(safe)
        self.weights = np.ones((1, self.max_mem))                                                                                                                             # Dims: [ Free parameter X past m stimuli ] = [ Mem , Mem ]
        self.last_m_stim = np.zeros((self.max_mem, 1))                                                                                                       # initilalizations of several variables
        self.curr_PGO = self.known = self.unsafe =\
        self.curr_n = self.acting = self.mem_DV = self.count = 0
        self.PGO_trace = .5
    
    def mem_forward(self, stim = None, act = None, rew = None):
        self.stim_1 = stim 
        self.acting = act 
        self.R = rew     

        self.update_n()                                                                                                                                                   # update number of consecutive gos
        self.update_b_c()    
        self.Estimation_step()                                                                                                                                        # perform estimation of parameters

        self.unsafe += 1
        self.known = np.clip(self.known + 1, a_min = None, a_max = self.max_mem - 1)                                                                                  # clamp the number of known steps by the maximum free param

        ind = np.argmin(np.abs(self.bayes_range - self.curr_PGO))
        approx_rew_rate = self.total_ana_rew_rate[ind]
        self.slope = 1/np.argmax(approx_rew_rate)

        if stim and not act:
            self.count += 1
            self.mem_DV += self.slope         
            # self.mem_DV = self.count * self.slope
        else:
            self.count = self.mem_DV = 0
        return self.mem_DV, self.curr_PGO[0][0]

    def update_n(self):
        self.curr_n = np.minimum(self.known, self.curr_n)                                                                                                                 # cap consec GOs by last known
        self.curr_n = (1-self.acting)*self.stim_1*(self.curr_n + 1)                                                                                                       # increment if curr GO
        self.curr_n = np.minimum(self.max_mem, self.curr_n)                                                                                                    # cap consec GOs by free param (usually mem size)
        
    def update_b_c(self):     
        self.b = self.a_0*self.curr_PGO                                                                                                   # use curr estimate of PGO 
        self.b_n = (self.b**self.curr_n)                                                                                                                                  # b^n
        self.b_0 = 1 - self.b                                                                                                                                             # 1 - b
        self.b_n_0 = 1 - self.b_n                                                                                                                                         # 1 - b^n 
        self.b_sum_to_n_min_1 = self.b_n_0 / self.b_0                                                                                                                     # sum over i from 0 -> n-1 of b^i = (1-b^n) / (1-b)
        n_min_k = np.maximum(0, self.curr_n - (self.mem_range[None,:]-1))                                                                                                    # create vector of n, n-1, n-2 .... 0 
        self.b_k_min_n = self.b**(n_min_k) - self.b**self.curr_n                                                                                                          # subtract b^n from sum through all possible consec GOs 
        self.c = self.a_0*self.b_0                                                                                                                                        # (1-a) * (1-b)
    
    def Estimation_step(self):
        self.last_m_stim = np.roll(self.last_m_stim, axis = 0, shift = 1)
        self.last_m_stim[0] = self.stim_1
        self.update_weights()                                                                                  # Update weights         
        self.standard_estimate()
        if not self.stim_1 or self.acting:                                                                                                                                     # If NOGO or action 
            self.known = 0                                                                                                                                                # all states are known, reset known index to 0                                                                                                              # Check if reward was recieved at curr trial 

    def standard_estimate(self):
        stim_weights, prior_weights = self.normalize_weights()                                     # normalize weights 
        PGO_update = stim_weights @ self.last_m_stim                                                           # weighted avg of last m stim: [Mem , Mem ] X [ Mem ] = [ Mem ], is PGO update for each value of free paramter (e.g. memory duration)
        PGO_prior = prior_weights * self.curr_PGO                                          # remainder of weight put into current prior
        self.curr_PGO = PGO_update + PGO_prior                                         # Update curr estimate (weighted average) of PGO 
        
        ##### biased est 
        if self.memory_bias:
            # self.curr_PGO = self.last_m_stim.mean(0, keepdims=True)
            # alpha = .9 # optim .983
            a = self.memory_bias_alpha
            self.PGO_trace = self.PGO_trace * a + (1-a) *  self.last_m_stim[0, :,None]

            self.curr_PGO = self.PGO_trace
        ##### biased est 

    def update_weights(self):
        self.weights = np.roll(self.weights, 1)                                                     # Shift weights to preserve weights after last known
        self.weights[:, 0] = 0                                                                      # Set first weight to 0 as default
        num = self.b_k_min_n                                                                        # Action + reward case numerator 
        denom = self.b_n_0                                                                          # Action + reward case denominator 
        if not self.acting:                                                                         # If no action
            b_0_b_n = (self.b_0*self.b_n )                                                          # (1-b) * b^n 
            num = b_0_b_n + self.a*num                                                              # No action case numerator 
            denom = b_0_b_n + self.a*denom                                                          # No action case denominator 
        W = num/(1e-12+denom)
        if not self.stim_1 or (self.acting and not self.R):                                         # If NOGO or action and no reward
            self.unsafe = 0                                                                         # Current state is unsafe, reset unsafe index to 0 
        W[:, self.unsafe:] = 1                                                                      # Update weights from last known unsafe to be 1 
        self.weights[:, :self.known + 1] =  W[:, :self.known + 1]                                   # update unsafe probabilities up to where already known 
                
    def normalize_weights(self):
        prior_weights = (1 - self.weights).sum(-1)                                                  # prior weight comes from any weights less than 1
        return self.weights/self.max_mem, prior_weights/self.max_mem  
    
    def norm_by_sum(self, A, dim):
        return A / A.sum(dim, keepdims = True)   
