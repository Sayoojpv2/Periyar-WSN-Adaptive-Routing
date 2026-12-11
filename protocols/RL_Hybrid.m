function res = RL_Hybrid(wsn_env, lq_history, success_history, seed, app_workload)
% RL_HYBRID Proposed router with its original tabular Q-learning policy.
% The comparison uses this same environment and policy for its tabular entry.
    res = RL_Hybrid_LearnerComparison(wsn_env, lq_history, success_history, seed, app_workload, 'tabularQ');
end
