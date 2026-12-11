function G = final_graph_specs()
% FINAL_GRAPH_SPECS Fixed research comparison groups and order.
    baseline = {'LEACH','DEEC','PEGASIS','RL-Hybrid'};
    legacy = {'Tabular Q-learning','Double Q-learning','Double DQN','Dueling DDQN'};
    guide = {'Tabular Q-learning','Double DQN','SARSA','Discrete SAC'};
    allLearners = [legacy,{'SARSA','Discrete SAC'}];
    G = {
        'G1_Conventional_vs_RL_Hybrid', 'Conventional routing and RL-Hybrid', baseline
        'G2_LEACH_vs_RL_LEACH', 'LEACH and RL-LEACH', {'LEACH','RL-LEACH'}
        'G3_DEEC_vs_RL_DEEC', 'DEEC and RL-DEEC', {'DEEC','RL-DEEC'}
        'G4_PEGASIS_vs_RL_PEGASIS', 'PEGASIS and RL-PEGASIS', {'PEGASIS','RL-PEGASIS'}
        'G5_RL_Hybrid_vs_RL_Extensions', 'RL-Hybrid and the three RL extensions', {'RL-Hybrid','RL-LEACH','RL-DEEC','RL-PEGASIS'}
        'G6_Q_Learning_Methods', 'RL-Hybrid | Original four learning methods', legacy
        'G7_Guide_Learner_Comparison', 'RL-Hybrid | Guide comparison', guide
        'G8_All_Six_Learners', 'RL-Hybrid | All six learning methods', allLearners
        'G9_Compute_and_Resources', 'RL-Hybrid | Computation and resources', allLearners
    };
end
