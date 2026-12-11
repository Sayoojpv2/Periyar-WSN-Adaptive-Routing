function cfg = wsn_config()
% WSN_CONFIG Settings for the Periyar 2024 twelve-station simulation.
    cfg.root = fileparts(fileparts(mfilename('fullpath')));
    cfg.workbook = fullfile(cfg.root, 'data', 'input', 'Periyar_Water_Quality_2024_Merged_Single_Sheet.xlsx');
    cfg.workbookSHA256 = 'd273da6e673e4abd32dd566c17a964e5457ca80c96610bb4cf714f53bf66520e';
    cfg.stationCodes = ["AMR","FAP","KUT","ELF","MUT","VET","IRE","FAU","BIN","SUC","CMRL","TCC"];
    cfg.numNodes = numel(cfg.stationCodes);
    cfg.sensingNodes = 1:cfg.numNodes;
    cfg.numRounds = 500;
    cfg.scheduleRounds = 500;
    cfg.budgetHorizonRounds = 1000; % retain the V2 RL-extension energy-budget horizon
    cfg.seeds = 42:46;
    cfg.reuseTabularRun = true; % exact alias: no second measurement of runtime
    cfg.learnerOptions = struct(); % defaults frozen before evaluation
    cfg.learners = {'tabularQ', 'doubleQ', 'doubleDQN', 'duelingDoubleDQN', 'sarsa', 'sac'};
    cfg.learnerLabels = {'Tabular Q-learning', 'Double Q-learning', 'Double DQN', 'Dueling DDQN', 'SARSA', 'Discrete SAC'};
end
