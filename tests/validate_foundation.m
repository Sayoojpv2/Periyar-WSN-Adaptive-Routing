function validate_foundation()
% VALIDATE_FOUNDATION Read-only workbook checks and short, in-memory routing tests.
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'utils'),fullfile(root,'simulation'),fullfile(root,'protocols'));
    cfg = wsn_config();
    [T,I] = load_periyar_2024(cfg);
    W = create_periyar_workload(T,cfg);
    assert(strcmp(I.sha256,cfg.workbookSHA256) && I.records == 3276 && I.parameterCount == 31);
    assert(isequal(unique(T.MonthNumber).',1:12) && isequal(unique(T.NodeID).',1:12));
    assert(all(T.NodeCode == reshape(cfg.stationCodes(T.NodeID),[],1)));
    bdl = T.Status == "BDL";
    assert(nnz(bdl) == 415 && all(T.Value(bdl) == 0) && all(T.OriginalStatus(bdl) == "Below detection limit"));
    absent = T.Status == "missing" | T.Status == "invalid";
    assert(nnz(absent) == 842 && all(isnan(T.Value(absent))));
    assert(all(T.Status(T.MonthNumber == 7 & ismember(T.OriginalStatus,["N","G"])) == "missing"));
    [values,status] = normalize_water_quality_results([0 NaN NaN NaN 0 NaN], ...
        ["Measured","Below detection limit","Instrument unavailable","Blank","Below detection limit","G"], ...
        ["","BDL","**","","BDL","G"]);
    assert(isequaln(values,[0 0 NaN NaN NaN NaN]));
    assert(isequal(status,["measured","BDL","missing","missing","invalid","missing"]));
    assert(W.totalAvailableDataReports == 5754 && W.totalScheduledReports == 6000);
    assert(isequal(W.monthWindows,[1 41;42 83;84 125;126 166;167 208;209 250; ...
        251 291;292 333;334 375;376 416;417 458;459 500]));
    assert(all(W.offeredPerRound(251:291) == 6) && all(W.offeredPerRound([1:250 292:500]) == 12));
    assert(all(isnat(T.SamplingDate(T.MonthNumber == 10))));
    assert(all(W.sourceMonth(W.round_obs{376}) == "2024-10") && all(isnat(W.sourceDates(W.round_obs{376},:)),'all'));
    assert(isequal(W.sourceRows(W.round_obs{1},:),W.sourceRows(W.round_obs{2},:)));
    [found,rowIndex] = ismember(W.sourceRows(:),T.WorksheetRow);
    assert(all(found) && all(T.Status(rowIndex) == "measured"));
    assert(isequal(T.Value(rowIndex),W.measurements(:)));
    fprintf('PASS workbook, normalization, station/month mapping and provenance (5754 offers)\n');

    cfg.numRounds = 15;
    cfg.seeds = 42;
    W = create_periyar_workload(T,cfg);
    assert(W.totalAvailableDataReports == 180 && all(W.monthOfRound == 1));
    savedRNG = rng;
    [env,quality,success] = generate_scenario(42,cfg);
    [again,repeatedQuality,repeatedSuccess] = generate_scenario(42,cfg);
    [other,otherQuality,otherSuccess] = generate_scenario(43,cfg);
    assert(isequal(savedRNG,rng) && isequal(env,again));
    assert(isequal(quality,repeatedQuality) && isequal(success,repeatedSuccess));
    assert(isequal(size(success),[12 13 15]) && all(diff(env.X)>0));
    assert(isequal([env.riverLength env.riverWidth env.BS_X env.BS_Y],[600 50 600 25]));
    assert(env.initialEnergy == 2 && env.packetSize == 4000);
    streams = [env.randomStreams.geometrySubstream env.randomStreams.channelSubstream ...
        other.randomStreams.geometrySubstream other.randomStreams.channelSubstream];
    assert(numel(unique(streams)) == 4);
    assert(~isequal(quality(:,:,2:end),otherQuality(:,:,1:end-1)));
    assert(~isequal(success(:,:,2:end),otherSuccess(:,:,1:end-1)));
    channelFixture(env,quality,success);
    channelFixture(other,otherQuality,otherSuccess);
    fprintf('PASS station-order placement, dimensions, repeatability and independent channel substreams\n');

    radioFixture(env);
    metricsFixture(env);
    fprintf('PASS full-bundle feasibility at relay and sink, hop delay and metric denominators\n');

    cfg.reuseTabularRun = false;
    R = run_experiment('',cfg);
    expected = {'LEACH','DEEC','PEGASIS','RL-LEACH','RL-DEEC','RL-PEGASIS','RL-Hybrid', ...
        'Tabular Q-learning','Double Q-learning','Double DQN','Dueling DDQN','SARSA','Discrete SAC'};
    assert(isequal({R.protocols.name},expected) && all(R.tabularQEqualsRLHybrid));
    assert(isequal(R.environments,env));
    for p = R.protocols
        assert(isequal(size(p.nodeEnergy),[1 12 15]));
        assert(isequal(p.offeredPerRound,W.offeredPerRound));
        assert(all(p.generatedPerRound == p.attemptedPerRound+p.unattemptedPerRound));
        assert(all(p.attemptedPerRound == p.deliveredPerRound+p.lostPerRound));
        assert(p.energyClosureError < 1e-8);
    end
    bundleDelayFixture(env);
    fprintf('PASS all thirteen entries, per-round conservation, common workload and end-to-end bundle delay\n');

    tabular = RL_Hybrid(env,[],success,42,W);
    modified = success;
    modified(:,:,8:end) = ~modified(:,:,8:end);
    laterChanged = RL_Hybrid(env,[],modified,42,W);
    before = tabular.decisionLog(:,1) < 8;
    beforeChanged = laterChanged.decisionLog(:,1) < 8;
    assert(isequaln(tabular.decisionLog(before,:),laterChanged.decisionLog(beforeChanged,:)));
    assert(isequal(tabular.residualEnergyHistory(:,1:7),laterChanged.residualEnergyHistory(:,1:7)));
    assert(isequal(tabular.deliveredPerRound(1:7),laterChanged.deliveredPerRound(1:7)));
    assert(isequal(size(tabular.finalQ),[6561 156]) && numel(tabular.actionSelectionCounts)==13);
    assert(all(tabular.decisionLog(:,4) >= 1 & tabular.decisionLog(:,4) <= 13));
    flags = struct2cell(RL_Hybrid_LearnerComparison('selftest'));
    flags = flags(cellfun(@islogical,flags));
    assert(~isempty(flags) && all(cellfun(@(x) isscalar(x) && x,flags)));
    options = struct('warmup',32,'capacity',128,'targetEvery',8);
    for learner = {'doubleDQN','duelingDoubleDQN'}
        nn = RL_Hybrid_LearnerComparison(env,[],success,42,W,learner{1},options);
        assert(nn.dqnConfig.nIn == 129 && nn.dqnConfig.nOut == 13);
        assert(nn.gradientSteps > 0 && nn.targetSyncs == floor(nn.gradientSteps/8) && nn.targetSyncs > 0);
        assert(nn.gradientSteps == nn.learnerTransitions-options.warmup+1);
        params = struct2cell(nn.finalNet);
        assert(all(cellfun(@(x) all(isfinite(x),'all'),params)));
        fprintf('PASS %s replay and optimizer (%d updates, %d target copies)\n', ...
            learner{1},nn.gradientSteps,nn.targetSyncs);
    end
    fprintf('PASS causal prefix, 12-node table/action shapes, DDQN target, masking and gradient fixtures\n');
    fprintf('All V3 foundation checks passed. No artifacts written.\n');
end

function channelFixture(env,probability,success)
    n = env.numNodes;
    stream = RandStream(env.randomStreams.generator, 'Seed',env.randomStreams.seed);
    stream.Substream = env.randomStreams.channelSubstream;
    distances = hypot(env.X(:)-[env.X env.BS_X],env.Y(:)-[env.Y env.BS_Y]);
    base = 1 - distances ./ [repmat(480,1,n) 720];
    for r = 1:size(success,3)
        expected = min(0.95,max(0.10,base+0.30*(rand(stream,n,n+1)-0.5)));
        expected(sub2ind([n n+1],1:n,1:n)) = 0;
        assert(isequal(expected,probability(:,:,r)));
        assert(isequal(rand(stream,n,n+1) < expected,success(:,:,r)));
    end
end

function radioFixture(env)
    n = env.numNodes; bs = n+1; bits = env.packetSize;
    env.X(1:2) = [100 150]; env.Y(1:2) = [25 25];
    alive = false(1,n); alive(1:2) = true;
    visited = false(1,n); visited(1) = true;
    q = zeros(n,bs); q(1,2) = 1;
    energy = zeros(1,n);
    single = tx_energy(bits,50,env);
    full = tx_energy(2*bits,50,env);
    rxAndFuse = rx_energy(2*bits,env)+2*bits*env.E_DA;
    energy(1:2) = [single rxAndFuse];
    [actions,cheapest] = hybrid_route_candidates(1,2,energy,alive,visited,env,q,0.5);
    assert(isempty(actions) && abs(cheapest-full)<1e-15);
    energy(1:2) = [full rxAndFuse/2];
    assert(isempty(hybrid_route_candidates(1,2,energy,alive,visited,env,q,0.5)));
    energy(2) = rxAndFuse;
    assert(isequal(hybrid_route_candidates(1,2,energy,alive,visited,env,q,0.5),2));
    q(1,2)=0; q(1,bs)=1;
    energy(1) = tx_energy(bits,500,env);
    assert(isempty(hybrid_route_candidates(1,2,energy,alive,visited,env,q,0.5)));
    energy(1) = tx_energy(2*bits,500,env);
    assert(isequal(hybrid_route_candidates(1,2,energy,alive,visited,env,q,0.5),bs));
    assert(abs(hop_delay(3*bits,50,env)-hop_delay(bits,50,env)-2*bits/env.bitRate)<1e-12);
end

function metricsFixture(env)
    env.numRounds = 3;
    raw = struct('isAliveHistory',true(12,3),'residualEnergyHistory',2*ones(12,3), ...
        'actualEnergyExpendedPerRound',[0 0 0],'deliveredPerRound',[0 2 1], ...
        'scheduledPerRound',[12 12 12],'meanEndToEndDelayPerRound',[0 0.1 0.25], ...
        'sourceAvailablePerRound',[0 4 3],'actualTxAttemptReportsPerRound',[0 3 2], ...
        'stageLossPerRound',[0 1 1],'unattemptedPerRound',[0 1 1]);
    m = extract_metrics(raw,env,[0 8 6]);
    assert(isnan(m.cumDeliveryRatioPct(1)) && isnan(m.cumSourcePDRPct(1)));
    assert(m.nominal==36 && m.offered==14 && m.generated==7);
    assert(abs(m.deliveryRatioPct-100*3/14)<1e-12 && abs(m.sourcePDRPct-100*3/7)<1e-12);
    assert(abs(m.meanDelayPacket-0.15)<1e-12 && abs(m.meanDelay-0.175)<1e-12);
end

function bundleDelayFixture(env)
    env.numRounds = 1;
    env.X(:) = env.BS_X;
    env.Y(:) = env.BS_Y;
    n = env.numNodes;
    q = ones(n,n+1);
    success = true(n,n+1);
    W = struct('numRounds',1,'sensing_nodes',1:n,'round_obs',{{1:3}}, ...
        'obs_src_nodes',[1;1;1],'totalScheduledReports',n, ...
        'totalAvailableDataReports',3,'totalUnavailableDataReports',n-3);
    ea = struct('chargeFailedRx',false,'singleLeaderAggregation',true,'reportPreservingPackets',true);
    results = {LEACH(env,q,success,42,W), DEEC(env,q,success,42,W), ...
        PEGASIS(env,q,success,42,W,ea), RL_LEACH(env,[],success,42,W), ...
        RL_DEEC(env,[],success,42,W), RL_PEGASIS(env,[],success,42,W,'active',struct(),ea), ...
        RL_Hybrid(env,[],success,42,W)};
    % With colocated nodes and a single source, every hop carries all three
    % reports and adds exactly 53 ms. Any one-report hop formula fails this.
    delay = (3*env.packetSize)/env.bitRate + env.processingDelay;
    for k = 1:numel(results)
        m = extract_metrics(results{k},env,3);
        hops = m.meanDelayPacket/delay;
        assert(m.delivered == 3 && m.energyClosureError < 1e-8);
        assert(hops >= 1 && abs(hops-round(hops)) < 1e-12);
    end
end
