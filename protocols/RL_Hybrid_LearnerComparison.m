function res = RL_Hybrid_LearnerComparison(wsn_env, ~, success_history, seed, app_workload, learner, learnerOptions)
% Report-preserving energy accounting: a frame carrying m station reports is charged as
% m packets (radio TX/RX energy for m x packetSize bits), as the per-report delivery metric requires.
% RL_HYBRID_LEARNERCOMPARISON One causal routing environment for six learners.
% Call with 'selftest' to run the numerical tests of the inherited learners.
    if ischar(wsn_env) && strcmp(wsn_env,'selftest'), res = learnerSelfTest(); return; end
    if nargin < 6 || isempty(learner), learner = 'tabularQ'; end
    if nargin < 7, learnerOptions = struct(); end
    learnerNames = {'tabularQ','doubleQ','doubleDQN','duelingDoubleDQN','sarsa','sac'};
    learnerID = find(strcmp(learner,learnerNames));
    assert(isscalar(learnerID),'Unknown learner %s.',learner);
% Causal information rule: before an action is chosen the agent may use only
% (a) geometry and the deterministic distance-based link prior of the channel
% model, (b) the acting node's OWN previously observed link outcomes, (c) the
% current residual energies and loads. The realised per-round link quality
% (lq_history, 2nd argument) is deliberately not bound to any variable and
% cannot be read. success_history(i,j,r) is read only AFTER a transmission
% has been paid for, to decide whether it succeeded. Each run learns online
% from its own seed; no cross-seed transfer or future-round data is used.
%
% Death rule (same semantics as LEACH/DEEC/PEGASIS): a node becomes
% unavailable when it must perform an operation it cannot afford. Additionally
% a node holding less energy than the cheapest radio operation of the
% energy model (E_elec*packetSize = one packet reception) is unavailable at
% the end of the round, because it can no longer perform any radio operation.

    if nargin < 5 || isempty(app_workload)
        error('RL_Hybrid requires the validated continuous Periyar workload.');
    end
    % A short run must receive the corresponding workload prefix.
    assert(wsn_env.numNodes == numel(wsn_env.X) && wsn_env.numRounds == app_workload.numRounds, ...
        'RL-Hybrid expects an N-node scenario whose horizon matches the workload.');
    assert(app_workload.totalScheduledReports == wsn_env.numRounds * numel(app_workload.sensing_nodes) && ...
        app_workload.totalAvailableDataReports + app_workload.totalUnavailableDataReports == app_workload.totalScheduledReports, ...
        'Unexpected workload; refusing to run under non-authoritative conditions.');

    % All learners, seeds and purposes have disjoint reproducible substreams.
    streamStart = 32*seed + 4*(learnerID-1);
    policyStream = learnerStream(streamStart+1);
    n = wsn_env.numNodes; rounds = wsn_env.numRounds; bs = n + 1;
    sensingNodes = app_workload.sensing_nodes(:)';
    assert(all(ismember(sensingNodes, 1:n)) && numel(unique(sensingNodes)) == numel(sensingNodes));
    assert(size(success_history,1) == n && size(success_history,2) == n+1 ...
        && size(success_history,3) == rounds, 'Unexpected channel cube dimensions.');

    % Fixed hyperparameters across all seeds. Q(s,a) starts unbiased at zero.
    cfg.alpha = 0.10;
    cfg.gamma = 0.90;
    cfg.epsilonInitial = 0.25;
    cfg.epsilonMinimum = 0.05;
    cfg.epsilonDecayPerRound = 0.9985;
    cfg.numStateBins = 3;
    cfg.numStates = 3^8;
    cfg.numActions = n + 1; % nodes 1..n and BS = n+1
    cfg.qTableMode = 'independent per-node Q table; no cross-node value sharing';
    % The shared channel has no hard radio radius. Candidate links are
    % discovered from a CAUSAL link-quality estimate and must reach 0.50:
    %   qHat(i,j) = (successes_ij + K*p0_ij) / (attempts_ij + K),  K = 2
    % p0_ij = expected link quality at the i-j distance (closed form of the
    % scenario's clipped distance model, geometry only); successes/attempts are
    % node i's OWN past outcomes on that link. No realised per-round LQ is used.
    cfg.minimumLinkQuality = 0.50;
    cfg.linkPriorStrength = 2;
    cfg.minRadioOperationEnergyJ = wsn_env.E_elec * wsn_env.packetSize;
    cfg.maxHops = 15;
    cfg.stateDefinition = ['6561 states, 8 ternary action-context features: current energy, candidate energy, ' ...
        'causal link-quality estimate qHat, link distance relative to d0, progress toward BS, past observed link success, ' ...
        'candidate forwarding burden, and remaining-hop bin.'];
    cfg.actionDefinition = ['Choose one eligible cluster head for each live sensing source, ' ...
        'then one eligible strictly-forward next hop for each aggregate packet; action N+1 is BS.'];
    cfg.rewardWeights = struct('delivery', 2.0, 'failure', 1.0, ...
        'linkQuality', 0.15, 'progress', 0.15, 'relayEnergy', 0.10, ...
        'loadBalance', 0.10, 'energyCost', 0.10, 'hopCost', 0.05);
    cfg.energyNormalizationJ = 1e-3; % order-of-magnitude packet radio operation
    cfg.rewardDefinition = ['Terminal delivery +2.0; failed/stranded report -1.0; successful relay: ' ...
        '+0.15*qHat +0.15*progress +0.10*relay-energy-fraction + ' ...
        '0.10*(1-normalized forwarding burden) -0.10*min(1,operation energy/0.001J) -0.05 per hop.'];
    cfg.learningMode = 'online per seed; tabular values are indexed by the owning actor';
    cfg.seedPolicy = struct('generator','mrg32k3a','seed',1, ...
        'policySubstream',streamStart+1,'modelSubstream',streamStart+2,'replaySubstream',streamStart+3);

    E = repmat(wsn_env.initialEnergy, 1, n);
    alive = true(1, n);
    firstUnavailableRound = nan(1, n);
    unavailabilityReason = repmat({''}, 1, n);
    Q = sparse(cfg.numStates, cfg.numActions*n);
    % ---- learner state (protocol section 3)
    isDQN = any(strcmp(learner, {'doubleDQN','duelingDoubleDQN'})); isDueling = strcmp(learner, 'duelingDoubleDQN');
    isSarsa = strcmp(learner,'sarsa');
    isSAC = strcmp(learner,'sac');
    sarsaTrace = cell(1,rounds);
    sac = [];
    sacStats = zeros(rounds,4); sacBatches = zeros(rounds,1);
    policyEntropySum = zeros(rounds,1); policyChoices = zeros(rounds,1);
    QA = []; QB = []; coinStream = []; net = []; tnet = [];
    adamM = struct(); adamV = struct(); dq = [];
    replayStream = []; bufX = []; bufX2 = []; bufA = []; bufR = []; bufTerm = []; bufN = 0; bufPtr = 0;
    gradSteps = 0; targetSyncs = 0; lossSum = zeros(1, rounds); lossCount = zeros(1, rounds); transitions = 0;
    if strcmp(learner, 'doubleQ')
        QA = Q; QB = Q; coinStream = learnerStream(streamStart+2);
    end
    if isDQN
        dq = dqnConfig(n, learnerOptions);
        net = HybridNetwork.init(dq,isDueling,learnerStream(streamStart+2)); tnet = net;
        replayStream = learnerStream(streamStart+3);
        bufX = zeros(dq.capacity, dq.nIn, 'single'); bufX2 = zeros(dq.capacity, dq.nIn, 'single');
        bufA = zeros(dq.capacity, 1); bufR = zeros(dq.capacity, 1); bufTerm = false(dq.capacity, 1);
    end
    if isSAC
        sac = DiscreteSAC(n,learnerStream(streamStart+2),learnerStream(streamStart+3),learnerOptions);
    end
    epsilon = cfg.epsilonInitial;
    priorLQ = distancePriorLQ(wsn_env); % geometry-only prior, n x (n+1)
    decisionLog = cell(1, rounds);

    scheduled = zeros(1, rounds); workloadAvailable = zeros(1, rounds);
    sourceAvailable = zeros(1, rounds); sourceUnavailable = zeros(1, rounds);
    routingEntered = zeros(1, rounds); attempts = zeros(1, rounds);
    physicalFrames = zeros(1, rounds); delivered = zeros(1, rounds);
    successfulStageFrames = zeros(1, rounds); failedStageFrames = zeros(1, rounds);
    stageLoss = zeros(1, rounds); unattempted = zeros(1, rounds);
    aliveCount = zeros(1, rounds); physicalEnergy = zeros(1, rounds);
    residualEnergyHistory = zeros(n, rounds); isAliveHistory = false(n, rounds);
    sourceAvailabilityHistory = false(length(sensingNodes), rounds);
    epsilonHistory = zeros(1, rounds); rewardHistory = zeros(1, rounds);
    qUpdateCount = zeros(1, rounds); explorationCount = zeros(1, rounds);
    exploitationCount = zeros(1, rounds); fallbackCount = zeros(1, rounds);
    invalidActionCount = 0; selfAssignmentCount = 0; loopViolationCount = 0;
    actionSelectionCounts = zeros(1, cfg.numActions);
    clusterHeadSelectionCounts = zeros(1, n);
    txExpenditure = zeros(1, rounds); rxExpenditure = zeros(1, rounds);
    aggregationExpenditure = zeros(1, rounds); delayDelivered = zeros(1, rounds);
    deliveredHopTotal = zeros(1, rounds); deliveredHopReports = zeros(1, rounds);
    txEnergyByNode=zeros(1,n); rxEnergyByNode=zeros(1,n); aggEnergyByNode=zeros(1,n);
    txFramesByNode=zeros(1,n); rxFramesByNode=zeros(1,n);
    txReportLoadByNode=zeros(1,n); rxReportLoadByNode=zeros(1,n);
    relaySelectionsByNode=zeros(1,n);
    linkSuccessObservations=zeros(n,n+1);
    linkAttemptObservations=zeros(n,n+1);
    routeFailureNoCandidate=zeros(1,rounds);
    routeFailureChannel=zeros(1,rounds);
    routeFailureEnergy=zeros(1,rounds);
    routeFailureTTL=zeros(1,rounds);
    deliveredReportHopCounts=zeros(1,0);
    forwardingLoadEWMA=zeros(1,n);

    for r = 1:rounds
        energyStart = sum(E); % all physical batteries, including disabled nodes
        aliveAtStart = alive;
        scheduled(r) = length(sensingNodes);
        obsToday = app_workload.round_obs{r};
        workloadAvailable(r) = length(obsToday);
        sourceNodes = app_workload.obs_src_nodes(obsToday);
        reportCounts = zeros(1, n);
        for oi = 1:length(sourceNodes)
            reportCounts(sourceNodes(oi)) = reportCounts(sourceNodes(oi)) + 1;
        end
        for si = 1:length(sensingNodes)
            sourceAvailabilityHistory(si,r) = aliveAtStart(sensingNodes(si)) && ...
                reportCounts(sensingNodes(si)) > 0;
        end
        sourceAvailable(r) = sum(reportCounts(aliveAtStart));
        sourceUnavailable(r) = scheduled(r) - sourceAvailable(r);
        assert(sourceAvailable(r) <= workloadAvailable(r));

        nodeLoad = zeros(1,n);
        clusterReports = zeros(1, n);
        clusterUnattempted = zeros(1, n);
        clusterDelay = zeros(1, n);
        clusterMemberNodes = cell(1,n);
        clusterIngressHopReports = zeros(1,n);
        qEst = currentLinkEstimate(); % causal: prior + own past outcomes
        rewardSum = 0; rewardCount = 0;

        % RL cluster assignment: each available sensing source selects one
        % reachable live head (self is always a no-radio-cost option).
        for si = 1:length(sensingNodes)
            src = sensingNodes(si); reps = reportCounts(src);
            if reps == 0 || ~alive(src), continue; end
            cands = src;
            for j = 1:n
                if j == src || ~alive(j), continue; end
                d = hypot(wsn_env.X(src)-wsn_env.X(j), wsn_env.Y(src)-wsn_env.Y(j));
                eTx = tx_energy(wsn_env.packetSize, d, wsn_env) * reps;
                eRx = rx_energy(wsn_env.packetSize, wsn_env) * reps;
                if qEst(src,j) >= cfg.minimumLinkQuality && ...
                        E(src) >= eTx && E(j) >= eRx
                    cands(end+1) = j; %#ok<AGROW>
                end
            end
            localMeanLoad=neighborLoadMean(cands,nodeLoad,forwardingLoadEWMA);
            [chStates, ch] = candidateStates(src, cands, E, alive, nodeLoad, ...
                wsn_env, qEst, bs, linkSuccessObservations, linkAttemptObservations, 0, ...
                forwardingLoadEWMA);
            [ch, chosenState, explored, xMember] = selectActionL(chStates, cands, epsilon, src);
            assert(ismember(ch,cands) && alive(ch));
            if ch==src, selfAssignmentCount=selfAssignmentCount+1; end
            recordAction(ch, explored);
            clusterHeadSelectionCounts(ch) = clusterHeadSelectionCounts(ch) + reps;
            routingEntered(r) = routingEntered(r) + reps;

            if ch == src
                clusterReports(ch) = clusterReports(ch) + reps;
                clusterUnattempted(ch) = clusterUnattempted(ch) + reps;
                clusterMemberNodes{ch}(end+1)=src;
                logDecision(0, src, src, reps, [1, 1, 0, 0, E(src), E(src)], NaN);
                % No radio operation has occurred yet. A positive immediate
                % reward here would encourage self-selection even if routing
                % later strands the report; delivery is rewarded by routing.
                reward = 0;
                lrnTerminal(src, chosenState, ch, reward, xMember);
                recordReward(reward);
            else
                d = hypot(wsn_env.X(src)-wsn_env.X(ch), wsn_env.Y(src)-wsn_env.Y(ch));
                eTx = tx_energy(wsn_env.packetSize, d, wsn_env) * reps;
                if E(src) + 1e-15 < eTx
                    alive(src) = false;
                    setUnavailable(src, r, 'insufficient_tx_energy');
                    continue;
                end
                % Pre-decision snapshot (what the agent knew when it chose ch).
                ctx = [qEst(src,ch), priorLQ(src,ch), linkAttemptObservations(src,ch), ...
                    linkSuccessObservations(src,ch), E(src), E(ch)];
                E(src) = max(0, E(src)-eTx); txExpenditure(r) = txExpenditure(r)+eTx;
                txEnergyByNode(src)=txEnergyByNode(src)+eTx;
                txFramesByNode(src)=txFramesByNode(src)+reps;
                txReportLoadByNode(src)=txReportLoadByNode(src)+reps;
                physicalFrames(r) = physicalFrames(r) + reps;
                attempts(r) = attempts(r) + reps;
                if E(src) == 0
                    alive(src) = false; setUnavailable(src, r, 'battery_depleted');
                end
                linkAttemptObservations(src,ch)=linkAttemptObservations(src,ch)+1;
                % Channel outcome is read only now, after the frame was paid for.
                linkOK = logical(success_history(src,ch,r));
                logDecision(1, src, ch, reps, ctx, double(linkOK));
                lq = ctx(1); % causal estimate that was visible at decision time
                hopDelay = hop_delay(wsn_env.packetSize * reps, d, wsn_env);
                if linkOK
                    linkSuccessObservations(src,ch)=linkSuccessObservations(src,ch)+1;
                    eRx = rx_energy(wsn_env.packetSize, wsn_env) * reps;
                    if alive(ch) && E(ch) + 1e-15 >= eRx
                        successfulStageFrames(r)=successfulStageFrames(r)+reps;
                        E(ch) = max(0,E(ch)-eRx); rxExpenditure(r)=rxExpenditure(r)+eRx;
                        rxEnergyByNode(ch)=rxEnergyByNode(ch)+eRx;
                        rxFramesByNode(ch)=rxFramesByNode(ch)+reps;
                        rxReportLoadByNode(ch)=rxReportLoadByNode(ch)+reps;
                        clusterReports(ch) = clusterReports(ch) + reps;
                        clusterMemberNodes{ch}(end+1)=src;
                        clusterIngressHopReports(ch)=clusterIngressHopReports(ch)+reps;
                        clusterDelay(ch) = clusterDelay(ch) + reps*hopDelay;
                        nodeLoad(ch) = nodeLoad(ch) + reps;
                        if E(ch) == 0
                            alive(ch) = false; setUnavailable(ch,r,'battery_depleted');
                            stranded = clusterReports(ch)-clusterUnattempted(ch);
                            stageLoss(r)=stageLoss(r)+stranded;
                            routeFailureEnergy(r)=routeFailureEnergy(r)+stranded;
                            clusterReports(ch)=clusterUnattempted(ch);
                        end
                        progress = hypot(wsn_env.X(src)-wsn_env.BS_X,wsn_env.Y(src)-wsn_env.BS_Y) - ...
                            hypot(wsn_env.X(ch)-wsn_env.BS_X,wsn_env.Y(ch)-wsn_env.BS_Y);
                        reward = transitionReward(true,false,lq, eTx+eRx, ...
                            E(ch)/wsn_env.initialEnergy, progress, wsn_env.riverLength, ...
                            nodeLoad(ch), localMeanLoad);
                        lrnTerminal(src, chosenState, ch, reward, xMember); recordReward(reward);
                    else
                        routeFailureEnergy(r)=routeFailureEnergy(r)+reps;
                        failedStageFrames(r)=failedStageFrames(r)+reps;
                        if alive(ch)
                            alive(ch)=false; setUnavailable(ch,r,'insufficient_rx_energy');
                        end
                        stageLoss(r)=stageLoss(r)+reps;
                        stranded = clusterReports(ch)-clusterUnattempted(ch);
                        stageLoss(r)=stageLoss(r)+max(0,stranded);
                        clusterReports(ch)=clusterUnattempted(ch);
                        reward=transitionReward(false,false,lq,eTx,0,d, ...
                            wsn_env.riverLength,nodeLoad(ch),localMeanLoad);
                        lrnTerminal(src, chosenState, ch, reward, xMember); recordReward(reward);
                    end
                else
                    routeFailureChannel(r)=routeFailureChannel(r)+reps;
                    failedStageFrames(r)=failedStageFrames(r)+reps;
                    stageLoss(r)=stageLoss(r)+reps;
                    reward=transitionReward(false,false,lq,eTx,0,d, ...
                        wsn_env.riverLength,nodeLoad(ch),localMeanLoad);
                    lrnTerminal(src, chosenState, ch, reward, xMember); recordReward(reward);
                end
            end
        end

        % RL multi-hop forwarding. Each cluster payload is a real aggregated
        % frame; relays are selected from current-round feasible forward links.
        for ch = 1:n
            reports = clusterReports(ch);
            pendingOwn = clusterUnattempted(ch);
            if reports == 0, continue; end
            if ~alive(ch)
                % Unavailable before its own forwarding turn (e.g. died while relaying
                % another payload): reports it had received are stranded; its own
                % never-transmitted reports stay unattempted.
                strandedReports = max(0, reports-pendingOwn);
                stageLoss(r) = stageLoss(r) + strandedReports;
                routeFailureEnergy(r) = routeFailureEnergy(r) + strandedReports;
                clusterReports(ch) = pendingOwn;
                continue;
            end
            eAgg = wsn_env.E_DA * wsn_env.packetSize * reports;
            if E(ch) + 1e-15 < eAgg
                alive(ch)=false; setUnavailable(ch,r,'insufficient_aggregation_energy');
                stageLoss(r)=stageLoss(r)+max(0,reports-pendingOwn);
                routeFailureEnergy(r)=routeFailureEnergy(r)+max(0,reports-pendingOwn);
                continue;
            end
            E(ch)=max(0,E(ch)-eAgg); aggregationExpenditure(r)=aggregationExpenditure(r)+eAgg;
            aggEnergyByNode(ch)=aggEnergyByNode(ch)+eAgg;
            if E(ch)==0
                alive(ch)=false; setUnavailable(ch,r,'battery_depleted');
                stageLoss(r)=stageLoss(r)+max(0,reports-pendingOwn);
                routeFailureEnergy(r)=routeFailureEnergy(r)+max(0,reports-pendingOwn);
                continue;
            end
            curr=ch; visited=false(1,n); visited(curr)=true;
            visited(clusterMemberNodes{ch})=true;
            pendingState=0; pendingReward=0; pendingActor=0; pendingNode=0; pendingX=[];
            hops=0; carriedDelay=clusterDelay(ch); routeDone=false;
            while ~routeDone && hops < cfg.maxHops
                qEst = currentLinkEstimate(); % causal snapshot taken before this hop's decision
                [cands, cheapestTx] = hybrid_route_candidates(curr, reports, E, alive, visited, ...
                    wsn_env, qEst, cfg.minimumLinkQuality);
                if isempty(cands)
                    fallbackCount(r)=fallbackCount(r)+1;
                    strandedReports = max(0,reports-pendingOwn);
                    stageLoss(r)=stageLoss(r)+strandedReports;
                    if E(curr)+1e-15 < cheapestTx
                        % The operation the protocol requires of this node (forwarding
                        % its payload to any strictly-forward live node or the BS) is
                        % unaffordable: same rule as a LEACH/DEEC CH that cannot afford
                        % its BS transmission. The node is unavailable from now on.
                        alive(curr)=false; setUnavailable(curr,r,'insufficient_tx_energy');
                        routeFailureEnergy(r)=routeFailureEnergy(r)+strandedReports;
                    else
                        routeFailureNoCandidate(r)=routeFailureNoCandidate(r)+strandedReports;
                    end
                    if pendingState>0
                        terminalReturn=pendingReward-cfg.gamma*cfg.rewardWeights.failure;
                        lrnTerminal(pendingActor, pendingState, pendingNode, terminalReturn, pendingX);
                        recordReward(terminalReturn);
                    end
                    break;
                end
                [states,~]=candidateStates(curr,cands,E,alive,nodeLoad,wsn_env,qEst,bs, ...
                    linkSuccessObservations,linkAttemptObservations,hops,forwardingLoadEWMA);
                localMeanLoad=neighborLoadMean(cands,nodeLoad,forwardingLoadEWMA);
                if isSarsa
                    % The same epsilon-greedy choice supplies the TD target
                    % and feeds the transmission below. No second draw.
                    [nexthop,st,explored,xCur] = selectActionL(states,cands,epsilon,curr);
                end
                if pendingState>0
                    if isSarsa
                        lrnSarsa(pendingActor,pendingState,pendingNode,pendingReward,curr,st,nexthop);
                    else
                        lrnBootstrap(pendingActor,pendingState,pendingNode,pendingReward,pendingX,curr,states,cands);
                    end
                    recordReward(pendingReward);
                    pendingState=0;
                end
                if ~isSarsa
                    [nexthop,st,explored,xCur] = selectActionL(states,cands,epsilon,curr);
                end
                isVisited = nexthop<=n && visited(nexthop);
                if ~ismember(nexthop,cands) || nexthop==curr || isVisited || ~alive(curr) || (nexthop<=n && ~alive(nexthop))
                    invalidActionCount=invalidActionCount+1;
                    error('RL selected an ineligible, looping, or dead-node route action.');
                end
                if nexthop<=n && hypot(wsn_env.X(nexthop)-wsn_env.BS_X, ...
                        wsn_env.Y(nexthop)-wsn_env.BS_Y) >= ...
                        hypot(wsn_env.X(curr)-wsn_env.BS_X,wsn_env.Y(curr)-wsn_env.BS_Y)
                    loopViolationCount=loopViolationCount+1;
                    error('RL route action does not strictly progress toward the BS.');
                end
                recordAction(nexthop,explored);
                if nexthop<=n, relaySelectionsByNode(nexthop)=relaySelectionsByNode(nexthop)+1; end
                d=distanceTo(curr,nexthop,wsn_env,bs);
                eTx=tx_energy(wsn_env.packetSize*reports,d,wsn_env);   % RP: m reports = m packets
                assert(E(curr)+1e-15 >= eTx,'Chosen route cannot pay the TX cost used in its valid-action filter.');
                % Pre-decision snapshot (what the agent knew when it chose nexthop).
                if nexthop==bs, ctxEnergyTarget=NaN; else, ctxEnergyTarget=E(nexthop); end
                ctx=[qEst(curr,nexthop), priorLQ(curr,nexthop), linkAttemptObservations(curr,nexthop), ...
                    linkSuccessObservations(curr,nexthop), E(curr), ctxEnergyTarget];
                E(curr)=max(0,E(curr)-eTx); txExpenditure(r)=txExpenditure(r)+eTx;
                txEnergyByNode(curr)=txEnergyByNode(curr)+eTx;
                txFramesByNode(curr)=txFramesByNode(curr)+1;
                txReportLoadByNode(curr)=txReportLoadByNode(curr)+reports;
                physicalFrames(r)=physicalFrames(r)+1;
                attempts(r)=attempts(r)+pendingOwn; pendingOwn=0;
                if E(curr)==0
                    alive(curr)=false; setUnavailable(curr,r,'battery_depleted');
                end
                lq=ctx(1); % causal estimate that was visible at decision time
                hopDelay=hop_delay(wsn_env.packetSize * reports, d, wsn_env);
                hops=hops+1;
                linkAttemptObservations(curr,nexthop)=linkAttemptObservations(curr,nexthop)+1;
                % Channel outcome is read only now, after the frame was paid for.
                chanOK = logical(success_history(curr,nexthop,r));
                logDecision(2+(nexthop==bs), curr, nexthop, reports, ctx, double(chanOK));
                if ~chanOK
                    routeFailureChannel(r)=routeFailureChannel(r)+reports;
                    failedStageFrames(r)=failedStageFrames(r)+1;
                    stageLoss(r)=stageLoss(r)+reports;
                    reward=transitionReward(false,nexthop==bs,lq,eTx,0,d, ...
                        wsn_env.riverLength,0,localMeanLoad);
                    lrnTerminal(curr, st, nexthop, reward, xCur); recordReward(reward);
                    routeDone=true;
                elseif nexthop==bs
                    linkSuccessObservations(curr,nexthop)=linkSuccessObservations(curr,nexthop)+1;
                    successfulStageFrames(r)=successfulStageFrames(r)+1;
                    delivered(r)=delivered(r)+reports;
                    carriedDelay=carriedDelay+reports*hopDelay;
                    delayDelivered(r)=delayDelivered(r)+carriedDelay;
                    deliveredHopTotal(r)=deliveredHopTotal(r)+reports*hops+clusterIngressHopReports(ch);
                    deliveredHopReports(r)=deliveredHopReports(r)+reports;
                    ownPathReports=max(0,reports-clusterIngressHopReports(ch));
                    deliveredReportHopCounts=[deliveredReportHopCounts ...
                        repmat(hops+1,1,clusterIngressHopReports(ch)) ...
                        repmat(hops,1,ownPathReports)]; %#ok<AGROW>
                    reward=transitionReward(true,true,lq,eTx,1,d, ...
                        wsn_env.riverLength,0,localMeanLoad);
                    lrnTerminal(curr, st, nexthop, reward, xCur); recordReward(reward);
                    routeDone=true;
                else
                    linkSuccessObservations(curr,nexthop)=linkSuccessObservations(curr,nexthop)+1;
                    eRx=rx_energy(wsn_env.packetSize*reports,wsn_env);   % RP
                    eAggRelay=wsn_env.E_DA*wsn_env.packetSize*reports;
                    needed=eRx+eAggRelay;
                    if ~alive(nexthop) || E(nexthop)+1e-15 < needed
                        routeFailureEnergy(r)=routeFailureEnergy(r)+reports;
                        failedStageFrames(r)=failedStageFrames(r)+1;
                        if alive(nexthop)
                            alive(nexthop)=false;
                            if E(nexthop)+1e-15 < eRx
                                setUnavailable(nexthop,r,'insufficient_rx_energy');
                            else
                                setUnavailable(nexthop,r,'insufficient_aggregation_energy');
                            end
                        end
                        stageLoss(r)=stageLoss(r)+reports;
                        reward=transitionReward(false,false,lq,eTx,0,d, ...
                            wsn_env.riverLength,nodeLoad(nexthop),localMeanLoad);
                        lrnTerminal(curr, st, nexthop, reward, xCur); recordReward(reward);
                        routeDone=true;
                    else
                        successfulStageFrames(r)=successfulStageFrames(r)+1;
                        E(nexthop)=max(0,E(nexthop)-needed);
                        rxExpenditure(r)=rxExpenditure(r)+eRx;
                        aggregationExpenditure(r)=aggregationExpenditure(r)+eAggRelay;
                        rxEnergyByNode(nexthop)=rxEnergyByNode(nexthop)+eRx;
                        rxFramesByNode(nexthop)=rxFramesByNode(nexthop)+1;
                        rxReportLoadByNode(nexthop)=rxReportLoadByNode(nexthop)+reports;
                        aggEnergyByNode(nexthop)=aggEnergyByNode(nexthop)+eAggRelay;
                        nodeLoad(nexthop)=nodeLoad(nexthop)+reports;
                        if E(nexthop)==0
                            alive(nexthop)=false; setUnavailable(nexthop,r,'battery_depleted');
                            stageLoss(r)=stageLoss(r)+reports;
                            routeFailureEnergy(r)=routeFailureEnergy(r)+reports;
                            routeDone=true;
                            reward=transitionReward(false,false,lq,eTx+needed,0,d, ...
                                wsn_env.riverLength,nodeLoad(nexthop),localMeanLoad);
                            lrnTerminal(curr, st, nexthop, reward, xCur); recordReward(reward);
                        else
                            carriedDelay=carriedDelay+reports*hopDelay;
                            progress=hypot(wsn_env.X(curr)-wsn_env.BS_X,wsn_env.Y(curr)-wsn_env.BS_Y)- ...
                                hypot(wsn_env.X(nexthop)-wsn_env.BS_X,wsn_env.Y(nexthop)-wsn_env.BS_Y);
                            reward=transitionReward(true,false,lq,eTx+needed, ...
                                E(nexthop)/wsn_env.initialEnergy,progress,wsn_env.riverLength, ...
                                nodeLoad(nexthop),localMeanLoad);
                            pendingState=st; pendingReward=reward;
                            pendingActor=curr; pendingNode=nexthop; pendingX=xCur;
                            curr=nexthop; visited(curr)=true;
                        end
                    end
                end
            end
            if ~routeDone && hops >= cfg.maxHops
                fallbackCount(r)=fallbackCount(r)+1;
                routeFailureTTL(r)=routeFailureTTL(r)+max(0,reports-pendingOwn);
                stageLoss(r)=stageLoss(r)+max(0,reports-pendingOwn);
                if pendingState>0
                    terminalReturn=pendingReward-cfg.gamma*cfg.rewardWeights.failure;
                    lrnTerminal(pendingActor, pendingState, pendingNode, terminalReturn, pendingX);
                    recordReward(terminalReturn);
                end
            end
        end

        epsilonHistory(r)=epsilon;
        epsilon=max(cfg.epsilonMinimum,epsilon*cfg.epsilonDecayPerRound);
        unattempted(r)=sourceAvailable(r)-attempts(r);
        assert(scheduled(r)==sourceUnavailable(r)+sourceAvailable(r));
        assert(sourceAvailable(r)==unattempted(r)+attempts(r));
        assert(attempts(r)==delivered(r)+stageLoss(r), ...
            'RL report attempt/loss conservation failed; loss events are stage traced.');
        assert(physicalFrames(r)==successfulStageFrames(r)+failedStageFrames(r), ...
            'Physical frame attempts do not match stage outcomes.');
        assert(all([scheduled(r),workloadAvailable(r),sourceAvailable(r), ...
            routingEntered(r),attempts(r),delivered(r),stageLoss(r),unattempted(r)]>=0));
        assert(all(E>=0) && all(E<=wsn_env.initialEnergy+1e-12));
        forwardingLoadEWMA=0.90*forwardingLoadEWMA+0.10*nodeLoad;

        % Energy consumed only at successful physical operation debits.
        energyEnd=sum(E);
        spent=txExpenditure(r)+rxExpenditure(r)+aggregationExpenditure(r);
        assert(abs((energyStart-energyEnd)-spent)<1e-10, ...
            'Physical battery-energy conservation failed in RL-Hybrid.');
        assert(energyEnd<=energyStart+1e-12);
        % A node that cannot afford even the cheapest radio operation of the
        % energy model (one packet reception, E_elec*k) can take part in
        % no protocol function and is unavailable from the next round on.
        for i=find(alive & (E < cfg.minRadioOperationEnergyJ))
            alive(i)=false;
            if E(i)==0, setUnavailable(i,r,'battery_depleted');
            else, setUnavailable(i,r,'below_minimum_radio_operation_energy'); end
        end
        aliveCount(r)=sum(alive);
        physicalEnergy(r)=sum(E);
        residualEnergyHistory(:,r)=E(:);
        isAliveHistory(:,r)=alive(:);
        if rewardCount>0, rewardHistory(r)=rewardSum/rewardCount; end
    end

    fnd=find(aliveCount< n,1,'first'); if isempty(fnd), fnd=NaN; end
    hnd=find(aliveCount<= n/2,1,'first'); if isempty(hnd), hnd=NaN; end
    lnd=find(aliveCount==0,1,'first'); if isempty(lnd), lnd=NaN; end

    assert(abs(sum(txEnergyByNode)-sum(txExpenditure))<1e-10);
    assert(abs(sum(rxEnergyByNode)-sum(rxExpenditure))<1e-10);
    assert(abs(sum(aggEnergyByNode)-sum(aggregationExpenditure))<1e-10);

    res=struct();
    res.protocol='RL-Hybrid'; res.seed=seed; res.topologySeed=seed;
    res.randomStreams=wsn_env.randomStreams;
    res.rlConfig=cfg; res.finalQ=Q;
    res.learner=learner; res.learnerTransitions=transitions;
    if strcmp(learner,'doubleQ'), res.finalQA=QA; res.finalQB=QB; end
    if isSarsa
        res.sarsaTrace = vertcat(sarsaTrace{:});
        res.sarsaTraceColumns = {'round','actor','state','action','nextActor','nextState', ...
            'nextAction','reward','oldValue','nextValue','updatedValue','roundDecisionRow'};
    end
    res.learnerDiagnostics = struct('config',cfg,'transitions',transitions);
    if isDQN
        res.dqnConfig=dq; res.finalNet=net; res.gradientSteps=gradSteps; res.targetSyncs=targetSyncs;
        res.meanLossPerRound=lossSum./max(1,lossCount); res.replayStored=bufN;
        res.learnerDiagnostics.networkConfig = dq;
        res.learnerDiagnostics.gradientSteps = gradSteps;
        res.learnerDiagnostics.targetUpdates = targetSyncs;
        res.learnerDiagnostics.replayStored = bufN;
        res.learnerDiagnostics.updatesPerRound = lossCount.';
        res.learnerDiagnostics.loss = res.meanLossPerRound.';
        res.learnerDiagnostics.loss(lossCount==0) = NaN;
    elseif isSAC
        res.sacConfig = sac.config;
        res.finalActor = sac.actor; res.finalCritic1 = sac.critic1; res.finalCritic2 = sac.critic2;
        res.finalTarget1 = sac.target1; res.finalTarget2 = sac.target2;
        res.gradientSteps = sac.updates;
        res.learnerDiagnostics.networkConfig = sac.config;
        res.learnerDiagnostics.gradientSteps = sac.updates;
        res.learnerDiagnostics.targetUpdates = sac.updates;
        res.learnerDiagnostics.replayStored = sac.stored;
        res.learnerDiagnostics.updatesPerRound = sacBatches.';
        res.learnerDiagnostics.loss = sacStats(:,1:3)./sacBatches;
        res.learnerDiagnostics.batchEntropy = sacStats(:,4)./sacBatches;
        res.learnerDiagnostics.policyEntropy = policyEntropySum./policyChoices;
        res.learnerDiagnostics.lossColumns = {'critic1 half MSE','critic2 half MSE','actor objective'};
    end
    if isDQN || isSAC
        res.learnerDiagnostics.policyChoices = policyChoices;
    end
    res.resources = learningResources(learner,Q,QA,QB,net,dq,sac);
    res.sensingNodeIds=sensingNodes;
    res.scheduledPerRound=scheduled;
    res.workloadAvailablePerRound=workloadAvailable;
    res.sourceAvailablePerRound=sourceAvailable;
    res.sourceUnavailablePerRound=sourceUnavailable;
    res.routingEnteredPerRound=routingEntered;
    res.actualTxAttemptReportsPerRound=attempts;
    res.physicalTransmissionFramesPerRound=physicalFrames;
    res.successfulStageFramesPerRound=successfulStageFrames;
    res.failedStageFramesPerRound=failedStageFrames;
    res.deliveredPerRound=delivered; res.stageLossPerRound=stageLoss;
    res.unattemptedPerRound=unattempted;
    res.aliveCountPerRound=aliveCount;
    res.physicalResidualEnergyPerRound=physicalEnergy;
    res.residualEnergyHistory=residualEnergyHistory;
    res.isAliveHistory=isAliveHistory;
    res.sensingSourceAvailabilityHistory=sourceAvailabilityHistory;
    res.firstUnavailableRound=firstUnavailableRound;
    res.unavailabilityReason=unavailabilityReason;
    res.epsilonHistory=epsilonHistory; res.rewardHistory=rewardHistory;
    res.qUpdateCountPerRound=qUpdateCount;
    res.explorationActionCountPerRound=explorationCount;
    res.exploitationActionCountPerRound=exploitationCount;
    if isSAC
        res.explorationActionCountPerRound(:)=NaN;
        res.exploitationActionCountPerRound(:)=NaN;
    end
    res.actionSelectionCounts=actionSelectionCounts;
    res.clusterHeadSelectionCounts=clusterHeadSelectionCounts;
    res.routingFallbackPerRound=fallbackCount;
    res.invalidActionCount=invalidActionCount;
    res.selfAssignmentCount=selfAssignmentCount;
    res.routingLoopViolationCount=loopViolationCount;
    res.txEnergyExpended=txExpenditure; res.rxEnergyExpended=rxExpenditure;
    res.aggregationEnergyExpended=aggregationExpenditure;
    res.txEnergyByNode=txEnergyByNode; res.rxEnergyByNode=rxEnergyByNode;
    res.aggregationEnergyByNode=aggEnergyByNode;
    res.txFramesByNode=txFramesByNode; res.rxFramesByNode=rxFramesByNode;
    res.txReportLoadByNode=txReportLoadByNode; res.rxReportLoadByNode=rxReportLoadByNode;
    res.relaySelectionsByNode=relaySelectionsByNode;
    res.routeFailureNoCandidatePerRound=routeFailureNoCandidate;
    res.routeFailureChannelPerRound=routeFailureChannel;
    res.routeFailureEnergyPerRound=routeFailureEnergy;
    res.routeFailureTTLPerRound=routeFailureTTL;
    res.linkSuccessObservations=linkSuccessObservations;
    res.linkAttemptObservations=linkAttemptObservations;
    res.recentForwardingLoad=forwardingLoadEWMA;
    res.deliveredReportHopCounts=deliveredReportHopCounts;
    res.actualEnergyExpendedPerRound=txExpenditure+rxExpenditure+aggregationExpenditure;
    res.meanEndToEndDelayPerRound=delayDelivered./max(1,delivered);
    res.meanHopsPerDeliveredReport=deliveredHopTotal./max(1,deliveredHopReports);
    res.deliveredDelayTotalPerRound=delayDelivered;
    res.deliveredHopTotalPerRound=deliveredHopTotal;
    res.deliveredHopReportsPerRound=deliveredHopReports;

    res.totalScheduledReports=sum(scheduled);
    res.totalWorkloadAvailableReports=sum(workloadAvailable);
    res.totalSourceAvailableReports=sum(sourceAvailable);
    res.totalDeliveredReports=sum(delivered);
    res.totalTransmissionAttemptReports=sum(attempts);
    res.totalStageLossReports=sum(stageLoss);
    res.totalSuccessfulStageFrames=sum(successfulStageFrames);
    res.totalFailedStageFrames=sum(failedStageFrames);
    res.totalUnattemptedReports=sum(unattempted);

    res.energyPerDeliveredReport=sum(res.actualEnergyExpendedPerRound)/max(1,sum(delivered));
    res.FND=fnd; res.HND=hnd; res.LND=lnd;
    res.decisionLog=vertcat(decisionLog{:});
    res.decisionLogColumns={'round','hopType(0self,1member,2relay,3BS)','actor','target','reports', ...
        'qHatBeforeAction','distancePrior','ownAttemptsBefore','ownSuccessesBefore','actorEnergyBefore','targetEnergyBefore','channelOutcome'};
    res.distancePriorLQ=priorLQ;
    res.finalNodeEnergies=E; res.finalAliveCount=aliveCount(end);
    res.finalPhysicalResidualEnergy=physicalEnergy(end);
    res.wsn_env=wsn_env;

    function [action,state,explored,x]=selectActionL(states,candidates,epsilon,actingNode)
        if isempty(candidates), error('RL action set unexpectedly empty.'); end
        x=[];
        if isDQN || isSAC
            x=encodeInput(states,candidates,actingNode,n);
            policyChoices(r)=policyChoices(r)+1;
        end
        if isSAC
            [action,entropy] = sac.choose(x,policyStream);
            state = states(candidates==action);
            policyEntropySum(r)=policyEntropySum(r)+entropy;
            explored = false; % SAC samples a categorical policy, not epsilon-greedy.
            return;
        end
        explored=rand(policyStream)<epsilon;
        if explored
            Lk=randi(policyStream,length(candidates));
        else
            Lvalues=actionValues(states,candidates,actingNode,x);
            Lbest=find(abs(Lvalues-max(Lvalues))<1e-12);
            Lk=Lbest(randi(policyStream,length(Lbest)));
        end
        action=candidates(Lk); state=states(Lk);
    end
    function values=actionValues(states,candidates,actor,x)
        columns = candidates+(actor-1)*cfg.numActions;
        entries = sub2ind(size(Q),states,columns);
        switch learner
            case {'tabularQ','sarsa'}
                values = full(Q(entries));
            case 'doubleQ'
                values = full(QA(entries)+QB(entries));
            otherwise
                allValues = HybridNetwork.forward(net,x,isDueling);
                values = allValues(candidates);
        end
    end

    function lrnTerminal(actor,state,action,rew,x)
        transitions=transitions+1;
        col=action+(actor-1)*cfg.numActions;
        switch learner
            case 'tabularQ'
                Q=qUpdate(Q,state,col,rew,0,cfg);
            case 'sarsa'
                old=full(Q(state,col));
                Q=qUpdate(Q,state,col,rew,0,cfg);
                sarsaTrace{r}(end+1,:)=[r actor state action 0 0 0 rew old 0 full(Q(state,col)) 0];
            case 'doubleQ'
                [QA,QB]=doubleQUpdate(QA,QB,state,col,rew,[],[],rand(coinStream)<0.5,cfg);
            otherwise
                trainNeural(x,action,rew,[],true);
        end
    end

    function lrnSarsa(actor,state,action,rew,nextActor,nextState,nextAction)
        transitions=transitions+1;
        col=action+(actor-1)*cfg.numActions;
        nextCol=nextAction+(nextActor-1)*cfg.numActions;
        old=full(Q(state,col));
        next=full(Q(nextState,nextCol));
        Q=qUpdate(Q,state,col,rew,next,cfg);
        row=size(decisionLog{r},1)+1;
        sarsaTrace{r}(end+1,:)=[r actor state action nextActor nextState nextAction ...
            rew old next full(Q(state,col)) row];
    end

    function lrnBootstrap(actor,state,action,rew,x,nextActor,nextStates,nextCands)
        transitions=transitions+1;
        col=action+(actor-1)*cfg.numActions;
        nextCols=nextCands+(nextActor-1)*cfg.numActions;
        switch learner
            case 'tabularQ'
                values=Q(sub2ind(size(Q),nextStates,nextCols));
                Q=qUpdate(Q,state,col,rew,max(values),cfg);
            case 'doubleQ'
                [QA,QB]=doubleQUpdate(QA,QB,state,col,rew,nextStates,nextCols,rand(coinStream)<0.5,cfg);
            otherwise
                trainNeural(x,action,rew,encodeInput(nextStates,nextCands,nextActor,n),false);
        end
    end

    function trainNeural(x,action,rew,xnext,terminal)
        if isSAC
            stats=sac.observe(x,action,rew,xnext,terminal,cfg.gamma);
            if ~isempty(stats)
                sacStats(r,:)=sacStats(r,:)+stats;
                sacBatches(r)=sacBatches(r)+1;
            end
            return;
        end
        bufPtr=mod(bufPtr,dq.capacity)+1; bufN=min(bufN+1,dq.capacity);
        bufX(bufPtr,:)=x; bufA(bufPtr)=action; bufR(bufPtr)=rew; bufTerm(bufPtr)=terminal;
        if terminal, bufX2(bufPtr,:)=0; else, bufX2(bufPtr,:)=xnext; end
        if bufN<dq.warmup, return; end
        idx=randi(replayStream,bufN,dq.batch,1);
        y=ddqnTargets(net,tnet,bufX2(idx,:),bufR(idx),bufTerm(idx),cfg.gamma,isDueling);
        [q,cache]=HybridNetwork.forward(net,bufX(idx,:),isDueling);
        pos=sub2ind(size(q),(1:dq.batch)',bufA(idx));
        err=q(pos)-y;
        dqValues=zeros(size(q)); dqValues(pos)=max(-dq.huber,min(dq.huber,err))/dq.batch;
        g=HybridNetwork.backward(net,cache,dqValues,isDueling);
        gradSteps=gradSteps+1;
        [net,adamM,adamV]=HybridNetwork.adam(net,g,adamM,adamV,gradSteps,dq,dq.lr);
        if mod(gradSteps,dq.targetEvery)==0, tnet=net; targetSyncs=targetSyncs+1; end
        ae=abs(err); huber=(ae<=dq.huber).*0.5.*err.^2+(ae>dq.huber).*(dq.huber*(ae-0.5*dq.huber));
        lossSum(r)=lossSum(r)+mean(huber); lossCount(r)=lossCount(r)+1;
    end
    function Qh = currentLinkEstimate()
        % Causal link-quality estimate: distance prior combined with the acting
        % node's own past outcomes. Uses only state accumulated before now.
        Qh = (linkSuccessObservations + cfg.linkPriorStrength*priorLQ) ./ ...
             (linkAttemptObservations + cfg.linkPriorStrength);
    end
    function logDecision(hopType, actor, target, nReports, ctxRow, outcome)
        % One row per action: [round hopType actor target reports qHat p0 attemptsBefore
        % successesBefore actorEnergy targetEnergy channelOutcome]; hopType 0=self head,
        % 1=member->head, 2=relay hop, 3=hop to BS. Outcome is appended after the action.
        decisionLog{r}(end+1,:) = [r, hopType, actor, target, nReports, ctxRow, outcome];
    end
    function recordAction(action, explored)
        actionSelectionCounts(action)=actionSelectionCounts(action)+1;
        if isSAC, return; end
        if explored, explorationCount(r)=explorationCount(r)+1;
        else, exploitationCount(r)=exploitationCount(r)+1; end
    end
    function recordReward(value)
        rewardSum=rewardSum+value; rewardCount=rewardCount+1;
        qUpdateCount(r)=qUpdateCount(r)+1;
    end
    function setUnavailable(node, roundNow, reason)
        if isnan(firstUnavailableRound(node))
            firstUnavailableRound(node)=roundNow;
            unavailabilityReason{node}=reason;
        end
    end
end

function [states,candidates] = candidateStates(curr,candidates,E,alive,load,env,qEst,bs,linkSuccess,linkAttempts,hops,forwardingLoadEWMA)
    % Candidate-conditioned state: Q values distinguish each action's actual link.
    states=zeros(size(candidates));
    for k=1:numel(candidates)
        states(k)=hybridState(curr,candidates(k),E,alive,load+forwardingLoadEWMA,env,qEst,bs, ...
            linkSuccess,linkAttempts,hops);
    end
end

function state=hybridState(curr,candidate,E,alive,load,env,qEst,bs,linkSuccess,linkAttempts,hops)
    if curr<=env.numNodes, currentEnergy=E(curr)/env.initialEnergy; else, currentEnergy=1; end
    if candidate==bs, candidateEnergy=1; distance=distanceTo(curr,bs,env,bs); candidateLoad=0;
        dCandidateBS=0; linkLQ=qEst(curr,bs);
    elseif candidate==curr
        candidateEnergy=E(candidate)/env.initialEnergy; distance=0; candidateLoad=load(candidate);
        dCandidateBS=hypot(env.X(candidate)-env.BS_X,env.Y(candidate)-env.BS_Y);
        linkLQ=1; % local self-head action requires no radio link
    else
        candidateEnergy=E(candidate)/env.initialEnergy;
        distance=hypot(env.X(curr)-env.X(candidate),env.Y(curr)-env.Y(candidate));
        candidateLoad=load(candidate);
        dCandidateBS=hypot(env.X(candidate)-env.BS_X,env.Y(candidate)-env.BS_Y);
        linkLQ=qEst(curr,candidate);
    end
    if curr==bs, dCurrentBS=0;
    else, dCurrentBS=hypot(env.X(curr)-env.BS_X,env.Y(curr)-env.BS_Y); end
    progress=max(0,(dCurrentBS-dCandidateBS)/max(1,dCurrentBS));
    if linkAttempts(curr,candidate)==0, pastReliability=0.5;
    else, pastReliability=(linkSuccess(curr,candidate)+1)/(linkAttempts(curr,candidate)+2); end
    b=[energyBin(currentEnergy), energyBin(candidateEnergy), ...
        ternaryBin(linkLQ,0.65,0.80), ternaryBin(distance/max(env.d0,eps),1,2), ...
        ternaryBin(progress,0.05,0.25), ternaryBin(pastReliability,0.50,0.75), ...
        ternaryBin(candidateLoad,1,4), ternaryBin(max(0,15-hops),4,10)];
    state=1;
    for k=1:numel(b), state=state+(b(k)-1)*3^(numel(b)-k); end
end

function b=ternaryBin(v,t1,t2)
    if v<=t1, b=1; elseif v<=t2, b=2; else, b=3; end
end

function value=neighborLoadMean(candidates,roundLoad,loadEWMA)
    % Only currently eligible local candidates contribute; BS has zero relay load.
    values=zeros(size(candidates)); isNode=candidates<=numel(roundLoad);
    nodes=candidates(isNode);
    values(isNode)=roundLoad(nodes)+loadEWMA(nodes);
    value=mean(values)+1;
end

function b=energyBin(ratio)
    if ratio<=0.33, b=1; elseif ratio<=0.66, b=2; else, b=3; end
end

function reward=transitionReward(success,terminal,qEst,energySpent,relayEnergy, ...
        distance,riverLength,load,meanLoad)
    energyTerm=min(1,max(0,energySpent/1e-3));
    if ~success
        reward=-1.0-0.10*energyTerm; return;
    end
    if terminal
        reward=2.0+0.15*min(1,max(0,qEst))-0.10*energyTerm-0.05;
        return;
    end
    progress=min(1,max(-1,distance/max(1,riverLength)));
    loadRatio=min(1,max(0,load/max(1,meanLoad)));
    reward=0.15*min(1,max(0,qEst))+0.15*progress+ ...
        0.10*min(1,max(0,relayEnergy))+0.10*(1-loadRatio)- ...
        0.10*energyTerm-0.05;
end

function Q=qUpdate(Q,state,action,reward,nextMax,cfg)
    Q(state,action)=Q(state,action)+cfg.alpha*(reward+cfg.gamma*nextMax-Q(state,action));
end

function d=distanceTo(i,j,env,bs)
    if j==bs, d=hypot(env.X(i)-env.BS_X,env.Y(i)-env.BS_Y);
    else, d=hypot(env.X(i)-env.X(j),env.Y(i)-env.Y(j)); end
end

function P = distancePriorLQ(env)
    % E[LQ | distance] for the scenario's channel model
    % LQ = clip(base + 0.3*(xi-0.5), 0.1, 0.95), xi ~ U(0,1), computed in closed
    % form from geometry only. Node-node base = 1-d/(0.8*L); node-BS base = 1-d/(1.2*L).
    n = env.numNodes; P = ones(n, n+1);
    for i = 1:n
        for j = 1:n+1
            if j == i, continue; end
            if j == n+1
                d = hypot(env.X(i)-env.BS_X, env.Y(i)-env.BS_Y); base = 1 - d/(env.riverLength*1.2);
            else
                d = hypot(env.X(i)-env.X(j), env.Y(i)-env.Y(j)); base = 1 - d/(env.riverLength*0.8);
            end
            lo = 0.10; hi = 0.95; a = base-0.15; b = base+0.15; w = b-a;
            pLo = min(1,max(0,(lo-a)/w)); pHi = min(1,max(0,(b-hi)/w));
            m0 = max(a,lo); m1 = min(b,hi);
            if m1 > m0, mid = (m0+m1)/2*(m1-m0)/w; else, mid = 0; end
            P(i,j) = lo*pLo + hi*pHi + mid;
        end
    end
end

function x=encodeInput(states,candidates,actingNode,n)
% (n+1) action slots x 8 state bins scaled to {0,0.5,1}; (n+1) validity bits; one-hot acting node (protocol 3C).
    A=n+1; x=zeros(1,A*8+A+n,'single');
    for k=1:numel(candidates)
        c=candidates(k); sv=states(k)-1; b=zeros(1,8);
        for j=8:-1:1, b(j)=mod(sv,3); sv=floor(sv/3); end
        x((c-1)*8+(1:8))=b/2; x(8*A+c)=1;
    end
    x(9*A+actingNode)=1;
end

function dq=dqnConfig(n, overrides)
    dq=struct('nIn',9*(n+1)+n,'nH',128,'nOut',n+1,'lr',1e-3,'beta1',0.9,'beta2',0.999,'epsAdam',1e-8,'clip',10, ...
        'capacity',50000,'batch',32,'warmup',500,'targetEvery',500,'huber',1,'activation','ReLU','optimizer','Adam', ...
        'init','He-uniform weights, zero biases','loss','Huber on taken action');
    if nargin < 2, return; end
    for name = fieldnames(overrides)'
        key = name{1};
        assert(ismember(key,{'capacity','batch','warmup','targetEvery'}), 'Unknown replay setting %s.', key);
        validateattributes(overrides.(key),{'numeric'},{'scalar','finite','integer','positive'});
        dq.(key) = overrides.(key);
    end
    assert(dq.batch <= dq.warmup && dq.warmup <= dq.capacity, 'Invalid replay configuration.');
end

function [y,aStar,qOn]=ddqnTargets(net,tnet,X2,rew,term,gamma,dueling)
% Double-DQN target: select a* with the ONLINE network over valid actions, evaluate it with the TARGET network.
    qOn = HybridNetwork.forward(net,X2,dueling);
    nA = numActionsOf(net);
    mask = X2(:,8*nA+(1:nA)) > 0;
    live = find(~term(:));
    assert(all(any(mask(live,:),2)), 'A nonterminal DDQN transition needs a valid next action.');
    qOn(~mask) = -Inf;
    aStar = zeros(size(rew(:)));
    y = rew(:);
    if isempty(live), return; end
    [~,best] = max(qOn(live,:),[],2);
    aStar(live) = best;
    target = HybridNetwork.forward(tnet,X2(live,:),dueling);
    q = target(sub2ind(size(target),(1:numel(live))',aStar(live)));
    y(live) = y(live) + gamma*q;
end

function T=learnerSelfTest()
% Unit tests for the DQN core (protocol section 5). Pure functions only; no simulation.
    n=12; dq=dqnConfig(n); A=dq.nOut; maskSlots=8*A+(1:A); T=struct();
    geometry=struct('numNodes',2,'X',[0 100],'Y',[25 25],'BS_X',600,'BS_Y',25,'initialEnergy',2,'d0',87.7);
    estimate=0.7*ones(2,3); seen=zeros(2,3);
    far=hybridState(1,3,[2 2],[true true],[0 0],geometry,estimate,3,seen,seen,0);
    geometry.X(1)=590;
    near=hybridState(1,3,[2 2],[true true],[0 0],geometry,estimate,3,seen,seen,0);
    distanceBin=@(state) 1+mod(floor((state-1)/3^4),3);
    T.sinkUsesPhysicalDistance=distanceBin(far)==3 && distanceBin(near)==1;
    eta=struct('alpha',0.1,'gamma',0.9);
    A0=sparse(2,3); A0(1,1)=0.5; A0(2,2:3)=[2 4];
    B0=sparse(2,3); B0(2,2:3)=[7 1];
    q=qUpdate(A0,1,1,1,4,eta);
    T.tabularQUpdate=abs(q(1,1)-0.91)<1e-12;
    [qa,qb]=doubleQUpdate(A0,B0,1,1,1,[2 2],[2 3],true,eta);
    T.doubleQUpdatesSelectedTable=abs(qa(1,1)-0.64)<1e-12 && isequal(qb,B0);
    [qa,qb]=doubleQUpdate(A0,B0,1,1,1,[2 2],[2 3],false,eta);
    T.doubleQReversesSelectionAndEvaluation=isequal(qa,A0) && abs(qb(1,1)-0.28)<1e-12;
    [qa,qb]=doubleQUpdate(A0,B0,1,1,-1,[],[],true,eta);
    T.doubleQTerminal=abs(qa(1,1)-0.35)<1e-12 && isequal(qb,B0);
    % 1. Double-DQN target uses online argmax and target evaluation, over valid actions only
    net=HybridNetwork.init(dq,false,RandStream('mt19937ar','Seed',1)); tnet=HybridNetwork.init(dq,false,RandStream('mt19937ar','Seed',2));
    x=zeros(1,dq.nIn,'single'); x(8*A+[3 7 A])=1; x(9*A+5)=1;
    net.Wo(:)=0; net.bo(:)=0; net.bo([3 7 A 8])=[1 5 2 100];      % online prefers 8 (invalid) then 7
    tnet.Wo(:)=0; tnet.bo(:)=0; tnet.bo([3 7 A 8])=[9 4 1 50];     % target prefers 3 among valid
    [y,aStar]=ddqnTargets(net,tnet,x,0.5,false,0.9,false);
    T.ddqnSelectsOnlineArgmaxOverValid = aStar==7;
    T.ddqnEvaluatesWithTarget = abs(y-(0.5+0.9*4))<1e-12;            % not 0.5+0.9*9 (target max) nor 0.5+0.9*5 (online value)
    T.terminalTargetIsReward = abs(ddqnTargets(net,tnet,zeros(1,dq.nIn,'single'),0.7,true,0.9,false)-0.7)<1e-12;
    % 2. invalid-action mask: an invalid action can never be the target argmax even with the largest value
    T.invalidActionMasked = ~ismember(aStar,8);
    % 3. dueling: separate streams and Q = V + A - mean_valid(A)
    dn=HybridNetwork.init(dq,true,RandStream('mt19937ar','Seed',3));
    T.duelingHasValueStream = isfield(dn,'Wv') && isequal(size(dn.Wv),[dq.nH 1]);
    T.duelingHasAdvantageStream = isfield(dn,'Wa') && isequal(size(dn.Wa),[dq.nH dq.nOut]) && ~isfield(dn,'Wo');
    X=single(rand(RandStream('mt19937ar','Seed',4),4,dq.nIn)>0.6); [Qd,c]=HybridNetwork.forward(dn,X,true);
    V=c.h2*dn.Wv+dn.bv; adv=c.h2*dn.Wa+dn.ba; M=double(X(:,maskSlots));
    T.duelingAggregation = max(abs(Qd-(V+adv-sum(adv.*M,2)./max(1,sum(M,2)))),[],'all')<1e-12;
    % 4. finite-difference gradient checks (both architectures)
    for du=[false true]
        nt=HybridNetwork.init(dq,du,RandStream('mt19937ar','Seed',5)); Xg=double(rand(RandStream('mt19937ar','Seed',6),3,dq.nIn)>0.5);
        W=rand(RandStream('mt19937ar','Seed',7),3,dq.nOut);
        [~,cc]=HybridNetwork.forward(nt,Xg,du); g=HybridNetwork.backward(nt,cc,W,du); f=fieldnames(nt); worst=0;
        for fi=1:numel(f)
            for t=1:3
                k=1+mod(t*7919,numel(nt.(f{fi}))); h=1e-6; p=nt; p.(f{fi})(k)=p.(f{fi})(k)+h; m=nt; m.(f{fi})(k)=m.(f{fi})(k)-h;
                num=(sum(HybridNetwork.forward(p,Xg,du).*W,'all')-sum(HybridNetwork.forward(m,Xg,du).*W,'all'))/(2*h);
                worst=max(worst,abs(num-g.(f{fi})(k))/max(1,abs(num)));
            end
        end
        if du, T.gradCheckDueling=worst<1e-5; T.gradCheckDuelingErr=worst; else, T.gradCheckDDQN=worst<1e-5; T.gradCheckDDQNErr=worst; end
    end
    % 5. input encoding: bins and validity bits round-trip
    st=[1+2*3^7 6561]; xe=encodeInput(st,[4 A],9,n);
    T.encodingRoundTrip = isequal(double(xe(25:32)),[1 0 0 0 0 0 0 0]) && isequal(double(xe(8*(A-1)+(1:8))),ones(1,8)) && ...
        xe(8*A+4)==1 && xe(9*A)==1 && xe(9*A+9)==1 && nnz(xe(maskSlots))==2;
end

function A=numActionsOf(net)
    if isfield(net,'ba'), A=numel(net.ba); else, A=numel(net.bo); end
end

function [QA,QB]=doubleQUpdate(QA,QB,state,col,rew,nextStates,nextCols,updateA,cfg)
    if updateA
        choose=QA; evaluate=QB;
    else
        choose=QB; evaluate=QA;
    end
    next=0;
    if ~isempty(nextCols)
        idx=sub2ind(size(QA),nextStates,nextCols);
        [~,best]=max(choose(idx));
        next=evaluate(idx(best));
    end
    choose=qUpdate(choose,state,col,rew,next,cfg);
    if updateA, QA=choose; else, QB=choose; end
end

function stream=learnerStream(substream)
    stream=RandStream('mrg32k3a','Seed',1);
    stream.Substream=substream;
end

function res=learningResources(learner,Q,QA,QB,net,dq,sac)
    res=struct('tableSlots',0,'trainableParameters',0,'policyBytes',0, ...
        'trainingModelBytes',0,'replayBytes',0,'nonzeroTableEntries',0);
    if strcmp(learner,'sac')
        perNet=HybridNetwork.count(sac.actor);
        res.trainableParameters=3*perNet;
        res.policyBytes=8*perNet;
        res.trainingModelBytes=8*11*perNet; % actor, critics, targets, Adam first/second moments
        res.replayBytes=sac.config.capacity*(8*sac.config.nIn+17);
    elseif ~isempty(net)
        res.trainableParameters=HybridNetwork.count(net);
        res.policyBytes=8*res.trainableParameters;
        res.trainingModelBytes=4*res.policyBytes;
        res.replayBytes=dq.capacity*(8*dq.nIn+17); % two single rows, two doubles, one logical
    elseif strcmp(learner,'doubleQ')
        mem=whos('QA','QB');
        res.tableSlots=numel(QA)+numel(QB);
        res.nonzeroTableEntries=nnz(QA)+nnz(QB);
        res.policyBytes=sum([mem.bytes]);
        res.trainingModelBytes=res.policyBytes;
    else
        mem=whos('Q');
        res.tableSlots=numel(Q);
        res.nonzeroTableEntries=nnz(Q);
        res.policyBytes=mem.bytes;
        res.trainingModelBytes=res.policyBytes;
    end
end
