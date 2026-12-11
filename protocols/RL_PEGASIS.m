function res = RL_PEGASIS(wsn_env, ~, success_history, seed, app_workload, rl_mode, opts, ea)
% Energy-audit options: behaviour is the plain protocol's unless ea.chargeFailedRx or
% ea.singleLeaderAggregation is true (see eaDefaults); adds a per-node energy ledger (res.energyLedger).
%RL_PEGASIS PEGASIS with RL leader selection without forced rotation.
% Chain, packet accounting, and failure rules follow PEGASIS.m. The active policies only select the leader.
% The published report-preserving mode uses the causal Efficiency forecast.
% Legacy is the original V2/V3 36-state contextual bandit:
%   PEGASIS: leader = chain(mod(r-1, chain length) + 1), i.e. every node leads once per cycle;
%   RL-PEGASIS: epsilon-greedy over the learned value V(s) of the live chain nodes (shared table, 36
%            states: BS-distance band x E/E_avg band x longer-branch length 1-2, 3-5, >=6 hops).
%            opts.energyGuard g > 0 restricts the choice to nodes with E >= g E_avg when any exist.
% Greedy chain construction, token passing with fusion at every hop, the single leader->BS frame and
% the death rule are PEGASIS's.
% Why: the leader->BS frame is 87-92 % of PEGASIS's energy; a leader 400-550 m from the BS pays
% 0.1-0.5 J per frame at 20-45 % link success. An RL that must still let every node lead once per
% cycle only reorders leaders (mean leader BS distance identical to PEGASIS) and its TD values,
% bootstrapped with gamma = 0.9 over aliased states, grew instead of converging.
% Reward (team, per round, after the outcome): R = (D/A)(1 - e/(e+E_b)); the leader's state value
% updates V(s) += alpha (R - V(s)) (contextual bandit, optimistic initial value).
    if nargin < 6 || isempty(rl_mode); rl_mode = 'active'; end
    if nargin < 7; opts = struct(); end
    assert(any(strcmpi(rl_mode, {'active', 'noop'})), 'Unknown rl_mode %s', rl_mode);
    rl_enabled = strcmpi(rl_mode, 'active');
    cfg = struct('variant', 'RL-PEGASIS', 'mode', rl_mode, 'alpha', 0.10, 'epsilonInitial', 0.20, 'epsilonDecayPerRound', 0.99, ...
        'epsilonMinimum', 0.02, 'vInit', 0.6, 'energyGuard', 0, 'useEnergyReward', true, 'rngSeed', 500000 + seed, ...
        'energyBudgetJ', wsn_env.numNodes * wsn_env.initialEnergy / (numel(app_workload.sensing_nodes) * wsn_env.budgetHorizonRounds));
    cfg.auditTrace=false;
    if nargin<8 || isempty(ea), ea=struct(); end
    ea=eaDefaults(ea);
    cfg.leaderPolicy='legacy';
    if ea.reportPreservingPackets && ea.singleLeaderAggregation && ~ea.chargeFailedRx
        cfg.leaderPolicy='efficiency';
    end
    for f = fieldnames(opts)', cfg.(f{1}) = opts.(f{1}); end
    assert(ismember(cfg.leaderPolicy,{'legacy','budget','pressure','reserve','balance','guarded','efficiency','shield','lateReserve'}), ...
        'Unknown leader policy.');
    usesForecast=rl_enabled && ismember(cfg.leaderPolicy,{'reserve','balance','guarded','efficiency','shield','lateReserve'});
    if usesForecast
        forecastValue=zeros(36,1);
        recentLeads=zeros(1,wsn_env.numNodes);
        forecastStream=RandStream('mt19937ar','Seed',600000+seed);
    end
    rl_stream = RandStream('mt19937ar', 'Seed', cfg.rngSeed);
    rl_V = cfg.vInit * ones(36, 1);
    rl_log = cell(1, wsn_env.numRounds);     % [round leader state explored nCandidates parentLeader reward VBefore]
    m_epsilon = zeros(1, wsn_env.numRounds);
    if nargin < 5; app_workload = []; end
    use_app_workload = ~isempty(app_workload);
    rng(seed, 'twister');
    
    numNodes = wsn_env.numNodes;
    E_residual = ones(1, numNodes) * wsn_env.initialEnergy;
    is_alive = true(1, numNodes);
    has_failed = false(1, numNodes);
    
    ar = wsn_env.numRounds;
    m_alive = zeros(1, ar);
    m_totalEnergy = zeros(1, ar);
    m_scheduled = zeros(1, ar);
    m_source_avail = zeros(1, ar);
    m_source_unavail = zeros(1, ar);
    m_transmitted = zeros(1, ar);
    m_del = zeros(1, ar);
    m_lost = zeros(1, ar);
    m_unattempted = zeros(1, ar);
    m_tx_packets = zeros(1, ar);
    m_tx_energy = zeros(1, ar); m_rx_energy = zeros(1, ar); m_agg_energy = zeros(1, ar);
    m_operational_energy = zeros(1, ar);
    E_residual_history = zeros(numNodes, ar);
    is_alive_history = false(numNodes, ar);
    sensing_nodes = app_workload.sensing_nodes(:)';
    sensing_source_available_history = false(length(sensing_nodes), ar);
    m_delay = zeros(1, ar);
    m_routingEnergy = zeros(1, ar);
    m_externalFailureEnergy = zeros(1, ar);
    m_energyStdDev = zeros(1, ar);
    
    FND = NaN; HND = NaN; LND = NaN;
    
    ea.auditTrace=cfg.auditTrace;
    if ~strcmp(cfg.leaderPolicy,'legacy')
        assert(ea.reportPreservingPackets && ea.singleLeaderAggregation && ~ea.chargeFailedRx, ...
            'Revised leader policies assume the published shared chain accounting.');
    end
    led = struct('txChainJ', zeros(1, numNodes), 'txBSJ', zeros(1, numNodes), 'rxJ', zeros(1, numNodes), 'aggJ', zeros(1, numNodes), 'nTx', zeros(1, numNodes), 'nTxBS', zeros(1, numNodes), 'nRx', zeros(1, numNodes), 'nRxFailed', zeros(1, numNodes), 'nLinkFail', zeros(1, numNodes), 'reportsForwarded', zeros(1, numNodes), 'nLead', zeros(1, numNodes), 'nTxFail', zeros(1, numNodes), 'nBSFail', zeros(1, numNodes), 'nGenerated', zeros(1, numNodes)); ledHist = cell(1, wsn_env.numRounds);
    if cfg.auditTrace
        led.failure=zeros(numNodes,4); % role, remaining J, required J, reports
        trace.leader=zeros(ar,1); trace.leaderStartJ=nan(ar,1);
        trace.leaderDistanceM=nan(ar,1); trace.reportsAtLeader=zeros(ar,1);
        trace.requiredSinkJ=nan(ar,1); trace.energyBeforeSinkJ=nan(ar,1);
        trace.chainLength=zeros(ar,1); trace.offeredAtLiveNodes=zeros(ar,1);
        trace.edgeMeters=zeros(ar,1); trace.firstFailure=zeros(numNodes,5);
    end
    chain = buildChain(wsn_env, is_alive);
    last_alive = is_alive;
    if usesForecast, link=forecastLinks(chain,wsn_env); end
    
    for r = 1:ar
        % Natural baseline evaluation - no artificial node failure
        m_externalFailureEnergy(r) = 0;
        
        is_alive = is_alive & (E_residual > 0) & ~has_failed;
        num_alive = sum(is_alive);
        energy_start = sum(E_residual);
        aliveAtStart=is_alive;
        
        if num_alive == 0
            if isnan(LND); LND = r-1; end
            m_scheduled(r) = length(app_workload.sensing_nodes);
            m_source_avail(r) = 0; m_source_unavail(r) = m_scheduled(r);
            m_transmitted(r) = 0; m_del(r) = 0; m_lost(r) = 0;
            m_alive(r) = 0; m_totalEnergy(r) = sum(E_residual);
            m_operational_energy(r) = 0; m_routingEnergy(r) = 0;
            E_residual_history(:,r) = E_residual(:); is_alive_history(:,r) = is_alive(:); ledHist{r} = led;
            continue;
        end
        
        if isnan(FND) && num_alive < numNodes; FND = r; end
        if isnan(HND) && num_alive <= numNodes/2; HND = r; end
        
        if any(is_alive ~= last_alive)
            chain = buildChain(wsn_env, is_alive);
            last_alive = is_alive;
            if usesForecast, link=forecastLinks(chain,wsn_env); end
        end
        
        % Fetch identical common environment realization (channel outcomes are read only after a frame is paid for)
        
        % Workload determination & Lifecycle Accounting
        if use_app_workload
            scheduled_this_round = length(app_workload.sensing_nodes); % 10 scheduled opportunities
            obs_today = app_workload.round_obs{r};
            num_today = length(obs_today);
            
            node_reports = zeros(1, numNodes);
            node_unattempted = zeros(1, numNodes);
            source_avail_this_round = 0;
            dead_station_count = 0;
            for o_idx = obs_today
                s_node = app_workload.obs_src_nodes(o_idx);
                if is_alive(s_node)
                    node_reports(s_node) = node_reports(s_node) + 1; led.nGenerated(s_node) = led.nGenerated(s_node) + 1;
                    node_unattempted(s_node) = node_unattempted(s_node) + 1;
                    source_avail_this_round = source_avail_this_round + 1;
                    sensing_source_available_history(sensing_nodes == s_node, r) = true;
                else
                    dead_station_count = dead_station_count + 1;
                end
            end
            
            no_data_count = scheduled_this_round - num_today;
            source_unavail_this_round = no_data_count + dead_station_count;
        else
            scheduled_this_round = numNodes;
            node_reports = zeros(1, numNodes);
            node_reports(is_alive) = 1;
            node_unattempted = double(is_alive);
            source_avail_this_round = sum(is_alive);
            source_unavail_this_round = numNodes - source_avail_this_round;
        end
        
        % Conservation Check: scheduled = source_available + source_unavailable
        assert(scheduled_this_round == source_avail_this_round + source_unavail_this_round, ...
            'Scheduled conservation failed: scheduled != available + unavailable');
        
        m_scheduled(r) = scheduled_this_round;
        m_source_avail(r) = source_avail_this_round;
        m_source_unavail(r) = source_unavail_this_round;
        
        tx_attempts_this_round = 0; tx_packets_this_round = 0; lost_this_round = 0;
        tx_e_round = 0; rx_e_round = 0; agg_e_round = 0;
        
        if source_avail_this_round == 0
            m_alive(r) = num_alive;
            m_totalEnergy(r) = sum(E_residual);
            m_operational_energy(r) = sum(E_residual(is_alive));
            m_del(r) = 0;
            m_lost(r) = 0;
            m_delay(r) = NaN;
            m_routingEnergy(r) = 0;
            E_residual_history(:,r) = E_residual(:); is_alive_history(:,r) = is_alive(:); ledHist{r} = led;
            alive_energies = E_residual(is_alive);
            if length(alive_energies) > 1
                m_energyStdDev(r) = std(alive_energies);
            else
                m_energyStdDev(r) = 0;
            end
            continue;
        end
        
        leader_idx_in_chain = mod(r - 1, length(chain)) + 1;
        leader = chain(leader_idx_in_chain);
        parent_leader = leader;
        if rl_enabled
            epsilon = max(cfg.epsilonMinimum, cfg.epsilonInitial * cfg.epsilonDecayPerRound^(r-1)); m_epsilon(r) = epsilon;
            cands = chain;
            if cfg.energyGuard > 0
                ok = E_residual(chain) >= cfg.energyGuard * mean(E_residual(chain)); if any(ok), cands = chain(ok); end
            end
            if usesForecast || strcmp(cfg.leaderPolicy,'legacy')
                cs = pegasisStates(chain,cands,wsn_env,E_residual); v = rl_V(cs)';
            else
                [cands,pressure]=pegasis_leader_budget(chain,node_reports,E_residual,wsn_env,cfg.leaderPolicy);
                cs=pegasisStates(chain,cands,wsn_env,E_residual);
                v=rl_V(cs).'-pressure;
            end
            explored = rand(rl_stream) < epsilon;
            if explored, k = randi(rl_stream, numel(cands)); else, best = find(v == max(v)); k = best(randi(rl_stream, numel(best))); end
            leader=cands(k);
            updateForecast=false;
            if usesForecast
                m=pegasis_leader_forecast(chain,node_reports,E_residual,link);
                ownCost=max(m.headCost,link.sink);
                allowance=E_residual(chain)./ownCost;
                head= find(chain==leader,1);
                allowed=true(size(chain));
                choiceStream=rl_stream;
                switch cfg.leaderPolicy
                    case 'lateReserve'
                        % Protect late duty only when an alternative reduces predicted failures.
                        allowed=m.failures<=m.failures(head)-0.10 & m.goodput>=0.50*m.goodput(head);
                        updateForecast=numel(chain)<=wsn_env.numNodes/2+2 && m.headRisk(head)>0.10 ...
                            && any(allowed);
                        choiceStream=forecastStream;
                    case 'guarded'
                        updateForecast=m.headRisk(head)>0.10 || allowance(head)<4;
                    case 'shield'
                        updateForecast=m.headRisk(head)>0.15 || allowance(head)<2;
                    otherwise
                        updateForecast=true;
                end
                if updateForecast
                    [leader,state,explored,score]=forecastChoice(chain,allowance,m,recentLeads, ...
                        link,forecastValue,source_avail_this_round,cfg,epsilon,choiceStream,allowed);
                    head=find(chain==leader,1);
                    cands=chain; k=head; cs(k)=state; v(k)=score;
                end
                recentLeads(chain)=0.90*recentLeads(chain);
                recentLeads(leader)=recentLeads(leader)+0.10;
            end
            leader_idx_in_chain = find(chain == leader, 1);
            rl_log{r} = [r, leader, cs(k), double(explored), numel(cands), parent_leader, NaN, v(k)];
        end
        
        if cfg.auditTrace
            trace.leader(r)=leader; trace.leaderStartJ(r)=E_residual(leader);
            trace.leaderDistanceM(r)=hypot(wsn_env.X(leader)-wsn_env.BS_X,wsn_env.Y(leader)-wsn_env.BS_Y);
            trace.chainLength(r)=numel(chain); trace.offeredAtLiveNodes(r)=source_avail_this_round;
            trace.edgeMeters(r)=sum(hypot(diff(wsn_env.X(chain)),diff(wsn_env.Y(chain))));
        end
        succ_matrix = success_history(:,:,r);
        led.nLead(leader) = led.nLead(leader) + 1;
        report_delays = zeros(1, numNodes);
        
        for i = 1:(leader_idx_in_chain - 1)
            curr = chain(i);
            next_hop = chain(i+1);
            if is_alive(curr) && is_alive(next_hop)
                [E_residual, node_reports, node_unattempted, report_delays, is_alive, te, re, ae, att, packets, lost, led] = passToken(...
                    curr, next_hop, E_residual, node_reports, node_unattempted, report_delays, ...
                    wsn_env, succ_matrix, is_alive, ea, led);
                tx_e_round=tx_e_round+te; rx_e_round=rx_e_round+re; agg_e_round=agg_e_round+ae;
                tx_attempts_this_round=tx_attempts_this_round+att; tx_packets_this_round=tx_packets_this_round+packets;
                lost_this_round=lost_this_round+lost;
            end
        end
        
        for i = length(chain):-1:(leader_idx_in_chain + 1)
            curr = chain(i);
            next_hop = chain(i-1);
            if is_alive(curr) && is_alive(next_hop)
                [E_residual, node_reports, node_unattempted, report_delays, is_alive, te, re, ae, att, packets, lost, led] = passToken(...
                    curr, next_hop, E_residual, node_reports, node_unattempted, report_delays, ...
                    wsn_env, succ_matrix, is_alive, ea, led);
                tx_e_round=tx_e_round+te; rx_e_round=rx_e_round+re; agg_e_round=agg_e_round+ae;
                tx_attempts_this_round=tx_attempts_this_round+att; tx_packets_this_round=tx_packets_this_round+packets;
                lost_this_round=lost_this_round+lost;
            end
        end
        
        if cfg.auditTrace
            trace.reportsAtLeader(r)=node_reports(leader); trace.energyBeforeSinkJ(r)=E_residual(leader);
        end
        del_this_round = 0; delay_sum_this_round = 0;
        if is_alive(leader)
            reports_carried = node_reports(leader);
            if reports_carried > 0
                E_agg = wsn_env.E_DA * wsn_env.packetSize * reports_carried * ~ea.singleLeaderAggregation;   % fusion already charged at each reception
                if E_residual(leader) >= E_agg
                    E_residual(leader) = E_residual(leader) - E_agg;
                    agg_e_round = agg_e_round + E_agg; led.aggJ(leader) = led.aggJ(leader) + E_agg;
                    d_bs = sqrt((wsn_env.X(leader)-wsn_env.BS_X)^2 + (wsn_env.Y(leader)-wsn_env.BS_Y)^2);
                    bits = wsn_env.packetSize * (1 + ea.reportPreservingPackets * (reports_carried - 1));
                    E_tx = tx_energy(bits, d_bs, wsn_env);
                    if cfg.auditTrace, trace.requiredSinkJ(r)=E_tx; end
                    if E_residual(leader) >= E_tx
                        E_residual(leader) = E_residual(leader) - E_tx;
                        tx_e_round = tx_e_round + E_tx; tx_packets_this_round = tx_packets_this_round + 1; led.txBSJ(leader) = led.txBSJ(leader) + E_tx; led.nTxBS(leader) = led.nTxBS(leader) + 1;
                        tx_attempts_this_round = tx_attempts_this_round + node_unattempted(leader);
                        node_unattempted(leader) = 0;
                        led.nBSFail(leader) = led.nBSFail(leader) + ~succ_matrix(leader, numNodes+1);   % counts failed BS frames
                        if succ_matrix(leader, numNodes+1)
                            del_this_round = del_this_round + reports_carried;
                            hopSeconds = hop_delay(bits, d_bs, wsn_env);
                            delay_sum_this_round = delay_sum_this_round + report_delays(leader) + reports_carried * hopSeconds;
                        else
                            lost_this_round = lost_this_round + reports_carried;
                        end
                        node_reports(leader) = 0;
                        % If BS link fails, reports are lost in transit
                    else
                        % Leader cannot afford BS TX: retains energy, operationally dead
                        if cfg.auditTrace, led.failure(leader,:)=[3,E_residual(leader),E_tx,reports_carried]; end
                        is_alive(leader) = false;
                        lost_this_round = lost_this_round + reports_carried - node_unattempted(leader);
                        node_reports(leader) = node_unattempted(leader);
                    end
                else
                    % Leader cannot afford Aggregation: retains energy, operationally dead
                    if cfg.auditTrace, led.failure(leader,:)=[4,E_residual(leader),E_agg,reports_carried]; end
                    is_alive(leader) = false;
                    lost_this_round = lost_this_round + reports_carried - node_unattempted(leader);
                    node_reports(leader) = node_unattempted(leader);
                end
            end
        end
        
        % Reports still held by a live node at route end have already been
        % attempted upstream, except that node's own unattempted source data.
        for i = 1:numNodes
            if node_reports(i) > node_unattempted(i)
                lost_this_round = lost_this_round + node_reports(i) - node_unattempted(i);
                node_reports(i) = node_unattempted(i);
            end
        end

        % Count distinct application reports after their first actual RF transmission.
        m_transmitted(r) = tx_attempts_this_round;
        m_tx_packets(r) = tx_packets_this_round;
        assert(lost_this_round >= 0 && tx_attempts_this_round == del_this_round + lost_this_round, ...
            'Report-attempt conservation failed');
        m_unattempted(r) = source_avail_this_round - tx_attempts_this_round;
        assert(m_unattempted(r) >= 0 && tx_attempts_this_round <= source_avail_this_round, ...
            'Attempted reports exceed source-available reports');
        m_del(r) = del_this_round;
        m_lost(r) = lost_this_round;
        
        % Assertions on energy bounds
        assert(all(E_residual >= 0), 'Residual energy cannot be negative');
        assert(all(E_residual <= wsn_env.initialEnergy + 1e-12), 'Residual energy cannot exceed initial energy');
        
        is_alive = is_alive & (E_residual > 0) & ~has_failed;
        if cfg.auditTrace
            for lostNode=find(aliveAtStart & ~is_alive)
                detail=led.failure(lostNode,:);
                if detail(1)==0, detail=[6,E_residual(lostNode),0,0]; end
                trace.firstFailure(lostNode,:)=[r,detail];
            end
        end
        energy_end = sum(E_residual);
        actual_expended = tx_e_round + rx_e_round + agg_e_round;
        assert(actual_expended >= 0 && abs((energy_start - energy_end) - actual_expended) <= 1e-10, ...
            'Physical energy accounting does not close');
        assert(energy_end <= energy_start + 1e-12, 'Total physical residual energy cannot increase');
        if rl_enabled
            R_round = rlRoundReward(del_this_round, source_avail_this_round, actual_expended, cfg);
            s = rl_log{r}(3);
            if updateForecast
                h=leader_idx_in_chain;
                expected=forecastReward(m.goodput(h),source_avail_this_round,m.totalCost(h),cfg);
                deaths=num_alive-nnz(is_alive);
                actual=forecastReward(del_this_round,source_avail_this_round,actual_expended,cfg);
                residual=actual-expected-0.35*(deaths-m.failures(h));
                forecastValue(s)=forecastValue(s)+cfg.alpha*(max(-1,min(1,residual))-forecastValue(s));
            else
                rl_V(s)=rl_V(s)+cfg.alpha*(R_round-rl_V(s));
            end
            rl_log{r}(7)=R_round;
        end
        
        m_alive(r) = sum(is_alive);
        m_totalEnergy(r) = energy_end;
        m_operational_energy(r) = sum(E_residual(is_alive));
        if isnan(FND) && m_alive(r) < numNodes; FND = r; end
        if isnan(HND) && m_alive(r) <= numNodes/2; HND = r; end
        if del_this_round > 0
            m_delay(r) = delay_sum_this_round / del_this_round;
        else
            m_delay(r) = NaN;
        end
        m_routingEnergy(r) = actual_expended;
        m_tx_energy(r) = tx_e_round; m_rx_energy(r) = rx_e_round; m_agg_energy(r) = agg_e_round;
        E_residual_history(:,r) = E_residual(:); is_alive_history(:,r) = is_alive(:); ledHist{r} = led;
        alive_energies = E_residual(is_alive);
        if length(alive_energies) > 1
            m_energyStdDev(r) = std(alive_energies);
        else
            m_energyStdDev(r) = 0;
        end
    end
    
    res = struct();
    res.configuredRounds = wsn_env.numRounds;
    res.actualRoundsSimulated = find(~isnan(m_alive), 1, 'last');
    if isempty(res.actualRoundsSimulated); res.actualRoundsSimulated = ar; end
    res.wsn_env = wsn_env;
    res.aliveNodes = m_alive;
    res.totalResidualEnergy = m_totalEnergy;
    res.operationalResidualEnergy = m_operational_energy;
    res.E_residual_history = E_residual_history;
    res.is_alive_history = is_alive_history;
    res.sensingNodes = sensing_nodes;
    res.sensingSourceAvailableHistory = sensing_source_available_history;
    
    % Explicit Report Lifecycle Counters
    res.scheduledReports = m_scheduled;
    res.sourceAvailableReports = m_source_avail;
    res.sourceUnavailableReports = m_source_unavail;
    res.transmittedReports = m_transmitted;
    res.deliveredReports = m_del;
    res.lostInTransitReports = m_lost;
    res.availableButUnattemptedReports = m_unattempted;
    res.actualTxPacketAttempts = m_tx_packets;
    res.txEnergyExpended = m_tx_energy; res.rxEnergyExpended = m_rx_energy; res.aggregationEnergyExpended = m_agg_energy;
    res.actualEnergyExpendedThisRound = m_routingEnergy;
    
    res.totalScheduledReports = sum(m_scheduled(~isnan(m_scheduled)));
    res.totalSourceAvailableReports = sum(m_source_avail(~isnan(m_source_avail)));
    res.totalSourceUnavailableReports = sum(m_source_unavail(~isnan(m_source_unavail)));
    res.totalTransmittedReports = sum(m_transmitted(~isnan(m_transmitted)));
    res.totalDeliveredReports = sum(m_del(~isnan(m_del)));
    res.totalLostInTransitReports = sum(m_lost(~isnan(m_lost)));
    
    % Metric Definitions (Prompt Section 13)
    % C. Transmission success ratio: delivered / transmitted
    res.transmissionSuccessRatio = (res.totalDeliveredReports / max(1, res.totalTransmittedReports)) * 100;
    
    % Backward compatibility mappings
    res.generatedSourceReports = m_source_avail;
    res.deliveredSourceReports = m_del;
    res.totalGeneratedReports = res.totalSourceAvailableReports;
    
    res.averageEndToEndDelay = m_delay;
    res.routingEnergyConsumedThisRound = m_routingEnergy;
    res.externalFailureEnergy = m_externalFailureEnergy;
    res.energyStdDev = m_energyStdDev;
    res.FND = FND; res.HND = HND; res.LND = LND;
    res.finalNodeEnergies = E_residual;
    res.minResidualEnergy = min(E_residual);
    res.maxResidualEnergy = max(E_residual);
    res.energyLedger = led; res.energyAuditOptions = ea; res.energyLedgerHistory = ledHist;
    res.rlConfig = cfg; res.rlV = rl_V; res.epsilonHistory = m_epsilon;
    if cfg.auditTrace, res.auditTrace=trace; end
    if usesForecast, res.forecastValue=forecastValue; end
    res.rlDecisionLog = vertcat(rl_log{:});
    res.rlDecisionLogColumns = {'round', 'leader', 'state', 'explored', 'nCandidates', 'parentLeader', 'reward', 'VBefore'};
end

function link=forecastLinks(chain,env)
    x=env.X(chain); y=env.Y(chain);
    edge=hypot(diff(x),diff(y));
    sink=hypot(x-env.BS_X,y-env.BS_Y);
    link.edge=arrayfun(@(d) tx_energy(env.packetSize,d,env),edge);
    link.sink=arrayfun(@(d) tx_energy(env.packetSize,d,env),sink);
    link.edgePrior=distancePrior(edge,env.riverLength*0.8);
    link.sinkPrior=distancePrior(sink,env.riverLength*1.2);
    link.sinkBand=1+(sink>=env.d0)+(sink>=2*env.d0)+(sink>=3*env.d0);
    link.rxFuse=rx_energy(env.packetSize,env)+env.packetSize*env.E_DA;
end

function p=distancePrior(distance,scale)
% Mean of the clipped uniform perturbation in generate_scenario.
    lo=1-distance/scale-0.15;
    hi=lo+0.30;
    excess=@(bound) (max(hi-bound,0).^2-max(lo-bound,0).^2)/0.60;
    p=0.10+excess(0.10)-excess(0.95);
end

function [leader,state,explored,best]=forecastChoice(chain,allowance,m,recent,link,values,offered,cfg,epsilon,stream,allowed)
    reserveBand=1+(allowance>=4)+(allowance>=12);
    liveBand=1+(numel(chain)>4)+(numel(chain)>8);
    states=link.sinkBand+4*(reserveBand-1)+12*(liveBand-1);
    quality=forecastReward(m.goodput,offered,m.totalCost,cfg);
    pressure=0.14; repetition=0.035;
    if strcmp(cfg.leaderPolicy,'balance'), pressure=0.32; repetition=0.08; end
    score=quality-0.35*m.failures-pressure*m.pressure-repetition*recent(chain)+0.30*values(states)';
    if ismember(cfg.leaderPolicy,{'shield','lateReserve'})
        score=quality-0.65*m.failures-0.12*m.pressure-0.025*recent(chain)+0.15*values(states)';
    end
    score(~allowed)=-Inf;
    % Exploration stays near credible choices and never uses current-channel outcomes.
    explored=rand(stream)<epsilon;
    if explored, choices=find(score>=max(score)-0.05); else, choices=find(score==max(score)); end
    selected=choices(randi(stream,numel(choices)));
    leader=chain(selected); state=states(selected); best=score(selected);
end

function value=forecastReward(delivered,offered,cost,cfg)
    deliveredFraction=delivered/offered;
    value=deliveredFraction./(1+cost/(offered*cfg.energyBudgetJ));
    if ismember(cfg.leaderPolicy,{'efficiency','shield','lateReserve'})
        % Stabilize the efficiency utility at zero and retain a separate delivery term.
        equivalentReports=(cost+cfg.energyBudgetJ/4)/(2*cfg.energyBudgetJ);
        efficiency=delivered./(delivered+equivalentReports);
        value=0.25*deliveredFraction+0.75*efficiency;
    end
end

function s = pegasisStates(chain, cands, env, E)
% Decision-time state of each candidate: BS-distance band, E/E_avg band (chain nodes), longer-branch hops.
    L = numel(chain); s = zeros(size(cands)); Eavg = max(1e-12, mean(E(chain)));
    for q = 1:numel(cands)
        nd = cands(q); pos = find(chain == nd, 1);
        dbs = hypot(env.X(nd) - env.BS_X, env.Y(nd) - env.BS_Y);
        f1 = 1 + (dbs >= env.d0) + (dbs >= 2 * env.d0) + (dbs >= 3 * env.d0);
        ratio = E(nd) / Eavg; f2 = 1 + (ratio >= 0.8) + (ratio > 1.2);
        br = max(pos - 1, L - pos); f3 = 1 + (br >= 3) + (br >= 6);
        s(q) = f1 + 4 * (f2 - 1) + 12 * (f3 - 1);
    end
end

function R = rlRoundReward(delivered, available, energyJ, cfg)
% Valid-report delivery of the round discounted by its energy per available report relative to the
% sustainable budget E_b (R in [0, 1]); without the energy term R = delivered / available.
    if available == 0, R = 0; return; end
    e = energyJ / available; R = delivered / available;
    if cfg.useEnergyReward, R = R * (1 - e / (e + cfg.energyBudgetJ)); end
end

function chain = buildChain(wsn_env, is_alive)
    alive_idx = find(is_alive);
    if isempty(alive_idx)
        chain = [];
        return;
    end
    max_d = -1; start_node = alive_idx(1);
    for i = 1:length(alive_idx)
        n = alive_idx(i);
        d = sqrt((wsn_env.X(n)-wsn_env.BS_X)^2 + (wsn_env.Y(n)-wsn_env.BS_Y)^2);
        if d > max_d
            max_d = d; start_node = n;
        end
    end
    chain = start_node;
    unvisited = alive_idx(alive_idx ~= start_node);
    curr = start_node;
    while ~isempty(unvisited)
        min_d = inf; next_node = unvisited(1);
        for i = 1:length(unvisited)
            n = unvisited(i);
            d = sqrt((wsn_env.X(curr)-wsn_env.X(n))^2 + (wsn_env.Y(curr)-wsn_env.Y(n))^2);
            if d < min_d
                min_d = d; next_node = n;
            end
        end
        chain = [chain, next_node];
        curr = next_node;
        unvisited = unvisited(unvisited ~= next_node);
    end
end

function [E_residual, node_reports, node_unattempted, report_delays, is_alive, tx_e, rx_e, agg_e, attempts, packets, lost_reports, led] = passToken(curr, next_hop, E_residual, node_reports, node_unattempted, report_delays, wsn_env, succ_matrix, is_alive, ea, led)
% PEGASIS token pass with a per-node energy ledger (led). Behaviour is the original's unless
% ea.chargeFailedRx: the receiver's radio is on for the whole frame, so a frame lost on the link still
% costs it E_rx (nothing is fused); a receiver that cannot pay this required reception is unavailable.
    tx_e = 0; rx_e = 0; agg_e = 0; attempts = 0; packets = 0; lost_reports = 0;
    reports_carried = node_reports(curr);
    if reports_carried == 0; return; end
    d = sqrt((wsn_env.X(curr)-wsn_env.X(next_hop))^2 + (wsn_env.Y(curr)-wsn_env.Y(next_hop))^2);
    bits = wsn_env.packetSize * (1 + ea.reportPreservingPackets * (reports_carried - 1));
    E_tx = tx_energy(bits, d, wsn_env);
    if E_residual(curr) >= E_tx
        E_residual(curr) = E_residual(curr) - E_tx;
        led.txChainJ(curr) = led.txChainJ(curr) + E_tx; led.nTx(curr) = led.nTx(curr) + 1;
        led.reportsForwarded(curr) = led.reportsForwarded(curr) + reports_carried - node_unattempted(curr);
        tx_e = E_tx; packets = 1; attempts = node_unattempted(curr); node_unattempted(curr) = 0;
        E_rx = rx_energy(bits, wsn_env);
        if succ_matrix(curr, next_hop)
            % Intermediate node pays RX + aggregation cost (PEGASIS paper: fusion at every hop)
            E_agg = wsn_env.E_DA * wsn_env.packetSize * reports_carried;
            if E_residual(next_hop) >= (E_rx + E_agg)
                E_residual(next_hop) = E_residual(next_hop) - E_rx - E_agg;
                rx_e = E_rx; agg_e = E_agg;
                led.rxJ(next_hop) = led.rxJ(next_hop) + E_rx; led.aggJ(next_hop) = led.aggJ(next_hop) + E_agg; led.nRx(next_hop) = led.nRx(next_hop) + 1;
                node_reports(next_hop) = node_reports(next_hop) + reports_carried;
                hopSeconds = hop_delay(bits, d, wsn_env);
                report_delays(next_hop) = report_delays(next_hop) + report_delays(curr) + reports_carried * hopSeconds;
            else
                % next_hop retains residual energy; cannot afford RX+agg -> operationally dead
                if ea.auditTrace, led.failure(next_hop,:)=[2,E_residual(next_hop),E_rx+E_agg,reports_carried]; end
                is_alive(next_hop) = false;
                lost_reports = reports_carried;
            end
        else
            lost_reports = reports_carried;
            led.nLinkFail(next_hop) = led.nLinkFail(next_hop) + 1; led.nTxFail(curr) = led.nTxFail(curr) + 1;
            if ea.chargeFailedRx
                if E_residual(next_hop) >= E_rx
                    E_residual(next_hop) = E_residual(next_hop) - E_rx; rx_e = E_rx;
                    led.rxJ(next_hop) = led.rxJ(next_hop) + E_rx; led.nRxFailed(next_hop) = led.nRxFailed(next_hop) + 1;
                else
                    if ea.auditTrace, led.failure(next_hop,:)=[5,E_residual(next_hop),E_rx,reports_carried]; end
                    is_alive(next_hop) = false;
                end
            end
        end
        node_reports(curr) = 0; report_delays(curr) = 0;
    else
        % curr retains residual energy; cannot afford TX -> operationally dead
        if ea.auditTrace, led.failure(curr,:)=[1,E_residual(curr),E_tx,reports_carried]; end
        is_alive(curr) = false;
        lost_reports = reports_carried - node_unattempted(curr);
        node_reports(curr) = node_unattempted(curr); report_delays(curr) = 0;
    end
end

function ea = eaDefaults(ea)
% Energy-audit options; both false = the original accounting (reproduced exactly).
%   chargeFailedRx          a frame lost on a chain link still costs the receiver E_rx
%   singleLeaderAggregation the leader's fusion is charged once, at reception (not again before the BS frame)
%   reportPreservingPackets a frame carrying m station reports is m packets long (each report keeps its
%                           packetSize bits, as RL-Hybrid already charges); otherwise one packet per frame
    d = struct('chargeFailedRx', false, 'singleLeaderAggregation', false, 'reportPreservingPackets', false);
    for f = fieldnames(d)', if ~isfield(ea, f{1}), ea.(f{1}) = d.(f{1}); end, end
end
