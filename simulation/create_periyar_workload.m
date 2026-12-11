function W = create_periyar_workload(T, cfg)
% CREATE_PERIYAR_WORKLOAD Replay complete measured station-month tuples.
% A short run takes the prefix of the fixed schedule.
    assert(isscalar(cfg.numRounds) && cfg.numRounds >= 1 && cfg.numRounds == fix(cfg.numRounds) ...
        && cfg.numRounds <= cfg.scheduleRounds, 'Invalid run horizon.');
    parameters = ["pH","Conductivity","TDS"];
    expectedUnits = ["",string(char(181))+"S/cm","mg/L"];
    n = cfg.numNodes;
    source = zeros(12,n,numel(parameters));
    for p = 1:numel(parameters)
        indices = find(T.Parameter == parameters(p));
        assert(all(T.Unit(indices) == expectedUnits(p)), 'Unexpected %s units.', parameters(p));
        good = T.Status(indices) == "measured" & isfinite(T.Value(indices));
        if p == 1
            good = good & T.Value(indices) >= 0 & T.Value(indices) <= 14;
        else
            good = good & T.Value(indices) > 0;
        end
        indices = indices(good);
        index = sub2ind([12,n,numel(parameters)], T.MonthNumber(indices), T.NodeID(indices), ...
            repmat(p,numel(indices),1));
        source(index) = indices;
    end
    eligible = all(source > 0, 3);
    monthEdges = floor((0:12) * cfg.scheduleRounds / 12);
    assert(all(diff(monthEdges) > 0), 'Schedule requires at least one round per month.');
    fullReportCount = sum(diff(monthEdges).' .* sum(eligible,2));
    if cfg.scheduleRounds == 500
        assert(fullReportCount == 5754, 'Unexpected valid report count on the 500-round schedule.');
    end
    monthOfRound = repelem(1:12,diff(monthEdges));
    monthOfRound = monthOfRound(1:cfg.numRounds);

    W.numRounds = cfg.numRounds;
    W.sensing_nodes = cfg.sensingNodes;
    W.round_obs = cell(1,cfg.numRounds);
    W.obs_src_nodes = zeros(cfg.numRounds*n,1);
    W.sourceRows = zeros(cfg.numRounds*n,numel(parameters));
    W.sourceDates = NaT(cfg.numRounds*n,numel(parameters));
    W.sourceMonth = strings(cfg.numRounds*n,1);
    W.sourceCodes = strings(cfg.numRounds*n,1);
    W.measurements = zeros(cfg.numRounds*n,numel(parameters));
    W.parameters = parameters;
    W.units = expectedUnits;
    count = 0;
    for round = 1:cfg.numRounds
        m = monthOfRound(round);
        nodes = find(eligible(m,:));
        ids = count+(1:numel(nodes));
        W.round_obs{round} = ids;
        if ~isempty(ids)
            src = reshape(source(m,nodes,:),numel(nodes),numel(parameters));
            W.obs_src_nodes(ids) = nodes;
            W.sourceRows(ids,:) = reshape(T.WorksheetRow(src(:)),size(src));
            W.sourceDates(ids,:) = reshape(T.SamplingDate(src(:)),size(src));
            W.sourceMonth(ids) = compose("2024-%02d",m);
            W.sourceCodes(ids) = cfg.stationCodes(nodes);
            W.measurements(ids,:) = reshape(T.Value(src(:)),size(src));
        end
        count = count+numel(ids);
    end
    W.obs_src_nodes = W.obs_src_nodes(1:count);
    W.sourceRows = W.sourceRows(1:count,:);
    W.sourceDates = W.sourceDates(1:count,:);
    W.sourceMonth = W.sourceMonth(1:count);
    W.sourceCodes = W.sourceCodes(1:count);
    W.measurements = W.measurements(1:count,:);
    W.offeredPerRound = cellfun(@numel,W.round_obs);
    W.totalScheduledReports = cfg.numRounds*n;
    W.totalAvailableDataReports = count;
    W.totalUnavailableDataReports = W.totalScheduledReports-count;
    W.monthOfRound = monthOfRound;
    W.monthWindows = [monthEdges(1:end-1).'+1, monthEdges(2:end).'];
    W.eligibleStationMonths = eligible;
end
