function m = extract_metrics(res, env, offeredPerRound)
% EXTRACT_METRICS Normalize protocol counters and compute explicit delivery rates.
    N = env.numNodes;
    if isfield(res, 'isAliveHistory')
        A = res.isAliveHistory; del = res.deliveredPerRound; sch = res.scheduledPerRound;
        E = res.residualEnergyHistory; ex = res.actualEnergyExpendedPerRound;
        delay = res.meanEndToEndDelayPerRound;
        gen = res.sourceAvailablePerRound; att = res.actualTxAttemptReportsPerRound;
        lost = res.stageLossPerRound; unatt = res.unattemptedPerRound;
    else
        A = res.is_alive_history; del = res.deliveredReports; sch = res.scheduledReports;
        E = res.E_residual_history; ex = res.actualEnergyExpendedThisRound;
        delay = res.averageEndToEndDelay;
        gen = res.sourceAvailableReports; att = res.transmittedReports;
        lost = res.lostInTransitReports; unatt = res.availableButUnattemptedReports;
    end
    m.nominalPerRound = sch(:)';
    m.offeredPerRound = offeredPerRound(:)';
    m.generatedPerRound = gen(:)';
    m.attemptedPerRound = att(:)';
    m.deliveredPerRound = del(:)';
    m.lostPerRound = lost(:)';
    m.unattemptedPerRound = unatt(:)';
    assert(numel(m.offeredPerRound) == env.numRounds, 'Invalid offered workload horizon.');
    counts = [m.nominalPerRound; m.offeredPerRound; m.generatedPerRound; ...
        m.attemptedPerRound; m.deliveredPerRound; m.lostPerRound; m.unattemptedPerRound];
    assert(all(isfinite(counts) & counts >= 0 & counts == fix(counts),'all'), 'Invalid report counts.');
    assert(all(m.generatedPerRound <= m.offeredPerRound & m.offeredPerRound <= m.nominalPerRound), ...
        'Generated, offered and nominal report counts are inconsistent.');
    assert(all(m.generatedPerRound == m.attemptedPerRound+m.unattemptedPerRound ...
        & m.attemptedPerRound == m.deliveredPerRound+m.lostPerRound), 'Report conservation failed.');

    m.nominal = sum(m.nominalPerRound);
    m.offered = sum(m.offeredPerRound);
    m.generated = sum(m.generatedPerRound);
    m.attempted = sum(m.attemptedPerRound);
    m.delivered = sum(m.deliveredPerRound);
    m.lost = sum(m.lostPerRound);
    m.unattempted = sum(m.unattemptedPerRound);
    m.cumDelivered = cumsum(m.deliveredPerRound);
    m.cumDeliveryRatioPct = 100*divide(m.cumDelivered,cumsum(m.offeredPerRound));
    m.cumSourcePDRPct = 100*divide(m.cumDelivered,cumsum(m.generatedPerRound));
    m.deliveryRatioPct = m.cumDeliveryRatioPct(end);
    m.sourcePDRPct = m.cumSourcePDRPct(end);

    m.nodeEnergy = E;
    m.nodeAlive = logical(A);
    m.alive = sum(A,1);
    m.dead = N - m.alive;
    m.energy = sum(E,1);
    m.residual = m.energy(end);
    m.usableEnergy = sum(E .* A,1);
    m.usableResidual = m.usableEnergy(end);
    m.energyClosureError = abs(sum(ex) + m.residual - N*env.initialEnergy);
    m.epr = divide(sum(ex),m.delivered);
    delay = delay(:)';
    delay(m.deliveredPerRound == 0) = NaN;
    m.delay = delay;
    m.cumMeanDelay = divide(cumsum(delay.*m.deliveredPerRound,'omitnan'),m.cumDelivered);
    m.meanDelayPacket = m.cumMeanDelay(end);
    m.meanDelay = mean(delay,'omitnan');
    m.fnd = firstOrNaN(m.alive < N);
    m.hnd = firstOrNaN(m.alive <= N/2);
    m.lnd = firstOrNaN(m.alive == 0);
    m.finalAlive = m.alive(end);
end

function value = divide(num, denom)
    value = num ./ denom;
    value(denom == 0) = NaN;
end

function value = firstOrNaN(mask)
    value = find(mask, 1);
    if isempty(value), value = NaN; end
end
