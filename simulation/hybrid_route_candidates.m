function [candidates, cheapestTx] = hybrid_route_candidates(actor, reports, energy, alive, visited, env, qHat, minLinkQuality)
% HYBRID_ROUTE_CANDIDATES Feasible next hops for the entire report bundle.
% cheapestTx ignores the channel and receiver budget. It is used only to
% distinguish a sender that cannot pay for its required forwarding duty.
    n = env.numNodes;
    sink = n+1;
    bits = env.packetSize*reports;
    toSink = hypot(env.X-env.BS_X, env.Y-env.BS_Y);
    cheapestTx = tx_energy(bits, toSink(actor), env);
    candidates = [];
    if qHat(actor,sink) >= minLinkQuality && energy(actor)+1e-15 >= cheapestTx
        candidates(end+1) = sink;
    end
    receiveAndFuse = rx_energy(bits,env) + env.E_DA*bits;
    neighbors = find(alive & ~visited & toSink < toSink(actor));
    for target = neighbors
        distance = hypot(env.X(actor)-env.X(target), env.Y(actor)-env.Y(target));
        send = tx_energy(bits,distance,env);
        cheapestTx = min(cheapestTx,send);
        if qHat(actor,target) >= minLinkQuality && energy(actor)+1e-15 >= send ...
                && energy(target)+1e-15 >= receiveAndFuse
            candidates(end+1) = target; %#ok<AGROW>
        end
    end
end
