function [candidates,penalty] = pegasis_leader_budget(chain,offered,energy,env,policy)
% PEGASIS_LEADER_BUDGET Upper-bound radio demand using current generated reports.
% Assume every current live report could survive each chain hop. No channel
% outcomes or future workload are consulted. Direction depends on candidate.
    counts=offered(chain);
    total=sum(counts);
    dSink=hypot(env.X(chain)-env.BS_X,env.Y(chain)-env.BS_Y);
    unit=env.packetSize;
    unitFuseRx=rx_energy(unit,env)+unit*env.E_DA;
    available=energy(chain);
    headCost=arrayfun(@(d) tx_energy(total*unit,d,env),dSink)+(total-counts)*unitFuseRx;
    afford=find(available>=headCost);
    if isempty(afford)
        % When a worst-case upload cannot be guaranteed, prefer the highest
        % headroom ratio. The unchanged TX check will charge the actual bundle.
        ratio=available./max(headCost,realmin);
        afford=find(ratio==max(ratio));
    end
    candidates=chain(afford);
    penalty=zeros(size(candidates));
    if strcmp(policy,'budget'), return; end

    cumulative=cumsum(counts);
    hops=hypot(diff(env.X(chain)),diff(env.Y(chain)));
    for k=1:numel(afford)
        leader=afford(k);
        projected=zeros(size(chain));
        projected(leader)=tx_energy(total*unit,dSink(leader),env);
        for j=1:numel(hops)
            if j<leader, from=j; to=j+1; bundle=cumulative(j);
            else, from=j+1; to=j; bundle=total-cumulative(j); end
            projected(from)=projected(from)+tx_energy(bundle*unit,hops(j),env);
            projected(to)=projected(to)+bundle*unitFuseRx;
        end
        bottleneck=max(projected./max(available,rx_energy(unit,env)));
        penalty(k)=0.10*min(1,bottleneck);
    end
end
