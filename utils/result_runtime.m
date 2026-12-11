function [seconds,source] = result_runtime(R,method)
% RESULT_RUNTIME Resolve runtime provenance for the exact tabular alias.
    names={R.protocols.name};
    if isnumeric(method), k=method; else, k=find(strcmp(names,method)); end
    assert(isscalar(k),'Unknown method.');
    p=R.protocols(k);
    source=p.runtimeSource;
    seconds=p.runtime;
    if ~strcmp(p.name,source)
        assert(all(isnan(seconds)) && all(R.tabularQEqualsRLHybrid),'Unverified runtime attribution.');
        seconds=R.protocols(strcmp(names,source)).runtime;
    end
end
