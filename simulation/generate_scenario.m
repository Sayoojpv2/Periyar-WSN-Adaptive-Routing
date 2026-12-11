function [env, lq_history, success_history] = generate_scenario(seed, cfg)
% GENERATE_SCENARIO Synthetic station-order layout and common directed channel.
% A scenario consumes only its own substreams. No round reseeds the channel.
    validateattributes(seed, {'numeric'}, {'scalar','integer','nonnegative','finite'});
    geom = RandStream('mrg32k3a', 'Seed', 0);
    channel = RandStream('mrg32k3a', 'Seed', 0);
    geom.Substream = 2*seed + 1;
    channel.Substream = 2*seed + 2;

    n = cfg.numNodes;
    env.riverLength = 600;
    env.riverWidth = 50;
    env.BS_X = env.riverLength;
    env.BS_Y = env.riverWidth / 2;
    env.X = sort(rand(geom, 1, n)) * env.riverLength;
    env.Y = rand(geom, 1, n) * env.riverWidth;
    env.numNodes = n;
    env.topologyMode = 'syntheticStationOrder';
    env.topologyNote = 'Synthetic random coordinates in station ID order; no geographic claim.';
    env.initialEnergy = 2.0;
    env.packetSize = 4000;
    env.bitRate = 250e3;
    env.processingDelay = 0.005;
    env.propagationSpeed = 3e8;
    env.numRounds = cfg.numRounds;
    env.budgetHorizonRounds = cfg.budgetHorizonRounds;
    env.E_elec = 50e-9;
    env.E_fs = 10e-12;
    env.E_mp = 0.0013e-12;
    env.E_DA = 5e-9;
    env.d0 = sqrt(env.E_fs / env.E_mp);
    env.topologySeed = seed;
    env.randomStreams = struct('generator', geom.Type, 'seed', geom.Seed, ...
        'geometrySubstream', geom.Substream, 'channelSubstream', channel.Substream);

    distances = hypot(env.X(:) - [env.X env.BS_X], env.Y(:) - [env.Y env.BS_Y]);
    prior = 1 - distances ./ [repmat(env.riverLength*0.8, 1, n), env.riverLength*1.2];
    self = sub2ind([n n+1], 1:n, 1:n);
    lq_history = zeros(n,n+1,env.numRounds);
    success_history = false(n,n+1,env.numRounds);
    for round = 1:env.numRounds
        probability = max(0.10, min(0.95, prior + 0.30*(rand(channel,n,n+1) - 0.5)));
        probability(self) = 0;
        lq_history(:,:,round) = probability;
        success_history(:,:,round) = rand(channel,n,n+1) < probability;
    end
end
