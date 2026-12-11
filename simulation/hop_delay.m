function delay = hop_delay(bits, distance, env)
% HOP_DELAY Seconds for one physical frame of the given bit length.
    delay = bits / env.bitRate + env.processingDelay + distance / env.propagationSpeed;
end
