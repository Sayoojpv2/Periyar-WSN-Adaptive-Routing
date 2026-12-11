function digest = file_sha256(path)
% FILE_SHA256 SHA-256 of the bytes on disk, using MATLAB's bundled JVM.
    [fid, message] = fopen(path, 'rb');
    assert(fid >= 0, 'Cannot open %s: %s', path, message);
    cleanup = onCleanup(@() fclose(fid));
    engine = java.security.MessageDigest.getInstance('SHA-256');
    while ~feof(fid)
        block = fread(fid, 65536, '*int8');
        engine.update(block);
    end
    digest = lower(reshape(dec2hex(typecast(engine.digest(), 'uint8'), 2).', 1, []));
end
