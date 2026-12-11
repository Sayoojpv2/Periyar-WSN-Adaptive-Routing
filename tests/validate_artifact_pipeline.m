function validate_artifact_pipeline(outDir)
% VALIDATE_ARTIFACT_PIPELINE Exercise checkpoint resume and G7–G9 on 5 rounds.
    root=fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'utils'),fullfile(root,'tests'));
    assert(~isfolder(outDir),'Choose a new validation output directory.');
    outDir=char(outDir);
    cfg=wsn_config(); cfg.numRounds=5; cfg.seeds=47;
    mat=fullfile(outDir,'results.mat');
    first=run_experiment(mat,cfg);
    movefile(mat,fullfile(outDir,'initial_assembly.mat'));
    resumed=run_experiment(mat,cfg);
    assert(isequaln(first.protocols,resumed.protocols) && isequal(first.seedElapsedSeconds,resumed.seedElapsedSeconds));
    refused=false;
    try
        run_experiment(mat,cfg);
    catch e
        refused=contains(e.message,'refusing to overwrite');
    end
    assert(refused,'Runner accepted an existing output file.');
    figDir=fullfile(outDir,'figures');
    plot_figures(mat,figDir,7:9);
    verify_final_artifacts(mat,figDir,7:9,false);
    fprintf('PASS checkpoint resume, overwrite guard and G7-G9 on the labeled 5-round validation run\n');
end
