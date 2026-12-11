% MAIN Run a fresh five-seed V3 simulation and display its nine dashboards.
projectRoot=fileparts(mfilename('fullpath'));
addpath(fullfile(projectRoot,'utils'),fullfile(projectRoot,'simulation'),fullfile(projectRoot,'protocols'));

runsRoot=fullfile(projectRoot,'runs');
if ~isfolder(runsRoot)
    [ok,message]=mkdir(runsRoot);
    assert(ok,'Cannot create the runs directory: %s',message);
end
stamp=char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
[~,suffix]=fileparts(tempname(runsRoot));
runDirectory=fullfile(runsRoot,[stamp '_' suffix]);
[ok,message,messageID]=mkdir(runDirectory);
assert(ok && isempty(messageID),'Cannot reserve a fresh run directory: %s',message);

resultFile=fullfile(runDirectory,'results.mat');
fprintf('Starting fresh V3 simulation in %s\n',runDirectory);
run_experiment(resultFile);
write_analysis_tables(resultFile);
plot_figures(resultFile,fullfile(runDirectory,'figures'),1:9,true);
fprintf('Finished. Results, tables, PNGs and editable figures are in %s\n',runDirectory);
