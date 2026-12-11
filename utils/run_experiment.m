function R = run_experiment(outFile, cfg)
% RUN_EXPERIMENT Compare all routing and learning entries on the V3 task.
% Each completed seed is saved beside a requested MAT output. Pass the same
% output path and config to resume if final assembly has not completed.
% An empty output path runs entirely in memory.
    if nargin < 2, cfg = wsn_config(); end
    if nargin < 1
        stamp = char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
        outFile = fullfile(cfg.root,'results','v3',stamp,'results.mat');
    end
    outFile = char(outFile);
    writeOutput = ~isempty(outFile);
    if writeOutput
        assert(~isfile(outFile) && ~isfolder(outFile), '%s exists; refusing to overwrite.', outFile);
        [parent,stem] = fileparts(outFile);
        checkpointDir = fullfile(parent,[stem '.checkpoints']);
    end
    addpath(fullfile(cfg.root,'protocols'),fullfile(cfg.root,'simulation'));
    [T,dataInfo] = load_periyar_2024(cfg);
    W = create_periyar_workload(T,cfg);
    ea = struct('chargeFailedRx',false,'singleLeaderAggregation',true,'reportPreservingPackets',true);
    names = [{'LEACH','DEEC','PEGASIS','RL-LEACH','RL-DEEC','RL-PEGASIS','RL-Hybrid'}, cfg.learnerLabels];
    runners = {
        @(e,lq,sh,sd) LEACH(e,lq,sh,sd,W)
        @(e,lq,sh,sd) DEEC(e,lq,sh,sd,W)
        @(e,lq,sh,sd) PEGASIS(e,lq,sh,sd,W,ea)
        @(e,~,sh,sd) RL_LEACH(e,[],sh,sd,W,'active')
        @(e,~,sh,sd) RL_DEEC(e,[],sh,sd,W,'active',struct('beta',16))
        @(e,~,sh,sd) RL_PEGASIS(e,[],sh,sd,W,'active',struct('energyGuard',0.5),ea)
        @(e,~,sh,sd) RL_Hybrid(e,[],sh,sd,W)};
    for k = 1:numel(cfg.learners)
        learner = cfg.learners{k};
        options = struct();
        if isfield(cfg.learnerOptions,learner), options = cfg.learnerOptions.(learner); end
        runners{end+1,1} = @(e,~,sh,sd) RL_Hybrid_LearnerComparison(e,[],sh,sd,W,learner,options); %#ok<AGROW>
    end

    portableConfig = rmfield(cfg,{'root','workbook'});
    portableConfig.inputFile = "data/input/Periyar_Water_Quality_2024_Merged_Single_Sheet.xlsx";
    signature = struct('config',portableConfig,'sources',sourceDigests(cfg.root));
    S = numel(cfg.seeds);
    seedRuns = cell(1,S);
    for s = 1:S
        seed = cfg.seeds(s);
        if writeOutput
            path = fullfile(checkpointDir,sprintf('seed_%d.mat',seed));
            if isfile(path)
                stored = load(path,'checkpoint');
                checkpoint = stored.checkpoint;
                assert(checkpoint.seed == seed && isequaln(checkpoint.signature,signature) ...
                    && isequal({checkpoint.methods.name},names), ...
                    'Checkpoint %s belongs to a different experiment.', path);
                seedRuns{s} = checkpoint;
                fprintf('Reused verified seed checkpoint %d\n',seed);
                continue;
            end
        end
        checkpoint = evaluateSeed(seed,cfg,W,names,runners,signature);
        seedRuns{s} = checkpoint;
        if writeOutput
            saveNew(path,'checkpoint',checkpoint);
            fprintf('Checkpointed seed %d\n',seed);
        end
    end

    prot = combineMethods(seedRuns,names);
    environments = cellfun(@(item) item.environment,seedRuns);
    equivalent = cellfun(@(item) item.tabularEquivalent,seedRuns);
    runSeconds = cellfun(@(item) item.elapsedSeconds,seedRuns);
    workload = struct('nominal',W.totalScheduledReports,'offered',W.totalAvailableDataReports, ...
        'offeredPerRound',W.offeredPerRound,'monthOfRound',W.monthOfRound, ...
        'monthWindows',W.monthWindows,'eligibleStationMonths',W.eligibleStationMonths, ...
        'parameters',W.parameters,'units',W.units);
    R = struct('schemaVersion',4,'config',portableConfig,'protocols',prot,'environments',environments, ...
        'workload',workload,'dataInfo',dataInfo,'tabularQEqualsRLHybrid',equivalent, ...
        'pegasisEnergyAudit',ea,'sourceDigests',signature.sources,'seedElapsedSeconds',runSeconds, ...
        'matlabVersion',version,'platform',computer,'createdUTC',datetime('now','TimeZone','UTC'));
    if writeOutput
        saveNew(outFile,'R',R);
        fprintf('Saved %s\n',outFile);
    end
end

function checkpoint = evaluateSeed(seed,cfg,W,names,runners,signature)
    seedTimer = tic;
    [env,lq,success] = generate_scenario(seed,cfg);
    equivalent = false;
    for p = 1:numel(names)
        if cfg.reuseTabularRun && strcmp(names{p},'Tabular Q-learning')
            % RL_Hybrid calls the exact same tabular learner with these inputs.
            result = methods(hybridIndex);
            result.name = names{p};
            result.runtime = NaN;
            result.runtimeSource = 'RL-Hybrid';
            equivalent = true;
        else
            t = tic;
            raw = runners{p}(env,lq,success,seed);
            elapsed = toc(t);
            result = extract_metrics(raw,env,W.offeredPerRound);
            assert(result.energyClosureError<1e-8,'%s seed %d: energy does not close.',names{p},seed);
            assert(all(result.nodeEnergy>=0,'all') && all(diff(result.nodeEnergy,1,2)<=1e-15,'all') ...
                && all(diff(double(result.nodeAlive),1,2)<=0,'all'),'%s: energy/status monotonicity.',names{p});
            if strcmp(names{p},'RL-Hybrid')
                hybridIndex = p;
                hybrid = result;
            elseif strcmp(names{p},'Tabular Q-learning')
                equivalent = isequaln(result,hybrid);
                assert(equivalent,'Standalone and comparison tabular outputs differ.');
            end
            result.name = names{p};
            result.runtime = elapsed;
            result.runtimeSource = names{p};
            result.learnerTransitions = NaN;
            result.gradientSteps = NaN;
            result.training = struct();
            result.resources = struct();
            if isfield(raw,'learnerTransitions')
                result.learnerTransitions = raw.learnerTransitions;
                result.training = raw.learnerDiagnostics;
                result.resources = raw.resources;
            end
            if isfield(raw,'gradientSteps')
                result.gradientSteps = raw.gradientSteps;
                if result.gradientSteps > 0
                    assert(all(isfinite(result.training.loss(result.training.updatesPerRound>0,:)),'all'), ...
                        '%s reported nonfinite training losses.', names{p});
                end
            end
        end
        methods(p) = result; %#ok<AGROW>
        if isnan(result.runtime)
            runtimeText = 'shared result';
        else
            runtimeText = sprintf('%.2f s',result.runtime);
        end
        fprintf('seed %d %-19s delivered %4d/%4d  operational %2d/%d  (%s)\n', ...
            seed,result.name,result.delivered,result.offered,result.finalAlive,cfg.numNodes,runtimeText);
    end
    checkpoint = struct('seed',seed,'signature',signature,'environment',env, ...
        'linkQuality',lq,'successHistory',success,'methods',methods, ...
        'tabularEquivalent',equivalent,'elapsedSeconds',toc(seedTimer));
end

function prot = combineMethods(seedRuns,names)
    series = {'alive','dead','energy','cumDelivered','cumDeliveryRatioPct','cumSourcePDRPct', ...
        'delay','cumMeanDelay','usableEnergy','nominalPerRound','offeredPerRound','generatedPerRound', ...
        'attemptedPerRound','deliveredPerRound','lostPerRound','unattemptedPerRound'};
    for p = 1:numel(names)
        rows = cellfun(@(item) item.methods(p),seedRuns);
        out = rows(1);
        for name = fieldnames(out)'
            f = name{1};
            if ismember(f,series)
                out.(f) = vertcat(rows.(f));
            elseif ismember(f,{'nodeEnergy','nodeAlive'})
                out.(f) = permute(cat(3,rows.(f)),[3 1 2]);
            elseif isnumeric(out.(f)) || islogical(out.(f))
                out.(f) = [rows.(f)];
            end
        end
        out.training = {rows.training};
        out.resources = {rows.resources};
        assert(all(strcmp({rows.runtimeSource},out.runtimeSource)));
        prot(p) = out; %#ok<AGROW>
    end
end

function manifest = sourceDigests(root)
    files = [dir(fullfile(root,'protocols','*.m')); dir(fullfile(root,'simulation','*.m'))];
    names = strings(numel(files),1);
    hashes = names;
    for k = 1:numel(files)
        [~,folder] = fileparts(files(k).folder);
        names(k) = string(folder)+"/"+files(k).name;
        hashes(k) = string(file_sha256(fullfile(files(k).folder,files(k).name)));
    end
    names(end+1:end+2) = ["utils/run_experiment.m";"utils/wsn_config.m"];
    hashes(end+1:end+2) = [string(file_sha256(fullfile(root,'utils','run_experiment.m'))); ...
        string(file_sha256(fullfile(root,'utils','wsn_config.m')))];
    [names,idx] = sort(names);
    manifest = table(names,hashes(idx),'VariableNames',{'path','sha256'});
end

function saveNew(path,name,value)
    parent = fileparts(path);
    if isempty(parent), parent = pwd; end
    if ~isfolder(parent), mkdir(parent); end
    assert(~isfile(path),'%s exists; refusing to overwrite.',path);
    staging = [tempname(parent) '.mat'];
    cleanup = onCleanup(@() removeStage(staging));
    bundle.(name) = value;
    save(staging,'-struct','bundle','-v7.3');
    source = java.io.File(staging);
    destination = java.io.File(path);
    % Publish only a closed MAT file. Omit REPLACE_EXISTING to prevent races
    % from clobbering another completed checkpoint.
    java.nio.file.Files.move(source.toPath(),destination.toPath(),javaArray('java.nio.file.CopyOption',0));
end

function removeStage(path)
    if isfile(path), delete(path); end
end
