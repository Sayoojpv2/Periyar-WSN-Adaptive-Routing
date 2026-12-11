function A=write_analysis_tables(resultFile,outDir)
% WRITE_ANALYSIS_TABLES Paired descriptive results from a completed V3 MAT.
    assert(isfile(resultFile),'A saved result is required.');
    loaded=load(resultFile,'R');
    R=loaded.R;
    assert(R.schemaVersion==4 && isequal(R.config.seeds,42:46) && R.config.numRounds==500 ...
        && numel(R.protocols)==13,'Expected a complete five-seed V3 evaluation.');
    P=R.protocols; methods=string({P.name});
    S=numel(R.config.seeds); N=numel(P);
    base=table(repelem(methods(:),S),repmat(R.config.seeds(:),N,1), ...
        'VariableNames',{'method','seed'});
    fields={'nominal','offered','generated','attempted','unattempted','delivered','lost', ...
        'deliveryRatioPct','sourcePDRPct','finalAlive','fnd','hnd','lnd','energyClosureError', ...
        'gradientSteps','learnerTransitions'};
    for f=fields, base.(f{1})=vertcatValues(P,f{1}); end
    base.residualJ=vertcatValues(P,'residual');
    base.usableJ=vertcatValues(P,'usableResidual');
    base.energyPerDeliverymJ=1000*vertcatValues(P,'epr');
    base.meanDelayMs=1000*vertcatValues(P,'meanDelayPacket');
    exposure=arrayfun(@(p) sum(p.alive,2).',P,'UniformOutput',false);
    base.operationalNodeRounds=[exposure{:}].';
    base.runtimeMeasuredSeconds=vertcatValues(P,'runtime');
    seconds=cellfun(@(n) result_runtime(R,n),{P.name},'UniformOutput',false);
    base.runtimeComparableSeconds=[seconds{:}].';
    base.runtimeSource=repelem(string({P.runtimeSource}).',S);
    base.reportClosureError=abs(base.generated-base.attempted-base.unattempted)+abs(base.attempted-base.delivered-base.lost);
    assert(all(base.reportClosureError==0),'A reported seed has unbalanced counts.');

    indicators={'delivered','deliveryRatioPct','sourcePDRPct','finalAlive','residualJ','usableJ', ...
        'energyPerDeliverymJ','meanDelayMs','operationalNodeRounds','fnd','hnd','lnd','runtimeComparableSeconds'};
    summary=table(methods(:),'VariableNames',{'method'});
    for f=indicators
        name=f{1}; X=reshape(base.(name),S,N);
        count=sum(isfinite(X),1);
        average=mean(X,1,'omitnan');
        dev=std(X,0,1,'omitnan');
        dev(count<2)=NaN;
        summary.([name '_mean'])=average.';
        summary.([name '_sd'])=dev.';
        if ismember(name,{'fnd','hnd','lnd'})
            summary.([name '_observed'])=count.';
        end
    end
    pairs=[
        "RL-LEACH","LEACH"
        "RL-DEEC","DEEC"
        "RL-PEGASIS","PEGASIS"
        "RL-Hybrid","PEGASIS"
        "SARSA","Tabular Q-learning"
        "Double Q-learning","Tabular Q-learning"
        "Double DQN","Tabular Q-learning"
        "Dueling DDQN","Double DQN"
        "Discrete SAC","Tabular Q-learning"
        "Discrete SAC","Double DQN"
    ];
    pairFields={'deliveryRatioPct','sourcePDRPct','finalAlive','energyPerDeliverymJ','meanDelayMs','runtimeComparableSeconds','fnd'};
    paired=table(); pairedSummary=table();
    for k=1:size(pairs,1)
        x=base(base.method==pairs(k,1),:); y=base(base.method==pairs(k,2),:);
        assert(isequal(x.seed,y.seed));
        against=table(repmat(pairs(k,1),S,1),repmat(pairs(k,2),S,1),x.seed, ...
            'VariableNames',{'method','reference','seed'});
        for j=1:numel(pairFields)
            field=pairFields{j};
            delta=x.(field)-y.(field);
            against.([field 'Delta'])=delta;
            valid=isfinite(delta);
            average=mean(delta(valid));
            deviation=NaN;
            if nnz(valid)>=2, deviation=std(delta(valid)); end
            row=table(pairs(k,1),pairs(k,2),string(field),nnz(valid),average,deviation, ...
                nnz(delta>0),nnz(delta<0),nnz(delta==0), ...
                'VariableNames',{'method','reference','metric','pairedCount','meanDelta','sampleSD','positive','negative','ties'});
            pairedSummary=[pairedSummary;row]; %#ok<AGROW>
        end
        paired=[paired;against]; %#ok<AGROW>
    end

    learners=P(8:13);
    resources=base(ismember(base.method,string({learners.name})),{'method','seed','runtimeSource','runtimeComparableSeconds'});
    resourceFields={'tableSlots','nonzeroTableEntries','trainableParameters','policyBytes','trainingModelBytes','replayBytes'};
    for f=resourceFields
        f=f{1};
        data=arrayfun(@(p) cellfun(@(x) x.(f),p.resources),learners,'UniformOutput',false);
        resources.(f)=[data{:}].';
    end
    resources.trainingAndReplayBytes=resources.trainingModelBytes+resources.replayBytes;
    training=table();
    for p=learners
        for j=1:S
            d=p.training{j};
            gradients=NaN; targets=NaN; memory=NaN; loss1=NaN; loss2=NaN; policyLoss=NaN; entropy=NaN;
            if isfield(d,'gradientSteps')
                gradients=d.gradientSteps; targets=d.targetUpdates; memory=d.replayStored;
                updates=d.updatesPerRound(:);
                trained=updates>0;
                means=sum(d.loss(trained,:).*updates(trained),1)/gradients;
                loss1=means(1);
                if numel(means)>1
                    loss2=means(2); policyLoss=means(3);
                    observed=d.policyChoices>0;
                    entropy=sum(d.policyEntropy(observed).*d.policyChoices(observed))/sum(d.policyChoices(observed));
                end
            end
            row=table(string(p.name),R.config.seeds(j),p.learnerTransitions(j),gradients,targets,memory, ...
                loss1,loss2,policyLoss,entropy,'VariableNames', ...
                {'method','seed','transitions','optimizerSteps','targetUpdates','replayStored','loss1','loss2','actorLoss','policyEntropyNats'});
            training=[training;row]; %#ok<AGROW>
        end
    end

    A=struct('per_seed',base,'summary',summary,'paired_per_seed',paired,'paired_summary',pairedSummary, ...
        'resources',resources,'training_summary',training);
    if nargin<2, outDir=fullfile(fileparts(resultFile),'analysis'); end
    names=fieldnames(A);
    for k=1:numel(names)
        assert(~isfile(fullfile(outDir,[names{k} '.csv'])),'An analysis CSV already exists.');
    end
    if ~isfolder(outDir), mkdir(outDir); end
    for k=1:numel(names)
        f=names{k};
        writetable(A.(f),fullfile(outDir,[f '.csv']));
    end
    fprintf('Wrote %d reproducible analysis tables to %s\n',numel(names),outDir);
end

function x=vertcatValues(P,name)
    x=[P.(name)].';
end
