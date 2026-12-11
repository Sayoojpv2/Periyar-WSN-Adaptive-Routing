function verify_final_artifacts(resultFile,figureDir,groups,evaluation)
% VERIFY_FINAL_ARTIFACTS Check saved results and the data in editable figures.
    root=fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'utils'),fullfile(root,'simulation'));
    if nargin<3, groups=1:9; end
    if nargin<4, evaluation=true; end
    E=load(resultFile,'R');
    R=E.R; cfg=R.config; P=R.protocols;
    assert(R.schemaVersion==4 && numel(P)==13);
    seeds=cfg.seeds; S=numel(seeds); rounds=cfg.numRounds; n=cfg.numNodes;
    assert(numel(R.environments)==S && n==12 && all(R.tabularQEqualsRLHybrid));
    if evaluation
        assert(isequal(seeds,42:46) && rounds==500 && R.workload.offered==5754 && R.workload.nominal==6000);
        assert(all(isnan(P(8).runtime)) && strcmp(P(8).runtimeSource,'RL-Hybrid'));
    end
    for k=1:numel(P)
        p=P(k);
        assert(isequal([size(p.nodeEnergy,1),size(p.nodeEnergy,2),size(p.nodeEnergy,3)],[S n rounds]));
        assert(isequal(p.offeredPerRound,repmat(R.workload.offeredPerRound,S,1)));
        assert(all(p.energyClosureError<1e-8) && all(p.nodeEnergy>=0,'all'));
        assert(all(diff(p.nodeEnergy,1,3)<=1e-15,'all') && all(diff(double(p.nodeAlive),1,3)<=0,'all'));
        assert(all(p.nominalPerRound==n,'all') && all(p.offeredPerRound<=p.nominalPerRound,'all'));
        assert(all(p.generatedPerRound<=p.offeredPerRound,'all'));
        assert(isequal(p.generatedPerRound,p.attemptedPerRound+p.unattemptedPerRound));
        assert(isequal(p.attemptedPerRound,p.deliveredPerRound+p.lostPerRound));
        assert(isequal(p.cumDelivered,cumsum(p.deliveredPerRound,2)) && isequal(p.delivered,p.cumDelivered(:,end).'));
        assert(isequaln(p.cumDeliveryRatioPct,100*ratio(p.cumDelivered,cumsum(p.offeredPerRound,2))));
        assert(isequaln(p.cumSourcePDRPct,100*ratio(p.cumDelivered,cumsum(p.generatedPerRound,2))));
        assert(isequaln(p.deliveryRatioPct,p.cumDeliveryRatioPct(:,end).') && isequaln(p.sourcePDRPct,p.cumSourcePDRPct(:,end).'));
        assert(all(abs(p.energy-reshape(sum(p.nodeEnergy,2),S,rounds))<1e-12,'all'));
        assert(isequal(p.alive,reshape(sum(p.nodeAlive,2),S,rounds)) && all(p.alive+p.dead==n,'all'));
        assert(all(abs(p.residual-p.energy(:,end).')<1e-12));
        residualUsable=reshape(sum(p.nodeEnergy.*p.nodeAlive,2),S,rounds);
        assert(all(abs(p.usableEnergy-residualUsable)<1e-12,'all'));
        expectedEpr=ratio(n*R.environments(1).initialEnergy-p.residual,p.delivered);
        assert(same(expectedEpr,p.epr));
        weighted=sum(p.deliveredPerRound.*p.delay,2,'omitnan').';
        assert(same(ratio(weighted,p.delivered),p.meanDelayPacket));
        for s=1:S
            assert(isequaln(p.fnd(s),firstEvent(p.alive(s,:)<n)));
            assert(isequaln(p.hnd(s),firstEvent(p.alive(s,:)<=n/2)));
            assert(isequaln(p.lnd(s),firstEvent(p.alive(s,:)==0)));
        end
        if evaluation && ismember(p.name,{'Double DQN','Dueling DDQN','Discrete SAC'})
            for s=1:S
                d=p.training{s};
                assert(d.gradientSteps>0 && d.gradientSteps==sum(d.updatesPerRound));
                assert(all(isfinite(d.loss(d.updatesPerRound>0,:)),'all') && d.targetUpdates>0);
                if strcmp(p.name,'Discrete SAC')
                    entropy=d.policyEntropy(d.policyChoices>0);
                    assert(all(isfinite(entropy) & entropy>=0 & entropy<=log(13)+1e-12));
                end
            end
        end
    end
    equivalenceFields={'deliveredPerRound','nodeEnergy','nodeAlive','cumDeliveryRatioPct','generatedPerRound'};
    for f=equivalenceFields
        assert(isequaln(P(7).(f{1}),P(8).(f{1})));
    end
    [folder,stem]=fileparts(resultFile);
    checkpointDir=fullfile(folder,[stem '.checkpoints']);
    for s=1:S
        stored=load(fullfile(checkpointDir,sprintf('seed_%d.mat',seeds(s))),'checkpoint');
        cp=stored.checkpoint;
        assert(cp.seed==seeds(s) && isequal(cp.signature.sources,R.sourceDigests));
        assert(isequal(cp.signature.config,cfg) && isequal(cp.environment,R.environments(s)));
        [env,q,success]=generate_scenario(seeds(s),cfg);
        assert(isequal(env,cp.environment) && isequal(q,cp.linkQuality) && isequal(success,cp.successHistory));
        assert(isequal([cp.methods.delivered],arrayfun(@(p) p.delivered(s),P)));
    end
    fprintf('PASS %d saved method-seed entries and %d consistent seed checkpoints\n',S*numel(P),S);

    G=final_graph_specs();
    for g=groups
        base=fullfile(figureDir,G{g,1});
        png=imfinfo([base '.png']);
        assert(png.Width>=2000 && png.Height>=1200,'PNG is below the expected export dimensions.');
        img=imread([base '.png']);
        assert(isequal([size(img,2) size(img,1)],[png.Width png.Height]));
        fig=openfig([base '.fig'],'new','invisible');
        closing=onCleanup(@() close(fig));
        assert(fig.UserData.graph==g && isequal(fig.UserData.names,G{g,3}) ...
            && isequal(fig.UserData.seeds,seeds) && fig.UserData.rounds==rounds);
        for k=1:numel(G{g,3})
            name=G{g,3}{k}; p=P(strcmp({P.name},name));
            if g<=8
                for f={'alive','cumDeliveryRatioPct','energy'}
                    mu=mean(p.(f{1}),1,'omitnan'); sd=std(p.(f{1}),0,1,'omitnan');
                    verifyData(fig,['mean|' f{1} '|' name],mu);
                    verifyData(fig,['band|' f{1} '|' name],[mu-sd fliplr(mu+sd)]);
                end
                verifyBars(fig,name,'epr_mJ',1000*p.epr);
                verifyBars(fig,name,'finalAlive',p.finalAlive);
                verifyText(fig,name,'delivery',displayValue(p.deliveryRatioPct,1));
                verifyText(fig,name,'pdr',displayValue(p.sourcePDRPct,1));
                verifyText(fig,name,'usable',displayValue(p.usableResidual,2));
                count=nnz(isfinite(p.fnd));
                if count==0
                    label=sprintf('>%d',rounds);
                elseif count<S
                    label=sprintf('%s (%d/%d)',displayValue(p.fnd,0),count,S);
                else
                    label=displayValue(p.fnd,0);
                end
                verifyText(fig,name,'fnf',label);
            end
            if g>=7
                verifyBars(fig,name,'runtime',result_runtime(R,name));
            end
            if ismember(g,[7 8])
                verifyText(fig,name,'delay',displayValue(1000*p.meanDelayPacket,1));
                verifyText(fig,name,'runtime',displayValue(result_runtime(R,name),2));
            end
            if g==9
                verifyBars(fig,name,'tableSlots',res(p,'tableSlots'));
                verifyBars(fig,name,'trainableParameters',res(p,'trainableParameters'));
                verifyBars(fig,name,'policyKiB',res(p,'policyBytes')/1024);
                verifyBars(fig,name,'trainingKiB',res(p,'trainingModelBytes')/1024);
                verifyBars(fig,name,'replayMiB',res(p,'replayBytes')/2^20);
            end
        end
        clear closing
        fprintf('PASS G%d editable figure data and %dx%d PNG\n',g,png.Width,png.Height);
    end
end

function y=ratio(x,d)
    y=x./d;
    y(d==0)=NaN;
end

function val=res(p,f)
    val=cellfun(@(r) r.(f),p.resources);
end

function verifyBars(fig,name,field,values)
    verifyData(fig,['bar|' field '|' name],mean(values,'omitnan'));
    verifyData(fig,['seed|' field '|' name],values);
    h=findall(fig,'Tag',['sd|' field '|' name]);
    assert(isscalar(h) && same(h.YPositiveDelta,std(values,0,'omitnan')));
end

function verifyData(fig,tag,expected)
    h=findall(fig,'Tag',tag);
    assert(isscalar(h) && same(h.YData,expected),'Figure data mismatch at %s.',tag);
end

function ok=same(x,y)
    x=x(:); y=y(:);
    ok=numel(x)==numel(y) && all((isnan(x)&isnan(y)) | abs(x-y)<1e-10.*max(1,abs(y)));
end

function verifyText(fig,name,field,expected)
    tag=['table|' field '|' name];
    h=findall(fig,'Tag',tag);
    assert(isscalar(h) && strcmp(h.String,expected),'Figure table mismatch at %s.',tag);
end

function label=displayValue(x,d)
    x=x(isfinite(x));
    if isempty(x)
        label='N/A';
    elseif numel(x)==1
        label=sprintf('%.*f',d,x);
    else
        label=sprintf('%.*f +/- %.*f',d,mean(x),d,std(x));
    end
end

function event=firstEvent(mask)
    event=find(mask,1,'first');
    if isempty(event), event=NaN; end
end
