function validate_learners()
% VALIDATE_LEARNERS Numerical tests and production-path short routing tests.
    root=fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'utils'),fullfile(root,'protocols'),fullfile(root,'simulation'),fullfile(root,'tests'));
    sacMath();
    fprintf('PASS SAC masked probabilities, hand targets, entropy and finite differences through actor and both critics\n');
    sacReplay();
    fprintf('PASS SAC independent critics, reproducible replay, online updates, Polyak targets and ring-buffer wrap\n');

    cfg=wsn_config(); cfg.numRounds=15; cfg.seeds=47;
    [T,~]=load_periyar_2024(cfg);
    W=create_periyar_workload(T,cfg);
    [env,~,sh]=generate_scenario(47,cfg);
    A=RL_Hybrid_LearnerComparison(env,[],sh,47,W,'sarsa');
    B=RL_Hybrid_LearnerComparison(env,[],sh,47,W,'sarsa');
    assert(isequaln(A.sarsaTrace,B.sarsaTrace) && isequaln(A.decisionLog,B.decisionLog));
    sarsaReplayTrace(A,env);
    fprintf('PASS SARSA terminal and executed-successor TD updates, actor ownership and deterministic behavior\n');

    opts=struct('warmup',32,'capacity',128);
    dqn=opts; dqn.targetEvery=8;
    cfg.learnerOptions=struct('doubleDQN',dqn,'duelingDoubleDQN',dqn,'sac',opts);
    cfg.reuseTabularRun=false;
    t=tic;
    R=run_experiment('',cfg);
    assert(numel(R.protocols)==13 && all(R.tabularQEqualsRLHybrid));
    assert(all([R.protocols.energyClosureError]<1e-8));
    assert(all([R.protocols.offered]==180) && isequal(R.environments,env));
    neural=find(ismember({R.protocols.name},{'Double DQN','Dueling DDQN','Discrete SAC'}));
    for k=neural
        p=R.protocols(k);
        d=p.training{1};
        assert(p.gradientSteps>0 && p.gradientSteps==p.learnerTransitions-31);
        assert(all(isfinite(d.loss(d.updatesPerRound>0,:)),'all'));
        fprintf('TRAINING %s: %d updates, %d target updates, %.3f s\n',p.name,p.gradientSteps,d.targetUpdates,p.runtime);
    end
    sac=PwithName(R,'Discrete SAC');
    entropy=sac.training{1}.policyEntropy;
    assert(all(isfinite(entropy)) && all(entropy>=0 & entropy<=log(13)+1e-12));
    samples=[R.protocols(8:13).training];
    streams=cellfun(@(d) d.config.seedPolicy.policySubstream,samples);
    assert(numel(unique(streams))==6);
    fprintf('PASS all 13 executed entries and inherited learner regression on dev seed 47, seconds %.3f\n',toc(t));
end

function method=PwithName(R,name)
    method=R.protocols(strcmp({R.protocols.name},name));
end

function sarsaReplayTrace(raw,env)
    A=env.numNodes+1;
    Q=sparse(6561,env.numNodes*A);
    trace=raw.sarsaTrace;
    assert(size(trace,1)==raw.learnerTransitions);
    assert(any(trace(:,5)>0) && any(trace(:,5)==0 & trace(:,8)<0));
    for k=1:size(trace,1)
        e=trace(k,:);
        col=e(4)+A*(e(2)-1);
        assert(Q(e(3),col)==e(9));
        if e(5)>0
            next=e(7)+A*(e(5)-1);
            assert(e(2)~=e(5) && e(4)==e(5));
            assert(e(7)>=1 && e(7)<=A && e(6)>=1 && e(6)<=6561);
            assert(Q(e(6),next)==e(10));
            log=raw.decisionLog(raw.decisionLog(:,1)==e(1),:);
            actual=log(e(12),:);
            assert(ismember(actual(2),[2 3]) && isequal(actual(3:4),e([5 7])));
        else
            assert(all(e(5:7)==0) && e(10)==0 && e(12)==0);
        end
        Q(e(3),col)=e(9)+0.1*(e(8)+0.9*e(10)-e(9));
        assert(abs(Q(e(3),col)-e(11))<1e-12);
    end
    assert(isequal(Q,raw.finalQ));
    % A different successor action would be an off-policy update.
    % V=0.5, r=1 and the actually selected next action has Q=2.
    assert(abs((0.5+0.1*(1+0.9*2-0.5))-0.73)<1e-12);
end

function sacMath()
    a=0.12;
    logits=[1000,1000,99999; -1000,999,0; 1 2 3];
    mask=logical([1 1 0;1 0 0;0 0 0]);
    [p,l]=DiscreteSAC.distribution(logits,mask);
    assert(isequal(p,[0.5 0.5 0;1 0 0;0 0 0]) && all(isfinite(l),'all'));
    assert(isequal(sum(p,2),[1;1;0]) && all(p(~mask)==0));
    q1=[2 9 100;8 0 0;9 9 9]; q2=[3 5 100;4 0 0;4 4 4];
    y=DiscreteSAC.softTarget([1;-2;0.5],0.9,[false;false;true],logits,mask,q1,q2,a);
    assert(max(abs(y-[1+0.9*(3.5+a*log(2));-2+0.9*4;0.5]))<1e-12);
    [~,g,ent]=DiscreteSAC.actorLoss(logits(2,:),mask(2,:),q1(2,:),a);
    assert(all(g==0) && ent==0);

    cfg=DiscreteSAC.defaults(3);
    stream=RandStream('mrg32k3a','Seed',11);
    actor=HybridNetwork.init(cfg,false,stream);
    critic1=HybridNetwork.init(cfg,false,stream);
    critic2=HybridNetwork.init(cfg,false,stream);
    inputs=rand(stream,3,cfg.nIn)-0.25;
    m=logical([1 0 1 1;0 1 0 1;1 1 0 0]);
    costs=rand(stream,3,4);
    act=[1;2;2]; targets=[1.2;0.9;-0.7];
    actorObjective=@(x) DiscreteSAC.actorLoss(x,m,costs,a);
    criticObjective=@(x) DiscreteSAC.criticLoss(x,act,targets);
    checkGradient(actor,inputs,actorObjective);
    checkGradient(critic1,inputs,criticObjective);
    checkGradient(critic2,inputs,criticObjective);
end

function checkGradient(net,inputs,objective)
    [y,c]=HybridNetwork.forward(net,inputs,false);
    [~,delta]=objective(y);
    grad=HybridNetwork.backward(net,c,delta,false);
    fields=fieldnames(grad);
    n=0;
    for k=1:numel(fields)
        f=fields{k};
        [~,idx]=sort(abs(grad.(f)(:)),'descend');
        for j=idx(1:min(3,numel(idx))).'
            plus=net; minus=net; h=1e-6;
            plus.(f)(j)=plus.(f)(j)+h;
            minus.(f)(j)=minus.(f)(j)-h;
            estimate=(objective(HybridNetwork.forward(plus,inputs,false))- ...
                objective(HybridNetwork.forward(minus,inputs,false)))/(2*h);
            assert(abs(estimate-grad.(f)(j))<2e-6);
            n=n+(abs(grad.(f)(j))>1e-8);
        end
    end
    assert(n>=6,'Gradient check needs nonzero analytic entries.');
end

function sacReplay()
    opts=struct('warmup',4,'batch',4,'capacity',8);
    A=newSAC(opts); B=newSAC(opts);
    assert(~isequal(A.critic1,A.critic2));
    a0=A.actor; c10=A.critic1; c20=A.critic2;
    n=A.config.nIn; actions=A.config.nOut;
    policy=RandStream('mrg32k3a','Seed',29);
    for k=1:18
        x=zeros(1,n,'single');
        x(8*actions+[1 3])=1;
        x(9*actions+1)=1;
        x(1)=k/18;
        next=x;
        next(8*actions+1)=0;
        [choice,entropy]=A.choose(x,policy);
        assert(ismember(choice,[1 3]) && isfinite(entropy));
        [one,h]=A.choose(next,policy);
        assert(one==3 && h==0);
        old1=A.target1; old2=A.target2;
        terminal=mod(k,3)==0;
        lossA=A.observe(x,choice,0.1*k,next,terminal,0.9);
        lossB=B.observe(x,choice,0.1*k,next,terminal,0.9);
        assert(isequaln(lossA,lossB));
        if ~isempty(lossA)
            assert(all(isfinite(lossA)));
            assert(isequal(A.target1,HybridNetwork.polyak(old1,A.critic1,A.config.tau)));
            assert(isequal(A.target2,HybridNetwork.polyak(old2,A.critic2,A.config.tau)));
        end
    end
    assert(A.stored==8 && A.updates==15);
    assert(~isequal(a0,A.actor) && ~isequal(c10,A.critic1) && ~isequal(c20,A.critic2));
    assert(~isequal(A.critic1,A.critic2) && isequal(A.actor,B.actor));
    assert(isequal(A.critic1,B.critic1) && isequal(A.critic2,B.critic2));
    nets={A.actor,A.critic1,A.critic2,A.target1,A.target2};
    for k=1:numel(nets)
        assert(all(structfun(@(x) all(isfinite(x),'all'),nets{k})));
    end
end

function agent=newSAC(opts)
    init=RandStream('mrg32k3a','Seed',7);
    replay=RandStream('mrg32k3a','Seed',8);
    agent=DiscreteSAC(3,init,replay,opts);
end
