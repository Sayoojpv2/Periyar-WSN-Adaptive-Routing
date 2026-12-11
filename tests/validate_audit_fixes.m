function validate_audit_fixes()
% VALIDATE_AUDIT_FIXES Exercised paths with forced failures and candidate budgets.
    root=fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'utils'),fullfile(root,'simulation'),fullfile(root,'protocols'),fullfile(root,'tests'));
    cfg=wsn_config(); cfg.numRounds=1;
    [e,q,s]=generate_scenario(47,cfg);
    n=e.numNodes; q(:)=1; s(:)=true;
    e.X(:)=595; e.Y(:)=25; e.initialEnergy=0.00025;
    w=struct('numRounds',1,'sensing_nodes',1:n,'round_obs',{{1:n}},'obs_src_nodes',(1:n)', ...
        'totalScheduledReports',n,'totalAvailableDataReports',n,'totalUnavailableDataReports',0);
    for runner={@LEACH,@DEEC,@RL_LEACH,@RL_DEEC}
        raw=runner{1}(e,q,s,47,w);
        m=extract_metrics(raw,e,n);
        assert(m.unattempted>0 && m.delivered==0 && m.energyClosureError<1e-10);
        assert(m.attempted<8,'Members still transmit after exhausting the elected live heads.');
    end
    heads=1:3;
    e.X(heads)=[60 380 590]; e.Y(heads)=25;
    offered=ones(1,n); energy=zeros(1,n); energy(heads)=[0.05 0.025 0.02];
    [c,p]=pegasis_leader_budget(heads,offered,energy,e,'pressure');
    assert(isequal(c,3) && all(p>=0 & p<=0.1));
    base=RL_Hybrid_LearnerComparison('selftest');
    assert(base.sinkUsesPhysicalDistance);
    fprintf('AUDIT PASS head exhaustion conserves reports and sink-action distance uses the actual range\n');
    validate_learners;
    validate_foundation;
end
