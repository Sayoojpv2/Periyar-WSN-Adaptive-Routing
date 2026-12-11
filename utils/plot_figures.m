function plot_figures(resultFile,outDir,groups,showFigures)
% PLOT_FIGURES Export V3 dashboards. Set showFigures=true to leave windows open.
    assert(nargin>=1 && isfile(resultFile),'Supply a saved V3 results MAT file.');
    cfg=wsn_config();
    if nargin<2
        [folder,base]=fileparts(resultFile);
        [~,run]=fileparts(folder);
        if isempty(run), run=base; end
        outDir=fullfile(cfg.root,'figures','v3',run);
    end
    if nargin<3, groups=1:9; end
    if nargin<4, showFigures=false; end
    assert(all(ismember(groups,1:9)) && numel(unique(groups))==numel(groups));
    stored=load(resultFile,'R');
    R=stored.R;
    assert(R.schemaVersion==4,'Expected a V3 schema-4 result.');
    G=final_graph_specs();
    for g=groups
        path=fullfile(outDir,G{g,1});
        assert(~isfile([path '.png']) && ~isfile([path '.fig']),'%s already exists.',path);
        assert(all(ismember(G{g,3},{R.protocols.name})),'Missing graph members for %s.',G{g,1});
    end
    if ~isfolder(outDir), mkdir(outDir); end
    for g=groups
        path=fullfile(outDir,G{g,1});
        P=R.protocols(cellfun(@(name) find(strcmp({R.protocols.name},name)),G{g,3}));
        colours=palette({P.name});
        fig=figure('WindowStyle','normal','Visible','off','Color','w', ...
            'Units','pixels','Position',[40 45 1820 1130]);
        closeFigure=onCleanup(@() closeHiddenFigure(fig));
        theme(fig,'light');
        fig.UserData=struct('graph',g,'names',{G{g,3}},'seeds',R.config.seeds,'rounds',R.config.numRounds);
        if g==9
            resourcesDashboard(fig,P,colours,R,G{g,2});
        else
            routingDashboard(fig,P,colours,R,G{g,2},g);
        end
        fig.CreateFcn='set(gcbo,''Visible'',''on'')';
        temp=[tempname(outDir) '.png'];
        cleanupImage=onCleanup(@() removeImage(temp));
        exportgraphics(fig,temp,'Resolution',195,'BackgroundColor','white');
        I=imread(temp);
        ppm=round(300/0.0254);
        imwrite(I,[path '.png'],'ResolutionUnit','meter','XResolution',ppm,'YResolution',ppm);
        savefig(fig,[path '.fig']);
        if showFigures
            fig.Name=sprintf('G%d | %s',g,G{g,2});
            fig.NumberTitle='off';
            fig.Visible='on';
        end
        clear cleanupImage closeFigure
        if showFigures, drawnow; end
        fprintf('Exported G%d %s\n',g,path);
    end
end

function closeHiddenFigure(fig)
    if isgraphics(fig,'figure') && strcmp(fig.Visible,'off')
        close(fig);
    end
end

function routingDashboard(fig,P,C,R,caption,g)
    extended=ismember(g,[7 8]);
    rows=2+extended;
    layout=tiledlayout(fig,rows,3,'TileSpacing','compact','Padding','compact');
    layout.OuterPosition=[0.012 0.058 0.976 0.922];
    title(layout,caption,'FontSize',19,'FontWeight','bold');
    rounds=R.config.numRounds;
    linePanel(nexttile(layout),P,C,'alive','Operational nodes','1. Operational nodes',rounds);
    linePanel(nexttile(layout),P,C,'cumDeliveryRatioPct','Delivery ratio (%)','2. Cumulative delivery ratio',rounds);
    linePanel(nexttile(layout),P,C,'energy','Residual energy (J)','3. Total residual energy',rounds);
    barPanel(nexttile(layout),getValues(P,'epr')*1000,{P.name},C,'mJ / delivered report','4. Energy per delivered report','epr_mJ');
    barPanel(nexttile(layout),getValues(P,'finalAlive'),{P.name},C,'Nodes','5. Final operational nodes','finalAlive');
    if extended
        runtime=cell2mat(arrayfun(@(p) result_runtime(R,p.name),P,'UniformOutput',false).');
        barPanel(nexttile(layout),runtime,{P.name},C,'Seconds per seed','6. MATLAB runtime','runtime');
        tableAx=nexttile(layout,[1 3]);
    else
        tableAx=nexttile(layout);
    end
    summaryTable(tableAx,P,R,extended,g);
    foot=sprintf(['Seeds %s | %d rounds | %d eligible reports | Mean and sample SD | ' ...
        'Circles are seed values. Physical axes clip out-of-range SD bands.'],strtrim(num2str(R.config.seeds)),rounds,R.workload.offered);
    if extended
        foot=[foot ' Tabular runtime is the measured RL-Hybrid run.'];
    end
    footer(fig,foot);
end

function resourcesDashboard(fig,P,C,R,caption)
    layout=tiledlayout(fig,3,3,'TileSpacing','compact','Padding','compact');
    layout.OuterPosition=[0.012 0.055 0.976 0.925];
    title(layout,caption,'FontSize',19,'FontWeight','bold');
    names={P.name};
    seconds=cell2mat(arrayfun(@(p) result_runtime(R,p.name),P,'UniformOutput',false).');
    slots=resourceValues(P,'tableSlots');
    parameters=resourceValues(P,'trainableParameters');
    inference=resourceValues(P,'policyBytes')/1024;
    training=resourceValues(P,'trainingModelBytes')/1024;
    replay=resourceValues(P,'replayBytes')/2^20;
    barPanel(nexttile(layout),seconds,names,C,'Seconds per seed','1. Measured MATLAB runtime','runtime');
    barPanel(nexttile(layout),slots,names,C,'Addressable entries','2. Q-table slots','tableSlots');
    barPanel(nexttile(layout),parameters,names,C,'Trainable parameters','3. Neural parameters','trainableParameters');
    barPanel(nexttile(layout),inference,names,C,'KiB','4. Policy storage estimate','policyKiB');
    barPanel(nexttile(layout),training,names,C,'KiB','5. Training model / optimizer estimate','trainingKiB');
    barPanel(nexttile(layout),replay,names,C,'MiB (capacity)','6. Replay allocation estimate','replayMiB');
    ax=nexttile(layout,[1 3]); axis(ax,[0 1 0 1]); axis(ax,'off');
    text(ax,0.02,0.91,'Operations per decision or update','FontSize',14,'FontWeight','bold');
    complexity={
        'Tabular Q-learning','O(K) action selection and max backup'; ...
        'Double Q-learning','O(K) action selection and cross-table backup'; ...
        'SARSA','O(K) action selection and O(1) TD update after selection'; ...
        'Double DQN','O(P) forward and O(BP) batched training'; ...
        'Dueling DDQN','O(P + K) forward with masked advantage mean'; ...
        'Discrete SAC','O(Pa + A) policy and O(B(Pa + P1 + P2 + A)) training (several passes)'};
    for k=1:size(complexity,1)
        x=0.02+0.50*(k>3); y=0.69-0.20*mod(k-1,3);
        text(ax,x,y,[complexity{k,1} '  |  ' complexity{k,2}],'FontSize',11,'Interpreter','none');
    end
    text(ax,0.02,0.05,'K = eligible actions, A = action slots, B = batch, P = network parameters, Pa/P1/P2 = actor/critic parameters.', ...
        'FontSize',10,'Interpreter','none');
    footer(fig,'Runtime is host MATLAB wall time, with Tabular Q measured via RL-Hybrid. Memory estimates exclude activations, framework overhead and hardware measurements.');
end

function linePanel(ax,P,C,field,ylab,heading,rounds)
    hold(ax,'on'); grid(ax,'on'); box(ax,'on');
    time=1:rounds;
    for k=1:numel(P)
        data=P(k).(field);
        mu=mean(data,1,'omitnan');
        sd=std(data,0,1,'omitnan');
        tag=['band|' field '|' P(k).name];
        fill(ax,[time fliplr(time)],[mu-sd fliplr(mu+sd)],C(k,:), ...
            'FaceAlpha',0.13,'EdgeColor','none','HandleVisibility','off','Tag',tag);
    end
    for k=1:numel(P)
        mu=mean(P(k).(field),1,'omitnan');
        plot(ax,time,mu,'Color',C(k,:),'LineWidth',1.9,'DisplayName',P(k).name, ...
            'Tag',['mean|' field '|' P(k).name]);
    end
    xlim(ax,[1 max(rounds,2)]);
    if strcmp(field,'alive'), ylim(ax,[0 12]); end
    if strcmp(field,'cumDeliveryRatioPct'), ylim(ax,[0 100]); end
    xlabel(ax,'Round'); ylabel(ax,ylab);
    title(ax,heading,'FontWeight','bold');
    lg=legend(ax,'Location','best','Interpreter','none'); lg.FontSize=8;
end

function barPanel(ax,V,names,C,ylab,heading,field)
    hold(ax,'on'); grid(ax,'on'); box(ax,'on');
    for k=1:numel(names)
        values=V(k,:);
        mu=mean(values,'omitnan');
        sd=std(values,0,'omitnan');
        bar(ax,k,mu,0.65,'FaceColor',C(k,:),'EdgeColor','none','FaceAlpha',0.72, ...
            'Tag',['bar|' field '|' names{k}]);
        errorbar(ax,k,mu,sd,'k','LineWidth',1,'CapSize',7,'Tag',['sd|' field '|' names{k}]);
        offset=linspace(-0.16,0.16,numel(values));
        plot(ax,k+offset,values,'ko','MarkerFaceColor','w','MarkerSize',4, ...
            'Tag',['seed|' field '|' names{k}]);
    end
    set(ax,'XTick',1:numel(names),'XTickLabel',shortNames(names),'TickLabelInterpreter','none','FontSize',9);
    xlim(ax,[0.5 numel(names)+0.5]);
    if strcmp(field,'finalAlive'), ylim(ax,[0 12]); end
    ylabel(ax,ylab); title(ax,heading,'FontWeight','bold');
end

function summaryTable(ax,P,R,extended,g)
    axis(ax,[0 1 0 1]); axis(ax,'off');
    text(ax,0.02,0.94,'End-of-run summary  |  mean +/- sample SD','FontWeight','bold','FontSize',12);
    fs=10;
    if extended
        col=[0.02 0.22 0.36 0.48 0.60 0.72 0.88];
        headings={'Method','Delivery (%)','Source PDR (%)','Usable J','FNF (round)','Delay (ms)','Runtime (s)'};
    else
        col=[0.02 0.43 0.60 0.77 0.93];
        headings={'Method','Delivery %','Source PDR %','Usable J','FNF'};
        fs=9;
    end
    alignment=repmat({'left'},1,numel(col));
    if ~extended, alignment(2:end)={'center'}; end
    for k=1:numel(col)
        text(ax,col(k),0.77,headings{k},'FontSize',fs,'FontWeight','bold', ...
            'HorizontalAlignment',alignment{k},'Tag','summaryHeading');
    end
    fields={'method','delivery','pdr','usable','fnf','delay','runtime'};
    for k=1:numel(P)
        p=P(k);
        row={p.name,ms(p.deliveryRatioPct,1),ms(p.sourcePDRPct,1),ms(p.usableResidual,2),failure(p.fnd,R.config.numRounds)};
        if extended
            row=[row {ms(1000*p.meanDelayPacket,1),ms(result_runtime(R,p.name),2)}]; %#ok<AGROW>
        end
        y=0.65-(k-1)*0.095;
        for j=1:numel(col)
            text(ax,col(j),y,row{j},'FontSize',fs,'Interpreter','none', ...
                'HorizontalAlignment',alignment{j},'Tag',['table|' fields{j} '|' p.name]);
        end
    end
    if ismember(g,2:4)
        delta=P(2).deliveryRatioPct-P(1).deliveryRatioPct;
        msg=sprintf('Paired delivery gain: %+.2f +/- %.2f pp; %d/%d seeds improved.', ...
            mean(delta),std(delta),nnz(delta>0),numel(delta));
        text(ax,0.02,0.25,msg,'FontSize',9,'Interpreter','none');
    end
    text(ax,0.02,0.06,'FNF means first node failure. Counts in parentheses show events observed within the horizon.', ...
        'FontSize',8,'Interpreter','none');
    checkTableFit(ax);
end

function value=failure(events,rounds)
    n=nnz(isfinite(events));
    if n==0
        value=sprintf('>%d',rounds);
    elseif n<numel(events)
        value=sprintf('%s (%d/%d)',ms(events,0),n,numel(events));
    else
        value=ms(events,0);
    end
end

function value=ms(data,places)
    n=nnz(isfinite(data));
    if n==0
        value='N/A';
    elseif n==1
        value=sprintf('%.*f',places,mean(data,'omitnan'));
    else
        value=sprintf('%.*f +/- %.*f',places,mean(data,'omitnan'),places,std(data,0,'omitnan'));
    end
end

function V=getValues(P,f)
    V=cell2mat(arrayfun(@(p) p.(f),P,'UniformOutput',false).');
end

function V=resourceValues(P,f)
    V=cell2mat(arrayfun(@(p) cellfun(@(r) r.(f),p.resources),P,'UniformOutput',false).');
end

function names=shortNames(names)
    names=strrep(names,'Tabular Q-learning','Tabular Q');
    names=strrep(names,'Double Q-learning','Double Q');
    names=strrep(names,'Double DQN','DDQN');
    names=strrep(names,'Dueling DDQN','Duel. DDQN');
    names=strrep(names,'Discrete SAC','SAC');
end

function C=palette(names)
    base={'LEACH','DEEC','PEGASIS','RL-LEACH','RL-DEEC','RL-PEGASIS','RL-Hybrid', ...
        'Tabular Q-learning','Double Q-learning','Double DQN','Dueling DDQN','SARSA','Discrete SAC'};
    rgb=[0.19 0.45 0.69;0.18 0.59 0.31;0.53 0.36 0.72;0.88 0.44 0.12; ...
        0.19 0.63 0.49;0.24 0.57 0.74;0.77 0.15 0.41;0.77 0.15 0.41; ...
        0.12 0.47 0.79;0.04 0.59 0.49;0.93 0.52 0.10;0.55 0.37 0.71;0.25 0.51 0.25];
    [ok,idx]=ismember(names,base);
    assert(all(ok),'Missing method color.');
    C=rgb(idx,:);
end

function footer(fig,note)
    ax=axes(fig,'Position',[0 0 1 0.047],'Visible','off','HitTest','off');
    text(ax,0.5,0.5,note,'HorizontalAlignment','center','Color',[0.28 0.28 0.28], ...
        'FontSize',10,'Interpreter','none');
end

function removeImage(path)
    if isfile(path), delete(path); end
end

function checkTableFit(ax)
    t=findall(ax,'Type','text');
    use=startsWith(string({t.Tag}),"table|") | strcmp({t.Tag},'summaryHeading');
    labels=t(use);
    fontSizes=cell2mat(get(labels,'FontSize'));
    % Preserve the table layout when desktop display scaling widens glyphs.
    for scale=1:-0.05:0.55
        if scale<1, set(labels,{'FontSize'},num2cell(scale*fontSizes)); end
        drawnow;
        if tableFits(cell2mat(get(labels,'Extent'))), return; end
    end
    error('Summary table could not fit its tile.');
end

function fits=tableFits(boxes)
    fits=all(boxes(:,1)>=-0.002 & boxes(:,1)+boxes(:,3)<=1.002);
    for k=1:size(boxes,1)-1
        a=boxes(k,:);
        rest=boxes(k+1:end,:);
        overlapX=min(a(1)+a(3),rest(:,1)+rest(:,3))-max(a(1),rest(:,1));
        overlapY=min(a(2)+a(4),rest(:,2)+rest(:,4))-max(a(2),rest(:,2));
        if any(overlapX>0.002 & overlapY>0.002)
            fits=false;
            return;
        end
    end
end
