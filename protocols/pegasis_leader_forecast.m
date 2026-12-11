function model = pegasis_leader_forecast(chain, reports, energy, link)
% Forecast costs and disablement for every leader using only the distance prior.
% A bundle is one frame: the Bernoulli link event transfers all reports or none.
    count=reports(chain);
    battery=energy(chain);
    n=numel(chain);
    k=0:sum(count);
    rx=link.rxFuse*k;
    [left,leftCost,leftFail]=walk(1:n);
    [right,rightCost,rightFail]=walk(n:-1:1);
    model.goodput=zeros(1,n);
    model.totalCost=zeros(1,n);
    model.headCost=zeros(1,n);
    model.headRisk=zeros(1,n);
    model.failures=zeros(1,n);
    model.pressure=zeros(1,n);
    for h=1:n
        % Left finishes first. If it disables the head, the last right TX is skipped.
        joint=left(h,:)'*right(h,:);
        leftOK=rx(:)<=battery(h);
        rxLeft=rx(:).*leftOK;
        rxRight=leftOK.*(rx<=battery(h)-rxLeft);
        atHead=k(:)+k+count(h);
        beforeTx=battery(h)-rxLeft-rxRight.*rx;
        tx=atHead*link.sink(h);
        canUpload=rxRight & tx<=beforeTx;
        headCost=sum(joint.*(rxLeft+rxRight.*rx+tx.*canUpload),'all');
        headRisk=sum(joint.*~canUpload,'all');
        cost=leftCost(h,:)+rightCost(h,:);
        failures=sum(leftFail(h,:)+rightFail(h,:))+headRisk;
        if h<n
            % The right neighbor's own previously incurred RX remains charged.
            skip=sum(left(h,~leftOK));
            mass=right(h+1,:);
            rightRX=sum(mass.*rx.*(rx<=battery(h+1)));
            rightRxFail=sum(mass(rx>battery(h+1)));
            cost(h+1)=cost(h+1)-skip*(rightCost(h,h+1)-rightRX);
            failures=failures-skip*(rightFail(h,h+1)-rightRxFail);
        end
        cost(h)=headCost;
        model.goodput(h)=link.sinkPrior(h)*sum(joint.*atHead.*canUpload,'all');
        model.totalCost(h)=sum(cost);
        model.headCost(h)=headCost;
        model.headRisk(h)=headRisk;
        model.failures(h)=failures;
        model.pressure(h)=sum(min(1,cost./max(battery,link.rxFuse)));
    end

    function [arrivals,costs,failures]=walk(order)
        arrivals=zeros(n,numel(k));
        costs=zeros(n,n);
        failures=zeros(n,n);
        arrivals(order(1),1)=1;
        for step=1:n-1
            i=order(step); j=order(step+1);
            edgeIndex=min(i,j);
            mass=arrivals(i,:);
            canRx=rx<=battery(i);
            bundle=count(i)+k;
            tx=bundle*link.edge(edgeIndex);
            canTx=canRx & tx<=battery(i)-rx;
            costs(j,:)=costs(i,:);
            costs(j,i)=sum(mass.*(rx.*canRx+tx.*canTx));
            failures(j,:)=failures(i,:);
            failures(j,i)=sum(mass.*~canTx);
            valid=canTx & bundle>0 & mass>0;
            moved=mass(valid)*link.edgePrior(edgeIndex);
            arrivals(j,bundle(valid)+1)=moved;
            arrivals(j,1)=1-sum(moved);
        end
    end
end
