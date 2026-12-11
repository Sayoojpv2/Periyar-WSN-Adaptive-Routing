classdef DiscreteSAC < handle
% DISCRETESAC Stochastic masked actor, twin critics and uniform replay.
    properties (SetAccess=private)
        config
        actor
        critic1
        critic2
        target1
        target2
        updates = 0
        stored = 0
    end
    properties (Access=private)
        replay
        X
        Xnext
        action
        reward
        terminal
        pointer = 0
        actorM = struct()
        actorV = struct()
        critic1M = struct()
        critic1V = struct()
        critic2M = struct()
        critic2V = struct()
    end

    methods
        function obj = DiscreteSAC(n,initStream,replayStream,overrides)
            cfg = DiscreteSAC.defaults(n);
            for field = fieldnames(overrides)'
                name = field{1};
                assert(ismember(name,{'capacity','batch','warmup'}), 'Unknown SAC development setting %s.',name);
                validateattributes(overrides.(name),{'numeric'},{'scalar','finite','integer','positive'});
                cfg.(name) = overrides.(name);
            end
            assert(cfg.batch<=cfg.warmup && cfg.warmup<=cfg.capacity,'Invalid SAC replay configuration.');
            obj.config = cfg;
            obj.actor = HybridNetwork.init(cfg,false,initStream);
            obj.critic1 = HybridNetwork.init(cfg,false,initStream);
            obj.critic2 = HybridNetwork.init(cfg,false,initStream);
            obj.target1 = obj.critic1;
            obj.target2 = obj.critic2;
            obj.replay = replayStream;
            obj.X = zeros(cfg.capacity,cfg.nIn,'single');
            obj.Xnext = zeros(cfg.capacity,cfg.nIn,'single');
            obj.action = zeros(cfg.capacity,1);
            obj.reward = zeros(cfg.capacity,1);
            obj.terminal = false(cfg.capacity,1);
        end

        function [action,entropy] = choose(obj,x,stream)
            mask = obj.mask(x);
            valid = find(mask);
            assert(~isempty(valid),'SAC cannot act without a valid action.');
            [p,logp] = DiscreteSAC.distribution(HybridNetwork.forward(obj.actor,x,false),mask);
            k = min(numel(valid),1+nnz(rand(stream)>=cumsum(p(valid))));
            action = valid(k);
            entropy = -sum(p.*logp);
        end

        function stats = observe(obj,x,action,reward,xnext,terminal,gamma)
            cfg = obj.config;
            mask = obj.mask(x);
            assert(mask(action),'Invalid current SAC action in replay.');
            if terminal
                xnext = zeros(1,cfg.nIn,'single');
            else
                assert(any(obj.mask(xnext)),'A nonterminal SAC transition needs a valid next action.');
            end
            obj.pointer = mod(obj.pointer,cfg.capacity)+1;
            k = obj.pointer;
            obj.stored = min(obj.stored+1,cfg.capacity);
            obj.X(k,:) = x;
            obj.Xnext(k,:) = xnext;
            obj.action(k) = action;
            obj.reward(k) = reward;
            obj.terminal(k) = terminal;
            stats = [];
            if obj.stored < cfg.warmup, return; end

            idx = randi(obj.replay,obj.stored,cfg.batch,1);
            x = obj.X(idx,:);
            xnext = obj.Xnext(idx,:);
            action = obj.action(idx);
            reward = obj.reward(idx);
            terminal = obj.terminal(idx);
            y = reward;
            live = ~terminal;
            if any(live)
                next = xnext(live,:);
                logits = HybridNetwork.forward(obj.actor,next,false);
                target1 = HybridNetwork.forward(obj.target1,next,false);
                target2 = HybridNetwork.forward(obj.target2,next,false);
                y(live) = DiscreteSAC.softTarget(reward(live),gamma,false(nnz(live),1), ...
                    logits,obj.mask(next),target1,target2,cfg.temperature);
            end

            [q1,c1] = HybridNetwork.forward(obj.critic1,x,false);
            [q2,c2] = HybridNetwork.forward(obj.critic2,x,false);
            [loss1,dq1] = DiscreteSAC.criticLoss(q1,action,y);
            [loss2,dq2] = DiscreteSAC.criticLoss(q2,action,y);
            g1 = HybridNetwork.backward(obj.critic1,c1,dq1,false);
            g2 = HybridNetwork.backward(obj.critic2,c2,dq2,false);
            obj.updates = obj.updates+1;
            [obj.critic1,obj.critic1M,obj.critic1V] = HybridNetwork.adam( ...
                obj.critic1,g1,obj.critic1M,obj.critic1V,obj.updates,cfg,cfg.criticLR);
            [obj.critic2,obj.critic2M,obj.critic2V] = HybridNetwork.adam( ...
                obj.critic2,g2,obj.critic2M,obj.critic2V,obj.updates,cfg,cfg.criticLR);

            [logits,cache] = HybridNetwork.forward(obj.actor,x,false);
            qmin = min(HybridNetwork.forward(obj.critic1,x,false),HybridNetwork.forward(obj.critic2,x,false));
            [actorLoss,dlogits,entropy] = DiscreteSAC.actorLoss(logits,obj.mask(x),qmin,cfg.temperature);
            ga = HybridNetwork.backward(obj.actor,cache,dlogits,false);
            [obj.actor,obj.actorM,obj.actorV] = HybridNetwork.adam( ...
                obj.actor,ga,obj.actorM,obj.actorV,obj.updates,cfg,cfg.actorLR);
            obj.target1 = HybridNetwork.polyak(obj.target1,obj.critic1,cfg.tau);
            obj.target2 = HybridNetwork.polyak(obj.target2,obj.critic2,cfg.tau);
            stats = [loss1 loss2 actorLoss entropy];
            assert(all(isfinite(stats)),'Nonfinite SAC training diagnostics.');
        end
    end

    methods (Access=private)
        function mask = mask(obj,x)
            A = obj.config.nOut;
            mask = x(:,8*A+(1:A))>0;
        end
    end

    methods (Static)
        function cfg = defaults(n)
            cfg = struct('nIn',9*(n+1)+n,'nH',64,'nOut',n+1, ...
                'temperature',0.12,'actorLR',3e-4,'criticLR',3e-4,'tau',0.005, ...
                'beta1',0.9,'beta2',0.999,'epsAdam',1e-8,'clip',10, ...
                'capacity',8192,'batch',32,'warmup',500);
        end

        function [p,logp] = distribution(logits,mask)
            % Zero p and neutral logp at invalid slots; neither contributes.
            masked = logits;
            masked(~mask) = -Inf;
            rowMax = max(masked,[],2);
            rowMax(~any(mask,2)) = 0;
            shifted = masked-rowMax;
            logp = shifted-log(max(1,sum(exp(shifted),2)));
            logp(~mask) = 0;
            p = exp(logp).*mask;
        end

        function y = softTarget(r,gamma,terminal,logits,mask,q1,q2,alpha)
            live = ~terminal(:);
            assert(all(any(mask(live,:),2)),'Nonterminal SAC target has no valid actions.');
            y = r(:);
            [p,logp] = DiscreteSAC.distribution(logits(live,:),mask(live,:));
            q = min(q1(live,:),q2(live,:));
            q(~mask(live,:)) = 0;
            y(live) = y(live)+gamma*sum(p.*(q-alpha*logp),2);
        end

        function [loss,g,entropy] = actorLoss(logits,mask,q,alpha)
            [p,logp] = DiscreteSAC.distribution(logits,mask);
            q(~mask) = 0;
            term = alpha*logp-q;
            expected = sum(p.*term,2);
            loss = mean(expected);
            g = p.*(term-expected)/size(p,1);
            entropy = -mean(sum(p.*logp,2));
        end

        function [loss,g] = criticLoss(q,action,y)
            idx = sub2ind(size(q),(1:size(q,1))',action(:));
            err = q(idx)-y(:);
            loss = 0.5*mean(err.^2);
            g = zeros(size(q));
            g(idx) = err/numel(err);
        end
    end
end
