classdef HybridNetwork
% HYBRIDNETWORK Base-MATLAB MLP operations shared by DDQN and Discrete SAC.
    methods (Static)
        function net = init(cfg, dueling, stream)
            he = @(fi,fo) (rand(stream,fi,fo)*2-1)*sqrt(6/fi);
            net.W1 = he(cfg.nIn,cfg.nH); net.b1 = zeros(1,cfg.nH);
            net.W2 = he(cfg.nH,cfg.nH); net.b2 = zeros(1,cfg.nH);
            if dueling
                net.Wv = he(cfg.nH,1); net.bv = 0;
                net.Wa = he(cfg.nH,cfg.nOut); net.ba = zeros(1,cfg.nOut);
            else
                net.Wo = he(cfg.nH,cfg.nOut); net.bo = zeros(1,cfg.nOut);
            end
        end

        function [values,c] = forward(net,X,dueling)
            X = double(X);
            z1 = X*net.W1+net.b1; h1 = max(z1,0);
            z2 = h1*net.W2+net.b2; h2 = max(z2,0);
            mask = []; count = [];
            if dueling
                A = numel(net.ba);
                mask = X(:,8*A+(1:A));
                count = max(1,sum(mask,2));
                adv = h2*net.Wa+net.ba;
                values = h2*net.Wv+net.bv + adv-sum(adv.*mask,2)./count;
            else
                values = h2*net.Wo+net.bo;
            end
            if nargout > 1
                c = struct('X',X,'z1',z1,'h1',h1,'z2',z2,'h2',h2,'mask',mask,'count',count);
            end
        end

        function g = backward(net,c,dQ,dueling)
            if dueling
                dV = sum(dQ,2);
                dA = dQ-(dV./c.count).*c.mask;
                g.Wv = c.h2'*dV; g.bv = sum(dV,1);
                g.Wa = c.h2'*dA; g.ba = sum(dA,1);
                dh2 = dV*net.Wv'+dA*net.Wa';
            else
                g.Wo = c.h2'*dQ; g.bo = sum(dQ,1);
                dh2 = dQ*net.Wo';
            end
            dz2 = dh2.*(c.z2>0);
            g.W2 = c.h1'*dz2; g.b2 = sum(dz2,1);
            dz1 = (dz2*net.W2').*(c.z1>0);
            g.W1 = c.X'*dz1; g.b1 = sum(dz1,1);
        end

        function [net,m,v] = adam(net,g,m,v,step,cfg,rate)
            fields = fieldnames(g);
            normSquared = 0;
            for k = 1:numel(fields)
                name = fields{k};
                normSquared = normSquared + sum(g.(name).^2,'all');
            end
            scale = min(1,cfg.clip/max(sqrt(normSquared),realmin));
            firstBias = 1-cfg.beta1^step;
            secondBias = 1-cfg.beta2^step;
            for k = 1:numel(fields)
                name = fields{k};
                grad = scale*g.(name);
                if step == 1
                    m.(name) = zeros(size(grad));
                    v.(name) = zeros(size(grad));
                end
                m.(name) = cfg.beta1*m.(name)+(1-cfg.beta1)*grad;
                v.(name) = cfg.beta2*v.(name)+(1-cfg.beta2)*grad.^2;
                net.(name) = net.(name)-rate*(m.(name)/firstBias)./(sqrt(v.(name)/secondBias)+cfg.epsAdam);
            end
        end

        function target = polyak(target,online,tau)
            for field = fieldnames(target)'
                name = field{1};
                target.(name) = (1-tau)*target.(name)+tau*online.(name);
            end
        end

        function n = count(net)
            n = sum(structfun(@numel,net));
        end
    end
end
