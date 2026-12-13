def step(self, closure=None): 
    #optimizasyon döngüsünün 1 adımı
    
    loss = None
    if closure is not None:
        loss = closure

    for param_group in self.param_groups:
        for p in param_group['params']:
            if p.grad is None:
                continue
            #gradyanı al
            grad = p.grad.data

            #şu anki durumu al
            state = self.state[p]

            #beta parametrelerini al
            beta1, beta2 = param_group['betas']

            #state'in başlangıç değerlerini ata
            if len(state) == 0:
                state['step'] = 0
                # gradyanın EMA'sı
                state['exp_avg'] = torch.zeros_like(p.data, memory_format=torch.preserve_format) \
                    if version_higher else torch.zeros_like(p.data)
                
                #gt - mt için EMA
                state['exp_avg_var'] = torch.zeros_like(p.data, memory_format=torch.preserve_format) \
                    if version_higher else torch.zeros_like(p.data)

            
            #şu anki state değişkenini al
            exp_avg, exp_avg_var = state['exp_avg'], state['exp_avg_var']

            # bir adım ileri git
            state['step'] += 1

            # 1 - b1t beta1'in t.nci adımdaki değeri 
            bias_correction1 = 1 - beta1 ** state['step']

            # 1 - b2t beta2'in t.nci adımdaki değeri 
            bias_correction2 = 1 - beta2 ** state['step']

            # güncelle

            #mt = beta1 * mt-1 + (1 - beta) * grad 
            # alpha parametresi önce çarpar sonra ekler
            exp_avg.mul_(beta1).add_(grad, alpha = 1 - beta1)


            #g(t) - m(t)
            grad_residual = grad - exp_avg

            #st = beta2 * st-1 + (gt - mt)^2(1 - beta2) (epsilon sonradan eklenecek)
            exp_avg_var.mul_(beta2).addcmul_(grad_residual, grad_residual, value = 1 - beta2)
            
            #bölen = kök st şapka + epsilon / (1,b2t) + epsilon
            # st'nin epsilonunu ve shat'in epsilonunu ekle
            denom = (exp_avg_var.add_(param_group['eps']).sqrt() / math.sqrt(bias_correction2)).add_(param_group['eps'])

            # alpha / (1 - b2t)
            step_size = param_group['lr'] / bias_correction1

            p.data.addcdiv(exp_avg, denom, value=-step_size)
        
    return loss
                
                


                
                
                    
                

