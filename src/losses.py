import torch
import torch.nn.functional as F

def l1_loss(x,x_recon):
    l1 = F.l1_loss(x_recon, x, reduction='mean')
    return l1

def fm_loss(real_feats, fake_feats):
    loss = 0
    for rf, ff in zip(real_feats, fake_feats):
        loss += torch.mean(torch.abs(rf.detach() - ff))
    return loss

def rp_gan_loss_D(real_logits, fake_logits):
    fake_mean = fake_logits.detach().mean()
    real_mean = real_logits.detach().mean()
    real_loss = F.softplus(-(real_logits - fake_mean))
    fake_loss = F.softplus( fake_logits - real_mean)
    return real_loss.mean() + fake_loss.mean()

def rp_gan_loss_G(real_logits, fake_logits):
    fake_mean = fake_logits.detach().mean()
    real_mean = real_logits.detach().mean()
    real_loss = F.softplus( real_logits - fake_mean)
    fake_loss = F.softplus(-(fake_logits - real_mean))
    return real_loss.mean() + fake_loss.mean()

def gradient_penalty(d_out, x, gamma=1.0):
    grads = torch.autograd.grad(
        outputs=d_out.mean(),
        inputs=x,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    grad_norm_sq = grads.reshape(grads.size(0), -1).pow(2).sum(1)
    
    return (gamma / 2) * grad_norm_sq.mean()

def lpips_loss(hq, fake, loss_fn):
    fake_3ch = fake.repeat(1, 3, 1, 1) * 2 - 1   # [0,1] → [-1,1]
    hq_3ch   = hq.repeat(1, 3, 1, 1)   * 2 - 1
    return loss_fn(fake_3ch, hq_3ch).mean()
