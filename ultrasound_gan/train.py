"""Train the baseline U-Net++ PatchGAN model."""
import random, torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F, lpips
from tqdm import tqdm
from pytorch_msssim import ms_ssim
from torchmetrics.image import PeakSignalNoiseRatio, MultiScaleStructuralSimilarityIndexMeasure
from torch.utils.data import DataLoader
from .data import PairedDataset, input_transform, target_transform
from .models import build_generator, PatchDiscriminator
from .losses import l1_loss, fm_loss, rp_gan_loss_D, rp_gan_loss_G, gradient_penalty, lpips_loss

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("CUDA is not available. Using CPU.")

lq_dir        = "train_dataset/low_quality"
hq_dir        = "train_dataset/high_quality"
train_dataset = PairedDataset(lq_dir, hq_dir,
    input_transform=input_transform,
    target_transform=target_transform,
    augment=True)

val_dataset = PairedDataset(lq_dir, hq_dir,
    input_transform=input_transform,
    target_transform=target_transform,
    augment=False)

val_split=0.1
# ── Reproducible split indices ──
total      = len(train_dataset)
val_size   = int(total * val_split)
train_size = total - val_size

indices = torch.randperm(total, generator=torch.Generator().manual_seed(42)).tolist()

train_dataset = torch.utils.data.Subset(train_dataset, indices[:train_size])
val_dataset   = torch.utils.data.Subset(val_dataset,   indices[train_size:])
# ── DataLoaders ──
batch_size    = 8

train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True
    )
val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True
    )
psnr_metric     = PeakSignalNoiseRatio(data_range=1.0).to(device)
msssim_metric   = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(device)
gen_model = build_generator().to(device)
D_model = PatchDiscriminator()
D_model.to(device)
# Learnable log-variances (log scale for numerical stability)
# log_var_adv = nn.Parameter(torch.tensor([0.0], device=device))
log_var_l1  = nn.Parameter(torch.tensor([0.0],  device=device))
log_var_fm  = nn.Parameter(torch.tensor([0.0], device=device))
log_var_ms  = nn.Parameter(torch.tensor([0.0], device=device))
log_var_lpips = nn.Parameter(torch.tensor([0.0], device=device))

# gen_optimizer = optim.AdamW([
#     {'params': gen_model.parameters()},
#     {'params': [log_var_adv, log_var_l1, log_var_fm, log_var_ms], 'lr': 1e-4}
# ], lr=1e-4)

gen_optimizer = optim.AdamW([
    {'params': gen_model.parameters()},
    {'params': [log_var_l1, log_var_fm, log_var_ms, log_var_lpips], 'lr': 1e-4}
], lr=1e-4)
D_optimizer = optim.AdamW(D_model.parameters(), lr=1e-4*0.3)
loss_fn_lpips = lpips.LPIPS(net='vgg').to(device)

# Freeze it — you don't want gradients flowing through VGG
for param in loss_fn_lpips.parameters():
    param.requires_grad = False
num_epochs = 100
gen_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(gen_optimizer, T_0=25, T_mult=2, eta_min=1e-6)
D_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(D_optimizer, T_0=25, T_mult=2, eta_min=3e-7) #1e-6 * 0.3
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

patience = 35  # stop if no improvement for 20 epochs
no_improve = 0

best_val_msssim = 0.0

# ── Estimate initial loss scales ──
gen_model.eval()
D_model.eval()

# scale_adv, scale_l1, scale_fm, scale_ms = 0, 0, 0, 0
scale_adv, scale_l1, scale_fm, scale_ms, scale_lpips = 0, 0, 0, 0, 0
n_batches = 10

with torch.no_grad():
    for i, (lq, hq) in enumerate(train_loader):
        if i >= n_batches: break
        lq, hq = lq.to(device), hq.to(device)

        fake = gen_model(lq)
        real_out, real_feats = D_model(lq, hq, return_feats=True)
        fake_out, fake_feats = D_model(lq, fake, return_feats=True)

        scale_adv += rp_gan_loss_G(real_out, fake_out).item()
        scale_l1  += l1_loss(hq, fake).item()
        scale_fm  += fm_loss(real_feats, fake_feats).item()
        scale_ms  += (1 - ms_ssim(fake, hq, data_range=1.0, size_average=True)).item()
        scale_lpips += lpips_loss(hq, fake, loss_fn_lpips).item()

scale_adv /= n_batches
scale_l1  /= n_batches
scale_fm  /= n_batches
scale_ms  /= n_batches
scale_lpips /= n_batches

print(f"Scales -- adv: {scale_adv:.4f} ; l1: {scale_l1:.4f} ; fm: {scale_fm:.4f} ; ms: {scale_ms:.4f} ; lpips: {scale_lpips:.4f}")
# print(f"Scales -- l1: {scale_l1:.4f} ; fm: {scale_fm:.4f} ; ms: {scale_ms:.4f}")

gen_model.train()
D_model.train()

# ── Training loop ──

for epoch in range(num_epochs):

    gen_model.train()
    D_model.train()

    total_D, total_G, total_l1, total_fm, total_adv, total_ms, total_lpips = 0, 0, 0, 0, 0, 0, 0

    for lq, hq in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        lq = lq.to(device)
        hq = hq.to(device)       
        
        D_optimizer.zero_grad()
        real = hq.detach().requires_grad_(True)
        real_out = D_model(lq, real)

        # ---- Train D ----
       
        fake_d   = gen_model(lq).detach().requires_grad_(True)
        fake_out = D_model(lq, fake_d)

        loss_D = (
            rp_gan_loss_D(real_out, fake_out)
            + gradient_penalty(real_out, real,   gamma=0.1) 
            # + gradient_penalty(fake_out, fake_d, gamma=0.5)
        )

        loss_D.backward()
        torch.nn.utils.clip_grad_norm_(D_model.parameters(), max_norm=1.0)
        D_optimizer.step()

        # ---- Train G (D frozen) ----
        for p in D_model.parameters(): p.requires_grad = False

        
        gen_optimizer.zero_grad()

        fake = gen_model(lq)
        fake_out_g, fake_feats_g = D_model(lq, fake, return_feats=True)

        with torch.no_grad():
            real_out_for_g, real_feats_for_g = D_model(lq, hq, return_feats=True)

        adv = rp_gan_loss_G(real_out_for_g, fake_out_g)/scale_adv
        # adv = rp_gan_loss_G(real_out_for_g, fake_out_g)
        l1  = l1_loss(hq, fake)/scale_l1
        fm  = fm_loss(real_feats_for_g, fake_feats_g)/scale_fm
        msssim_loss = (1 - ms_ssim(fake, hq, data_range=1.0, size_average=True))/scale_ms
        lpips_score = lpips_loss(hq, fake, loss_fn_lpips) / scale_lpips

        loss_G = (
            # torch.exp(-log_var_adv) * adv + log_var_adv +
            adv +
            torch.exp(-log_var_l1)  * l1  + log_var_l1  +
            torch.exp(-log_var_fm)  * fm  + log_var_fm +
            torch.exp(-log_var_ms)  * msssim_loss + log_var_ms +
            torch.exp(-log_var_lpips)  * lpips_score + log_var_lpips
        )

        # loss_G = (
        #         0.05 * adv +
        #         10.0 * l1 +
        #         1.0 * fm +
        #         1.0 * msssim_loss
        #     )

        loss_G.backward()
        torch.nn.utils.clip_grad_norm_(gen_model.parameters(), max_norm=1.0)
        gen_optimizer.step()

        with torch.no_grad():
            # log_var_adv.clamp_(min=-2.0, max=-0.182)
            log_var_l1.clamp_(min=-0.5, max=0.5)
            log_var_fm.clamp_(min=-0.5, max=0.5)
            log_var_ms.clamp_(min=-0.5, max=0.5)
            log_var_lpips.clamp_(min=-0.5, max=0.5)

        # Restore D's trainable params
        for p in D_model.parameters(): p.requires_grad = True

        # ---- Accumulate ----
        total_D   += loss_D.item()
        total_G   += loss_G.item()
        total_adv += adv.item()
        total_l1  += l1.item()
        total_fm  += fm.item()
        total_ms += msssim_loss.item()
        total_lpips += lpips_score.item()

    # ---- Epoch log ----
    n = len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}] ;  D: {total_D/n:.4f} ; G: {total_G/n:.4f} ; adv: {total_adv/n:.4f} ; L1: {total_l1/n:.4f} ; FM: {total_fm/n:.4f} ; MS: {total_ms/n:.4f} ; LPIPS: {total_lpips/n:.4f}")
    # print(f"w_adv: {torch.exp(-log_var_adv).item():.3f} ; w_l1: {torch.exp(-log_var_l1).item():.3f} ; w_fm: {torch.exp(-log_var_fm).item():.3f} ; w_ms: {torch.exp(-log_var_ms).item():.3f}")
    print(f"w_l1: {torch.exp(-log_var_l1).item():.3f} ; w_fm: {torch.exp(-log_var_fm).item():.3f} ; w_ms: {torch.exp(-log_var_ms).item():.3f} ; w_lpips: {torch.exp(-log_var_lpips).item():.3f}")

    

    # ---- Validation ----
    gen_model.eval()
    D_model.eval()

    val_l1, val_adv, val_psnr, val_msssim, val_lpips = 0, 0, 0, 0, 0

    with torch.no_grad():
        for lq, hq in tqdm(val_loader, desc="Val"):
            lq = lq.to(device)
            hq = hq.to(device)

            fake = gen_model(lq)

            real_out = D_model(lq, hq)
            fake_out = D_model(lq, fake)

            val_adv += rp_gan_loss_G(real_out, fake_out).item()
            val_l1  += l1_loss(hq, fake).item()
            val_psnr  += psnr_metric(fake, hq).item()
            val_msssim += msssim_metric(fake, hq).item()
            val_lpips += lpips_loss(hq, fake, loss_fn_lpips).item()

    m = len(val_loader)
    print(f"Val -- adv: {val_adv/m:.4f} ; L1: {val_l1/m:.4f} ; PSNR: {val_psnr/m:.2f} ; MS-SSIM: {val_msssim/m:.4f} ; LPIPS: {val_lpips/m:.4f}")

    if val_msssim/m > best_val_msssim:
        no_improve = 0
        best_val_msssim = val_msssim/m
        torch.save({
            'epoch': epoch,
            'gen_model': gen_model.state_dict(),
            'D_model': D_model.state_dict(),
            'gen_optimizer': gen_optimizer.state_dict(),
            'D_optimizer': D_optimizer.state_dict(),
            # 'log_var_adv': log_var_adv,
            'log_var_l1': log_var_l1,
            'log_var_fm': log_var_fm,
            'log_var_ms': log_var_ms,
            'log_var_lpips': log_var_lpips,
            'scale_adv': scale_adv,
            'scale_l1': scale_l1,
            'scale_fm': scale_fm,
            'scale_ms': scale_ms,
            'scale_lpips': scale_lpips,
        }, 'best_model_rerun.pth')
        print(f"  >> Saved best model (MS-SSIM: {best_val_msssim:.4f})")
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} — no improvement for {patience} epochs")
            break
            
    gen_scheduler.step()
    D_scheduler.step()
