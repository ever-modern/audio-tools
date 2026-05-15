"""
RVC Training Launcher - handles v1 and v2, no DDP, no pretrained.
"""
import os, sys, traceback, logging, datetime, random, json, shutil
from time import time

rvc_dir = os.getcwd()  # should be RVC_DIR
sys.path.insert(0, rvc_dir)

import torch
_load = torch.load
torch.load = lambda f, *a, **kw: _load(f, *a, **{**kw, 'weights_only': False}) if 'weights_only' not in kw else _load(f, *a, **kw)

from infer.lib.train import utils
hps = utils.get_hparams()

os.environ["CUDA_VISIBLE_DEVICES"] = hps.gpus.replace("-", ",")
hps.train.fp16_run = False

logger = utils.get_logger(hps.model_dir)
torch.manual_seed(hps.train.seed)
torch.cuda.set_device(0 if torch.cuda.is_available() else -1)

# Determine which feature dim and model to use
is_v2 = 'v2' in hps.version
feat_dim = 768 if is_v2 else 256
feat_dir_name = f'3_feature{feat_dim}'

from infer.lib.train.data_utils import TextAudioLoaderMultiNSFsid, DistributedBucketSampler, TextAudioCollateMultiNSFsid
from torch.utils.data import DataLoader
from infer.lib.infer_pack import commons

if is_v2:
    from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid as RVC_Model_f0
    from infer.lib.infer_pack.models import MultiPeriodDiscriminatorV2 as MultiPeriodDiscriminator
else:
    from infer.lib.infer_pack.models import SynthesizerTrnMs256NSFsid as RVC_Model_f0
    from infer.lib.infer_pack.models import MultiPeriodDiscriminator as MultiPeriodDiscriminator

# Regenerate filelist for the correct feature dir
exp_dir = hps.model_dir  # e.g. ./logs/Tacksad-Singer-1
# Fallback: if the feature dir for this version doesn't exist, try the other
if not os.path.exists(os.path.join(exp_dir, feat_dir_name)):
    alt = '3_feature768' if not is_v2 else '3_feature256'
    if os.path.exists(os.path.join(exp_dir, alt)):
        feat_dir_name = alt
        feat_dim = 768 if '768' in alt else 256
gt_dir = os.path.join(exp_dir, '0_gt_wavs')
feat_dir = os.path.join(exp_dir, feat_dir_name)
f0_dir = os.path.join(exp_dir, '2a_f0')
f0nsf_dir = os.path.join(exp_dir, '2b-f0nsf')
mute_dir = os.path.join(rvc_dir, 'logs', 'mute')

names = list(set(
    f.replace('.wav', '') for f in os.listdir(gt_dir) if f.endswith('.wav')
) & set(f.replace('.npy', '') for f in os.listdir(feat_dir) if f.endswith('.npy')))

srk = f'{hps.sample_rate}'  # use as-is, don't convert
if hps.sample_rate.isdigit() and len(hps.sample_rate) <= 5:
    srk = f'{int(hps.sample_rate)//1000}k'

lines = [f'{gt_dir}/{n}.wav|{feat_dir}/{n}.npy|{f0_dir}/{n}.wav.npy|{f0nsf_dir}/{n}.wav.npy|0' for n in names]
lines += [f'{mute_dir}/0_gt_wavs/mute{srk}.wav|{mute_dir}/{feat_dir_name}/mute.npy|{mute_dir}/2a_f0/mute.wav.npy|{mute_dir}/2b-f0nsf/mute.wav.npy|0'] * 2
random.shuffle(lines)

with open(os.path.join(exp_dir, 'filelist.txt'), 'w') as f:
    f.write('\n'.join(lines) + '\n')

logger.info(f'Dataset: {len(names)} items, {len(lines)} filelist entries, feat={feat_dim}d')

dataset = TextAudioLoaderMultiNSFsid(hps.data.training_files, hps.data)
sampler = DistributedBucketSampler(dataset, hps.train.batch_size, [100,200,300,400,500,600,700,800,900], num_replicas=1, rank=0, shuffle=True)
loader = DataLoader(dataset, num_workers=0, shuffle=False, pin_memory=True, collate_fn=TextAudioCollateMultiNSFsid(), batch_sampler=sampler)

net_g = RVC_Model_f0(hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length, **hps.model, is_half=False, sr=hps.sample_rate).cuda()
net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).cuda()

optim_g = torch.optim.AdamW(net_g.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
optim_d = torch.optim.AdamW(net_d.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=hps.train.lr_decay, last_epoch=-1)
sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=hps.train.lr_decay, last_epoch=-1)

from torch.cuda.amp import GradScaler, autocast
scaler = GradScaler(enabled=False)
from torch.utils.tensorboard import SummaryWriter
from infer.lib.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from infer.lib.train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from infer.lib.train.process_ckpt import savee
import torch.nn.functional as F

writer = SummaryWriter(log_dir=exp_dir)

global_step = 0
for epoch in range(1, hps.total_epoch + 1):
    logger.info(f"=== Epoch {epoch}/{hps.total_epoch} ===")
    start = time()
    for batch_idx, items in enumerate(loader):
        phone, plen, pitch, pitchf, spec, slen, wav, wlen, sid = [t.cuda() for t in items]
        
        y_hat, ids, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = \
            net_g(phone, plen, pitch, pitchf, spec, slen, sid)
        
        mel = spec_to_mel_torch(spec, hps.data.filter_length, hps.data.n_mel_channels,
                                 hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax)
        y_mel = commons.slice_segments(mel, ids, hps.train.segment_size // hps.data.hop_length)
        y_hat_mel = mel_spectrogram_torch(
            y_hat.squeeze(1).float(), hps.data.filter_length, hps.data.n_mel_channels,
            hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
            hps.data.mel_fmin, hps.data.mel_fmax)
        wave = commons.slice_segments(wav, ids * hps.data.hop_length, hps.train.segment_size)
        
        # Disc
        yd_r, yd_g, _, _ = net_d(wave, y_hat.detach())
        loss_d, _, _ = discriminator_loss(yd_r, yd_g)
        optim_d.zero_grad(); loss_d.backward(); optim_d.step()
        
        # Gen
        yd_r, yd_g, fm_r, fm_g = net_d(wave, y_hat)
        loss_g, _ = generator_loss(yd_g)
        loss = loss_g + feature_loss(fm_r, fm_g) + \
               F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel + \
               kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
        
        optim_g.zero_grad(); loss.backward(); optim_g.step()
        global_step += 1
    
    sched_g.step(); sched_d.step()
    logger.info(f"  Epoch {epoch}: {time()-start:.1f}s | g_loss={loss_g.item():.4f} d_loss={loss_d.item():.4f}")
    
    if epoch % hps.save_every_epoch == 0:
        torch.save({"model": net_g.state_dict(), "iteration": epoch}, f"{exp_dir}/G_{epoch}.pth")
        torch.save({"model": net_d.state_dict(), "iteration": epoch}, f"{exp_dir}/D_{epoch}.pth")
    
    if epoch >= hps.total_epoch:
        logger.info("Complete! Saving final model...")
        savee(net_g.state_dict(), hps.sample_rate, hps.if_f0, hps.name, epoch, hps.version, hps)
        break

logger.info("Done!")
