import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import utils
from models.unet import DiffusionUNet
from models.decom import CTDN
from models.tafdc import TAFDC


class SingleDeviceModel(nn.Module):
    """Preserve the checkpoint's module.* namespace when CUDA is not in use."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class EMAHelper(object):
    def __init__(self, mu=0.9999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, (nn.DataParallel, SingleDeviceModel)):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, (nn.DataParallel, SingleDeviceModel)):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (1. - self.mu) * param.data + self.mu * self.shadow[name].data

    def ema(self, module):
        if isinstance(module, (nn.DataParallel, SingleDeviceModel)):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
            module_copy = type(inner_module)(inner_module.config).to(inner_module.config.device)
            module_copy.load_state_dict(inner_module.state_dict())
            module_copy = nn.DataParallel(module_copy)
        else:
            module_copy = type(module)(module.config).to(module.config.device)
            module_copy.load_state_dict(module.state_dict())
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = state_dict


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


class Net(nn.Module):
    def __init__(self, args, config):
        super(Net, self).__init__()

        self.args = args
        self.config = config
        self.device = config.device

        self.Unet = DiffusionUNet(config)
        if self.args.mode == 'training':
            self.decom = self.load_stage1(CTDN(), 'ckpt/stage1')
        else:
            self.decom = CTDN()

        options = getattr(config, 'tafdc', None)
        channels = self.decom.ReconNet.channel_down.conv2.out_channels
        if self.Unet.conv_in.in_channels != 2 * channels or config.model.out_ch != channels:
            raise ValueError('Stage 2 requires matching CTDN condition and LRDM latent channels')
        self.tafdc = TAFDC(channels, **(vars(options) if options is not None else {}))

        betas = get_beta_schedule(
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )

        self.betas = torch.from_numpy(betas).float()
        self.num_timesteps = self.betas.shape[0]

    @staticmethod
    def compute_alpha(beta, t):
        beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
        a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
        return a

    @staticmethod
    def load_stage1(model, model_dir):
        checkpoint = utils.logging.load_checkpoint(os.path.join(model_dir, 'stage1_weight.pth.tar'), 'cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'], strict=True)
        return model

    def predict_noise(self, condition, noisy, t):
        condition = self.tafdc(condition, t)
        return self.Unet(torch.cat([condition, noisy], dim=1), t)

    def sample_training(self, x_cond, b, eta=0.):
        skip = self.config.diffusion.num_diffusion_timesteps // self.config.diffusion.num_sampling_timesteps
        seq = range(0, self.config.diffusion.num_diffusion_timesteps, skip)
        n, c, h, w = x_cond.shape
        seq_next = [-1] + list(seq[:-1])
        x = torch.randn(n, c, h, w, device=x_cond.device)
        xs = [x]
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = self.compute_alpha(b, t.long())
            at_next = self.compute_alpha(b, next_t.long())
            xt = xs[-1].to(x.device)

            et = self.predict_noise(x_cond, xt, t)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next.to(x.device))

        return xs[-1]

    def forward(self, inputs):
        data_dict = {}

        b = self.betas.to(inputs.device)

        if self.training:
            output = self.decom(inputs, pred_fea=None)
            low_R, low_L, low_fea, high_L = output["low_R"], output["low_L"], \
                output["low_fea"], output["high_L"]
            low_condition_norm = utils.data_transform(low_fea)

            t = torch.randint(low=0, high=self.num_timesteps, size=(low_condition_norm.shape[0] // 2 + 1,)).to(
                self.device)
            t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:low_condition_norm.shape[0]].to(inputs.device)
            a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)

            e = torch.randn_like(low_condition_norm)

            high_input_norm = utils.data_transform(low_R * high_L)

            x = high_input_norm * a.sqrt() + e * (1.0 - a).sqrt()
            noise_output = self.predict_noise(low_condition_norm, x, t.float())

            pred_fea = self.sample_training(low_condition_norm, b)
            pred_fea = utils.inverse_data_transform(pred_fea)
            reference_fea = low_R * torch.pow(low_L, 0.2)

            data_dict["noise_output"] = noise_output
            data_dict["e"] = e

            data_dict["pred_fea"] = pred_fea
            data_dict["reference_fea"] = reference_fea
            data_dict["low_R"] = low_R.detach()
            data_dict["low_L"] = low_L.detach()

        else:
            output = self.decom(inputs, pred_fea=None)
            low_fea = output["low_fea"]
            low_condition_norm = utils.data_transform(low_fea)

            pred_fea = self.sample_training(low_condition_norm, b)
            pred_fea = utils.inverse_data_transform(pred_fea)
            pred_x = self.decom(inputs, pred_fea=pred_fea)["pred_img"]
            data_dict["pred_x"] = pred_x

        return data_dict


class DenoisingDiffusion(object):
    def __init__(self, args, config):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device

        self.model = Net(args, config)
        self.model.to(self.device)
        if self.device.type == 'cuda':
            self.model = torch.nn.DataParallel(self.model, device_ids=range(torch.cuda.device_count()))
        else:
            self.model = SingleDeviceModel(self.model)

        self.ema_helper = EMAHelper()
        self.ema_helper.register(self.model)

        self.l2_loss = torch.nn.MSELoss()
        self.l1_loss = torch.nn.L1Loss()

        self.optimizer = utils.optimize.get_optimizer(self.config, self.model.parameters())
        self.start_epoch, self.step = 0, 0
        self.resume_batch = 0
        self.resume_rng = None
        self.model.module.decom.requires_grad_(False)

    def load_ddm_ckpt(self, load_path, ema=False, resume=False):
        checkpoint = utils.logging.load_checkpoint(load_path, 'cpu', weights_only=False)
        # Canonicalize only the DataParallel prefix, never suppress backbone mismatches.
        state = checkpoint['state_dict']
        if state and all(not k.startswith('module.') for k in state):
            state = {'module.' + k: v for k, v in state.items()}
        current = self.model.state_dict()
        spec = self.model.module.tafdc.spec
        saved_spec = checkpoint.get('tafdc')
        legacy = saved_spec is None
        if not legacy and saved_spec != spec:
            raise ValueError(f'TAFDC checkpoint/config mismatch: {saved_spec} != {spec}')
        if legacy:
            if any(k.startswith('module.tafdc.') for k in state):
                raise ValueError('TAFDC weights require checkpoint mode metadata')
            original_keys = {k for k in current if not k.startswith('module.tafdc.')}
            if set(state) != original_keys:
                raise RuntimeError(f'Original checkpoint keys mismatch: missing={original_keys - set(state)}, '
                                   f'unexpected={set(state) - original_keys}')
            state = dict(state)
            state.update({k: v for k, v in current.items() if k.startswith('module.tafdc.')})
        self.model.load_state_dict(state, strict=True)
        # Register after loading: legacy checkpoints without EMA must never use random EMA.
        self.ema_helper.register(self.model)
        if 'ema_helper' in checkpoint:
            saved_ema = checkpoint['ema_helper']
            expected = {n for n, p in self.model.module.named_parameters() if p.requires_grad}
            missing = expected - set(saved_ema)
            if missing and not (legacy and all(n.startswith('tafdc.') for n in missing)):
                raise RuntimeError(f'Missing EMA parameters: {missing}')
            unexpected = set(saved_ema) - set(dict(self.model.module.named_parameters()))
            if unexpected:
                raise RuntimeError(f'Unexpected EMA parameters: {unexpected}')
            for name, value in saved_ema.items():
                if value.shape != dict(self.model.module.named_parameters())[name].shape:
                    raise RuntimeError(f'EMA shape mismatch: {name}')
            self.ema_helper.shadow.update({k: v.to(self.device) for k, v in saved_ema.items()})
        if resume and not legacy:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.start_epoch = checkpoint['epoch']
            self.step = checkpoint['step']
            self.resume_batch = checkpoint.get('batch_in_epoch', 0)
            self.resume_rng = checkpoint.get('rng_state')
            if self.resume_rng is not None:
                self.restore_rng(self.resume_rng)
        elif resume and legacy:
            print('Original checkpoint: initialize weights; start a fresh optimizer and training counters.')
        if ema:
            self.ema_helper.ema(self.model)
        print("=> loaded checkpoint {} step {}".format(load_path, checkpoint.get('step', self.step)))

    @staticmethod
    def restore_rng(state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'].cpu())
        if torch.cuda.is_available() and state['cuda']:
            if len(state['cuda']) != torch.cuda.device_count():
                raise ValueError('Exact RNG resume requires the same number of CUDA devices')
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])

    def checkpoint_state(self, epoch, batch_in_epoch=0):
        return {'format_version': 1, 'tafdc': self.model.module.tafdc.spec,
                'step': self.step, 'epoch': epoch, 'batch_in_epoch': batch_in_epoch,
                'state_dict': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'ema_helper': self.ema_helper.state_dict(), 'params': self.args, 'config': self.config,
                'rng_state': {'python': random.getstate(), 'numpy': np.random.get_state(),
                              'torch': torch.get_rng_state(),
                              'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}

    def train(self, DATASET):
        cudnn.benchmark = True
        os.makedirs(self.config.data.ckpt_dir, exist_ok=True)
        log_path = os.path.join(self.config.data.ckpt_dir, 'train.log')
        train_loader, val_loader = DATASET.get_loaders()

        if os.path.isfile(self.args.resume):
            self.load_ddm_ckpt(self.args.resume, resume=True)
        elif self.args.resume:
            raise FileNotFoundError(self.args.resume)

        for name, param in self.model.named_parameters():
            if "decom" in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            print('epoch: ', epoch)
            data_start = time.time()
            data_time = 0
            for i, (x, y) in enumerate(train_loader):
                if epoch == self.start_epoch and i < self.resume_batch:
                    continue
                if self.resume_rng is not None:
                    self.restore_rng(self.resume_rng)
                    self.resume_rng = None
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                self.model.train()
                self.step += 1

                x = x.to(self.device)

                output = self.model(x)

                noise_loss, scc_loss = self.noise_estimation_loss(output)
                loss = noise_loss + scc_loss

                data_time += time.time() - data_start

                if self.step % 10 == 0:
                    step_log = ("step:{}, noise_loss:{:.5f} scc_loss:{:.5f} time:{:.5f}".
                                format(self.step, noise_loss.item(),
                                       scc_loss.item(), data_time / (i + 1)))
                    print(step_log)
                    with open(log_path, 'a') as log_file:
                        log_file.write(step_log + '\n')

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.ema_helper.update(self.model)
                data_start = time.time()

                if (self.step % self.config.training.validation_freq == 0 and self.step != 0) or \
                        (epoch + 1 == self.config.training.n_epochs and i + 1 == len(train_loader)):
                    self.model.eval()
                    self.sample_validation_patches(val_loader, self.step)
                    self.save_decomposition_images(output, self.step)

                    epoch_done = i + 1 == len(train_loader)
                    checkpoint = self.checkpoint_state(epoch + int(epoch_done),
                                                       0 if epoch_done else i + 1)
                    utils.logging.save_checkpoint(
                        checkpoint,
                        filename=os.path.join(self.config.data.ckpt_dir, 'model_latest'))
                    utils.logging.save_checkpoint(
                        checkpoint,
                        filename=os.path.join(self.config.data.ckpt_dir,
                                              'model_{}iter'.format(self.step)))

    def save_decomposition_images(self, output, step):
        image_folder = os.path.join(self.config.data.ckpt_dir, 'decomposition', str(step))
        utils.logging.save_image(
            output["low_R"][:1].clamp(0, 1),
            os.path.join(image_folder, 'low_R.png'))
        utils.logging.save_image(
            output["low_L"][:1].clamp(0, 1),
            os.path.join(image_folder, 'low_L.png'))

    def noise_estimation_loss(self, output):
        pred_fea, reference_fea = output["pred_fea"], output["reference_fea"]
        noise_output, e = output["noise_output"], output["e"]
        # ==================noise loss==================
        noise_loss = self.l2_loss(noise_output, e)
        # ==================scc loss==================
        scc_loss = 0.001 * self.l1_loss(pred_fea, reference_fea)

        return noise_loss, scc_loss

    def sample_validation_patches(self, val_loader, step):
        image_folder = os.path.join(self.args.image_folder,
                                    self.config.data.type + str(self.config.data.patch_size))
        self.model.eval()

        with torch.no_grad():
            print('Performing validation at step: {}'.format(step))
            for i, (x, y) in enumerate(val_loader):
                b, _, img_h, img_w = x.shape

                img_h_64 = int(64 * np.ceil(img_h / 64.0))
                img_w_64 = int(64 * np.ceil(img_w / 64.0))
                x = F.pad(x, (0, img_w_64 - img_w, 0, img_h_64 - img_h), 'reflect')
                pred_x = self.model(x.to(self.device))["pred_x"][:, :, :img_h, :img_w]
                utils.logging.save_image(pred_x, os.path.join(image_folder, str(step), '{}'.format(y[0])))
