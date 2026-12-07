from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
from utils.tmp import decompose_series
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        perturb_seed = getattr(args, 'history_perturb_seed', 2025)
        self._perturb_generator = torch.Generator()
        self._perturb_generator.manual_seed(perturb_seed)
        self.permutation = torch.randperm(args.seq_len, generator=self._perturb_generator)


    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _perturb_enabled(self, flag):
        mode = getattr(self.args, 'history_perturbation', 'none')
        if mode == 'none':
            return False

        split = getattr(self.args, 'history_perturb_split', 'all')
        if split == 'all':
            return True
        if split == 'train':
            return flag == 'train'
        if split == 'eval':
            return flag in ['val', 'test']
        if split == 'test':
            return flag == 'test'
        if split == 'val':
            return flag == 'val'
        return False

    def _take_time_index(self, x, index):
        if index.dim() == 1:
            return x[:, index, :]
        gather_index = index.unsqueeze(-1).expand(-1, -1, x.size(-1))
        return torch.gather(x, dim=1, index=gather_index)

    def _history_index(self, batch_x):
        mode = getattr(self.args, 'history_perturbation', 'none')
        batch_size, seq_len, _ = batch_x.shape

        if mode == 'fixed_shuffle':
            if self.permutation.numel() != seq_len:
                self.permutation = torch.randperm(seq_len, generator=self._perturb_generator)
            return self.permutation.to(batch_x.device)
        if mode == 'sample_shuffle':
            return torch.rand(batch_size, seq_len, generator=self._perturb_generator).argsort(dim=1).to(batch_x.device)
        if mode == 'reverse':
            return torch.arange(seq_len - 1, -1, -1, device=batch_x.device)
        if mode == 'circular_shift':
            shift = getattr(self.args, 'history_perturb_shift', 0)
            if shift == 0:
                shift = seq_len // 2
            return torch.roll(torch.arange(seq_len, device=batch_x.device), shifts=shift)
        if mode == 'block_shuffle':
            block_size = max(1, getattr(self.args, 'history_perturb_block_size', 24))
            blocks = [torch.arange(i, min(i + block_size, seq_len), device=batch_x.device)
                      for i in range(0, seq_len, block_size)]
            order = torch.randperm(len(blocks), generator=self._perturb_generator).tolist()
            return torch.cat([blocks[i] for i in order])
        if mode == 'block_permute':
            block_size = max(1, getattr(self.args, 'history_perturb_block_size', 16))
            blocks = [torch.arange(i, min(i + block_size, seq_len), device=batch_x.device)
                      for i in range(0, seq_len, block_size)]
            order = torch.randperm(len(blocks), generator=self._perturb_generator).tolist()
            return torch.cat([blocks[i] for i in order])
        if mode == 'sample_block_permute':
            block_size = max(1, getattr(self.args, 'history_perturb_block_size', 16))
            blocks = [torch.arange(i, min(i + block_size, seq_len), device=batch_x.device)
                      for i in range(0, seq_len, block_size)]
            rows = []
            for _ in range(batch_size):
                order = torch.randperm(len(blocks), generator=self._perturb_generator).tolist()
                rows.append(torch.cat([blocks[i] for i in order]))
            return torch.stack(rows)
        if mode == 'within_block_shuffle':
            block_size = max(1, getattr(self.args, 'history_perturb_block_size', 16))
            blocks = []
            for i in range(0, seq_len, block_size):
                block = torch.arange(i, min(i + block_size, seq_len), device=batch_x.device)
                order = torch.randperm(block.numel(), generator=self._perturb_generator).to(batch_x.device)
                blocks.append(block[order])
            return torch.cat(blocks)
        if mode == 'sample_within_block_shuffle':
            block_size = max(1, getattr(self.args, 'history_perturb_block_size', 16))
            rows = []
            for _ in range(batch_size):
                blocks = []
                for i in range(0, seq_len, block_size):
                    block = torch.arange(i, min(i + block_size, seq_len), device=batch_x.device)
                    order = torch.randperm(block.numel(), generator=self._perturb_generator).to(batch_x.device)
                    blocks.append(block[order])
                rows.append(torch.cat(blocks))
            return torch.stack(rows)
        if mode == 'sort_asc':
            return torch.argsort(batch_x.mean(dim=-1), dim=1)
        if mode == 'sort_desc':
            return torch.argsort(batch_x.mean(dim=-1), dim=1, descending=True)

        return None

    def _moving_average(self, batch_x):
        kernel_size = max(1, getattr(self.args, 'history_perturb_kernel', 25))
        if kernel_size <= 1:
            return batch_x
        left = (kernel_size - 1) // 2
        right = kernel_size - 1 - left
        x = batch_x.permute(0, 2, 1)
        x = F.pad(x, (left, right), mode='replicate')
        trend = F.avg_pool1d(x, kernel_size=kernel_size, stride=1)
        return trend.permute(0, 2, 1)

    def _periodic_template(self, batch_x):
        period = max(1, getattr(self.args, 'history_perturb_period', 24))
        batch_size, seq_len, channels = batch_x.shape
        template = torch.empty_like(batch_x)
        for phase in range(min(period, seq_len)):
            index = torch.arange(phase, seq_len, period, device=batch_x.device)
            if index.numel() == 0:
                continue
            phase_mean = batch_x[:, index, :].mean(dim=1, keepdim=True)
            template[:, index, :] = phase_mean.expand(batch_size, index.numel(), channels)
        return template

    def _fft_filter(self, batch_x, keep_low=True):
        ratio = getattr(self.args, 'history_perturb_fft_ratio', 0.2)
        ratio = min(max(ratio, 0.0), 1.0)
        freq = torch.fft.rfft(batch_x, dim=1)
        n_bins = freq.size(1)
        cutoff = max(1, min(n_bins, int(round(n_bins * ratio))))
        mask = torch.zeros(n_bins, dtype=torch.bool, device=batch_x.device)
        if keep_low:
            mask[:cutoff] = True
        else:
            mask[cutoff:] = True
        filtered = torch.zeros_like(freq)
        filtered[:, mask, :] = freq[:, mask, :]
        return torch.fft.irfft(filtered, n=batch_x.size(1), dim=1)

    def _randomize_fft(self, batch_x, randomize_phase=True):
        freq = torch.fft.rfft(batch_x, dim=1)
        amplitude = torch.abs(freq)
        phase = torch.angle(freq)

        if randomize_phase:
            random_phase = torch.rand(phase.shape, generator=self._perturb_generator, dtype=batch_x.dtype)
            random_phase = random_phase.to(batch_x.device) * (2 * np.pi) - np.pi
            random_phase[:, 0, :] = phase[:, 0, :]
            if batch_x.size(1) % 2 == 0:
                random_phase[:, -1, :] = phase[:, -1, :]
            real = amplitude * torch.cos(random_phase)
            imag = amplitude * torch.sin(random_phase)
            randomized = torch.complex(real, imag)
            return torch.fft.irfft(randomized, n=batch_x.size(1), dim=1)

        order = torch.rand(batch_x.size(0), amplitude.size(1), batch_x.size(2),
                           generator=self._perturb_generator, dtype=batch_x.dtype)
        order = order.argsort(dim=1).to(batch_x.device)
        shuffled_amplitude = torch.gather(amplitude, dim=1, index=order)
        real = shuffled_amplitude * torch.cos(phase)
        imag = shuffled_amplitude * torch.sin(phase)
        randomized = torch.complex(real, imag)
        return torch.fft.irfft(randomized, n=batch_x.size(1), dim=1)

    def _apply_value_ablation(self, batch_x):
        mode = getattr(self.args, 'history_perturbation', 'none')
        mean = batch_x.mean(dim=1, keepdim=True)

        if mode == 'mean_only':
            return mean.expand_as(batch_x)
        if mode == 'trend_only':
            return self._moving_average(batch_x)
        if mode == 'remove_trend':
            trend = self._moving_average(batch_x)
            return batch_x - trend + mean
        if mode == 'residual_only':
            trend = self._moving_average(batch_x)
            return batch_x - trend
        if mode == 'periodic_template':
            return self._periodic_template(batch_x)
        if mode == 'remove_periodic':
            template = self._periodic_template(batch_x)
            return batch_x - template + mean
        if mode == 'fft_low_pass':
            return self._fft_filter(batch_x, keep_low=True)
        if mode == 'fft_high_pass':
            return self._fft_filter(batch_x, keep_low=False)
        if mode == 'phase_randomize':
            return self._randomize_fft(batch_x, randomize_phase=True)
        if mode == 'amplitude_randomize':
            return self._randomize_fft(batch_x, randomize_phase=False)
        if mode == 'gaussian_noise':
            noise_scale = getattr(self.args, 'history_perturb_noise_std', 0.1)
            stdev = torch.sqrt(torch.var(batch_x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            noise = torch.randn(batch_x.shape, generator=self._perturb_generator, dtype=batch_x.dtype)
            return batch_x + noise.to(batch_x.device) * stdev * noise_scale
        if mode == 'dropout_mean':
            drop_rate = getattr(self.args, 'history_perturb_dropout', 0.1)
            mask = torch.rand(batch_x.shape, generator=self._perturb_generator, dtype=batch_x.dtype)
            mask = mask.to(batch_x.device) < drop_rate
            return torch.where(mask, mean.expand_as(batch_x), batch_x)

        return batch_x

    def _apply_history_perturbation(self, batch_x, batch_x_mark, flag):
        if not self._perturb_enabled(flag):
            return batch_x, batch_x_mark

        index = self._history_index(batch_x)
        if index is None:
            batch_x = self._apply_value_ablation(batch_x)
            return batch_x, batch_x_mark

        target = getattr(self.args, 'history_perturb_target', 'x')
        if target in ['x', 'both']:
            batch_x = self._take_time_index(batch_x, index)
        if target in ['x_mark', 'both'] and batch_x_mark is not None:
            batch_x_mark = self._take_time_index(batch_x_mark, index)
        return batch_x, batch_x_mark

    def _max_batches(self, flag):
        if flag == 'train':
            return getattr(self.args, 'max_train_batches', 0)
        return getattr(self.args, 'max_eval_batches', 0)
 

    def vali(self, vali_data, vali_loader, criterion, flag='val'):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                max_batches = self._max_batches(flag)
                if max_batches and i >= max_batches:
                    break
                #batch_x = batch_x[:, self.permutation, :]
                #batch_x = decompose_series(batch_x,5)[0]
                #batch_x*=2
                batch_x, batch_x_mark = self._apply_history_perturbation(batch_x, batch_x_mark, flag)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = criterion(pred, true)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        max_train_batches = self._max_batches('train')
        train_steps = min(len(train_loader), max_train_batches) if max_train_batches else len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                if max_train_batches and i >= max_train_batches:
                    break
                iter_count += 1
                model_optim.zero_grad()
                #batch_x = batch_x[:, self.permutation, :]
                #batch_x = decompose_series(batch_x,5)[0]
                #batch_x*=2
                batch_x, batch_x_mark = self._apply_history_perturbation(batch_x, batch_x_mark, 'train')
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion, flag='val')
            test_loss = self.vali(test_data, test_loader, criterion, flag='test')

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                max_batches = self._max_batches('test')
                if max_batches and i >= max_batches:
                    break
                #batch_x = batch_x[:, self.permutation, :]
                #batch_x = decompose_series(batch_x,5)[0]
                #batch_x*=2
                batch_x, batch_x_mark = self._apply_history_perturbation(batch_x, batch_x_mark, 'test')
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return
