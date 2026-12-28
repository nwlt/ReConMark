import os
import torch
import numpy as np
from Crypto.Cipher import ChaCha20
from diffusers.utils.torch_utils import randn_tensor

from watermarks.video_gen_watermark_base import VideoGenWatermarkBase
from tamper_localization.tamper_localization import tamper_localization as hstr_ptb

class ReConMarkWatermark(VideoGenWatermarkBase):
    """Embed, extract, and localize a repeated latent-space watermark."""
    MASTER_KEY = b'ReConMark_Global_MasterKey_2026_0'
    MASTER_NONCE = b'ReCo_Nonc'

    def __init__(
        self,
        video_h,
        video_w,
        video_f,
        latent_c,
        vae_scale_factor_spatial,
        vae_scale_factor_temporal,
        ch_factor,
        hw_factor,
        fr_factor,
        maintained_info_path=None,
        batch_size=1,
        seed=None,
        dtype=torch.bfloat16,
        device='cuda'
    ):
        super().__init__(video_h, video_w, video_f, latent_c,
                         vae_scale_factor_spatial, vae_scale_factor_temporal,
                         ch_factor, hw_factor, fr_factor,
                         maintained_info_path, batch_size, seed, dtype, device)

        self.global_scramble_mask = self._generate_global_mask()

    def _generate_global_mask(self):
        """Generate the deterministic global scrambling mask."""
        total_bits = self.latent_c * self.latent_f * self.latent_h * self.latent_w
        total_bytes = (total_bits + 7) // 8

        cipher = ChaCha20.new(key=self.MASTER_KEY, nonce=self.MASTER_NONCE)
        keystream = cipher.encrypt(bytes([0] * total_bytes))

        keystream_bits = np.unpackbits(np.frombuffer(keystream, dtype=np.uint8))
        keystream_bits = keystream_bits[:total_bits]

        mask = torch.tensor(keystream_bits, dtype=torch.uint8, device=self.device)
        return mask.view(1, self.latent_c, self.latent_f, self.latent_h, self.latent_w)

    def create_watermarked_latents(self, watermark_message):
        """Create latent noise carrying the supplied watermark message."""
        assert list(watermark_message.shape) == self.get_watermark_message_shape()

        repeated = np.tile(
            watermark_message,
            (1, self.ch_factor, self.fr_factor, self.hw_factor, self.hw_factor)
        )
        repeated = torch.as_tensor(repeated, dtype=torch.uint8, device=self.device)
        # (B, latent_c, latent_f, latent_h, latent_w)

        # Scrambling disperses repeated message bits before sign modulation.
        encrypted = repeated ^ self.global_scramble_mask
        polarity = (encrypted.float() * 2 - 1).to(self.dtype)

        latents = randn_tensor(self.get_latent_shape(), device=self.device, dtype=self.dtype)

        watermarked_latents = torch.abs(latents) * polarity

        first_shape = (self.batch_size, self.latent_c, 1, self.latent_h, self.latent_w)
        first_frame = randn_tensor(first_shape, device=self.device, dtype=self.dtype)

        return torch.cat((first_frame, watermarked_latents), dim=2)

    def extract_watermark(self, latent_all):
        """Extract a watermark message from latent video tensors."""
        assert len(latent_all.shape) == 5 and latent_all.shape[0] == self.batch_size

        B = self.batch_size
        w_c, w_f, w_h, w_w = self.watermark_c, self.watermark_f, self.watermark_h, self.watermark_w
        cf, fr, hw = self.ch_factor, self.fr_factor, self.hw_factor

        watermarked = latent_all[:, :, 1:, :, :]  # (B, C, F, H, W)

        # Undo scrambling in the sign domain, then vote over repeated copies.
        mask_polarity = 1.0 - 2.0 * self.global_scramble_mask.to(watermarked.dtype)
        soft_decrypted = watermarked * mask_polarity

        soft_reshaped = soft_decrypted.reshape(B, cf, w_c, fr, w_f, hw, w_h, hw, w_w)
        soft_scores = soft_reshaped.sum(dim=(1, 3, 5, 7))
        # (B, w_c, w_f, w_h, w_w)

        result = (soft_scores > 0).cpu().numpy().astype(np.uint8)

        return result

    def tamper_localization(self, reversed_latents, loc_threshold, hierarchical_level=3,
                            save_path=None):
        """Localize tampering with hierarchical thresholding."""
        from tamper_localization.tamper_localization import tamper_localization as hstr_ptb

        B = self.batch_size
        cf, fr, hw = self.ch_factor, self.fr_factor, self.hw_factor

        m_prime = self.extract_watermark(reversed_latents)  # numpy (B, w_c, w_f, w_h, w_w)

        watermarked = reversed_latents[:, :, 1:, :, :]
        IV = (watermarked > 0).to(torch.uint8)

        repeated = np.tile(
            m_prime,
            (1, cf, fr, hw, hw)
        )
        # (B, C, F, H, W)
        repeated = torch.as_tensor(repeated, dtype=torch.uint8, device=self.device)
        TP_prime = repeated ^ self.global_scramble_mask

        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)
            np.save(os.path.join(save_path, 'IV.npy'), IV.squeeze(0).cpu().numpy())
            np.save(os.path.join(save_path, 'TP_prime.npy'), TP_prime.squeeze(0).cpu().numpy())
            np.save(os.path.join(save_path, 'CMP.npy'),
                    (IV == TP_prime).squeeze(0).cpu().numpy().astype(np.uint8))

        video_mask, loc_info = hstr_ptb(
            IV,
            TP_prime,
            loc_threshold,
            hierarchical_level,
        )

        return video_mask, loc_info

    def soft_tamper_localization(self, reversed_latents, kernel_size=5, sigma=1.5,
                                 save_path=None):
        """Localize tampering from smoothed latent polarity scores."""
        from tamper_localization.tamper_localization import soft_tamper_localization

        B = self.batch_size
        cf, fr, hw = self.ch_factor, self.fr_factor, self.hw_factor

        m_prime = self.extract_watermark(reversed_latents)

        ZT = reversed_latents[:, :, 1:, :, :]

        repeated = np.tile(m_prime, (1, cf, fr, hw, hw))
        repeated = torch.as_tensor(repeated, dtype=torch.uint8, device=self.device)
        TP_prime = repeated ^ self.global_scramble_mask

        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)
            np.save(os.path.join(save_path, 'ZT.npy'), ZT.squeeze(0).cpu().numpy())
            np.save(os.path.join(save_path, 'TP_prime.npy'), TP_prime.squeeze(0).cpu().numpy())
            soft_score = (TP_prime.float() * 2 - 1) * ZT
            np.save(os.path.join(save_path, 'soft_score.npy'),
                    soft_score.mean(dim=1).squeeze(0).cpu().numpy())

        video_mask, loc_info = soft_tamper_localization(
            ZT, TP_prime, kernel_size=kernel_size, sigma=sigma
        )

        return video_mask, loc_info
