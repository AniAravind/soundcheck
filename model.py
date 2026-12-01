"""U-Net mask model for music source separation.

Input : mixture magnitude spectrogram, shape (batch, 1, freq, time)
Output: one sigmoid mask per stem,   shape (batch, num_stems, freq, time)

Estimated stem magnitude = mask * mixture magnitude.  Audio is then
rebuilt with the mixture phase (see separate.py / inverse_stft.py).

This completes the fragment that was in pytorch.py: enc1/enc2 with
3x3 convolutions, a transposed-convolution decoder, a 1x1 final layer
and `mask = torch.sigmoid(x)` are all here, extended with a third
encoder level, pooling, skip connections and a mask per stem.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _match(x, ref):
    """Resize x to ref's spatial size.

    STFT with n_fft=2048 has 1025 frequency bins, which pooling halves
    unevenly (1025 -> 512 -> 256), so an upsampled decoder map can be
    one bin short of its skip connection. Pad/crop to fit.
    """
    if x.shape[2:] == ref.shape[2:]:
        return x
    return F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)

STEMS = ("vocals", "drums", "bass", "other")


def _block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class StemSeparatorUNet(nn.Module):
    def __init__(self, num_stems: int = 4, base: int = 16):
        super().__init__()
        self.num_stems = num_stems
        # Encoder (enc1/enc2 are the layers from the original fragment)
        self.enc1 = _block(1, base)            # 16
        self.enc2 = _block(base, base * 2)     # 32
        self.enc3 = _block(base * 2, base * 4) # 64
        self.pool = nn.MaxPool2d(2)
        # Decoder
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = _block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = _block(base * 2, base)
        # Final 1x1 conv: one mask channel per stem
        self.final = nn.Conv2d(base, num_stems, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)              # (B,16,F,T)
        e2 = self.enc2(self.pool(e1))  # (B,32,F/2,T/2)
        e3 = self.enc3(self.pool(e2))  # (B,64,F/4,T/4)
        d2 = self.dec2(torch.cat([_match(self.up2(e3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([_match(self.up1(d2), e1), e1], dim=1))
        mask = torch.sigmoid(self.final(d1))
        return mask

    def separate_magnitudes(self, mixture_mag):
        """mixture_mag: (B,1,F,T) -> estimated stem mags (B,num_stems,F,T)."""
        masks = self.forward(mixture_mag)
        return masks * mixture_mag


if __name__ == "__main__":  # smoke test: python model.py
    m = StemSeparatorUNet()
    x = torch.randn(2, 1, 1025, 256)
    y = m(x)
    assert y.shape == (2, 4, 1025, 256), y.shape
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
    print("OK", sum(p.numel() for p in m.parameters()), "params, mask shape", tuple(y.shape))
