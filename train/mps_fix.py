"""mps_fix.py -- lets the Mac's GPU (MPS) run 1-D convolutions whose output
is longer than 65,536 values, on macOS 14.

PyTorch's MPS backend refuses those ("Output channels > 65536 not supported
at the MPS device"). The fix (pytorch #140726, in PyTorch 2.6+) needs Apple's
macOS 15.1 or later, and this Mac runs 14.6. Demucs's time branch is made of
such convolutions: 7.8 s of audio is 344,000 samples, and its first layers'
outputs are 86,000 long.

So: split one long convolution into pieces along time, each under the limit,
run them on the GPU, and join them. A convolution only ever looks at a
window of its input, so each piece needs only its own stretch of input plus
the kernel's reach. The result is the same numbers as one big convolution,
to rounding. Transposed convolutions (the decoder's, which upsample) are
joined by overlap-add: each input piece adds its spread-out output into one
buffer.

    import mps_fix; mps_fix.patch()     # once, before running a model

It does nothing on the CPU, or under the limit.
"""

import torch
import torch.nn.functional as F
from torch import nn

LIMIT = 65536
PIECE = 32768          # output values per piece
_orig = {}


def _pad1(p):
    return p[0] if isinstance(p, (tuple, list)) else p


def _conv1d(self, x):
    if x.device.type != "mps" or isinstance(self.padding, str) or self.padding_mode != "zeros":
        return _orig["conv"](self, x)
    s, d, p, k = self.stride[0], self.dilation[0], _pad1(self.padding), self.kernel_size[0]
    span = d * (k - 1) + 1
    n_out = (x.shape[-1] + 2 * p - span) // s + 1
    if n_out <= LIMIT:
        return _orig["conv"](self, x)
    xp = F.pad(x, (p, p))
    pieces = []
    for o0 in range(0, n_out, PIECE):
        o1 = min(n_out, o0 + PIECE)
        pieces.append(F.conv1d(xp[..., o0 * s: (o1 - 1) * s + span], self.weight, self.bias,
                               stride=s, padding=0, dilation=d, groups=self.groups))
    return torch.cat(pieces, dim=-1)


def _conv_tr1d(self, x, output_size=None):
    if x.device.type != "mps" or output_size is not None or self.padding_mode != "zeros":
        return _orig["conv_tr"](self, x, output_size)
    s, d, p, k = self.stride[0], self.dilation[0], _pad1(self.padding), self.kernel_size[0]
    op = _pad1(self.output_padding)
    span = d * (k - 1) + 1
    n_in = x.shape[-1]
    full = (n_in - 1) * s + span                      # the output before padding is cut
    n_out = full - 2 * p + op
    if max(full, n_out) <= LIMIT:
        return _orig["conv_tr"](self, x, output_size)
    step = max(1, (PIECE - span) // s + 1)            # input values per piece
    y = x.new_zeros(x.shape[0], self.out_channels, full + op)
    for i0 in range(0, n_in, step):
        i1 = min(n_in, i0 + step)
        part = F.conv_transpose1d(x[..., i0:i1], self.weight, None, stride=s, padding=0,
                                  output_padding=0, groups=self.groups, dilation=d)
        y[..., i0 * s: i0 * s + part.shape[-1]] += part
    y = y[..., p: p + n_out]
    if self.bias is not None:
        y = y + self.bias[None, :, None]
    return y


def patch() -> None:
    if not _orig:
        _orig["conv"], _orig["conv_tr"] = nn.Conv1d.forward, nn.ConvTranspose1d.forward
        nn.Conv1d.forward, nn.ConvTranspose1d.forward = _conv1d, _conv_tr1d


if __name__ == "__main__":
    # the check: the pieces against one CPU convolution, for shapes like Demucs's
    patch()
    torch.manual_seed(0)
    worst = 0.0
    for cls, kw, n in [(nn.Conv1d, dict(in_channels=2, out_channels=48, kernel_size=8, stride=4, padding=2), 343980),
                       (nn.Conv1d, dict(in_channels=48, out_channels=48, kernel_size=3, padding=2, dilation=2), 85995),
                       (nn.ConvTranspose1d, dict(in_channels=48, out_channels=8, kernel_size=8, stride=4), 85995),
                       (nn.ConvTranspose1d, dict(in_channels=96, out_channels=48, kernel_size=8, stride=4, padding=2), 21499)]:
        m = cls(**kw)
        x = torch.randn(1, kw["in_channels"], n)
        with torch.no_grad():
            ref = m(x)
            got = m.to("mps")(x.to("mps")).cpu()
        err = float((got - ref).abs().max() / ref.abs().max())
        worst = max(worst, err)
        print(f"{cls.__name__:16s} input {n:6d} -> output {ref.shape[-1]:6d}: shapes {'match' if got.shape == ref.shape else 'DIFFER'}, largest difference {err:.1e} of the peak")
    print("OK" if worst < 1e-4 else "FAILED")
