# third_party

Vendored, so tactus builds offline and what it is built from is pinned in git.

## miniaudio-0.11.21

mackron/miniaudio 0.11.21: `miniaudio.h` and `LICENSE` only, unmodified.
Public domain or MIT-0. Audio in for the `tactus` command: MP3/FLAC files
and a live input device. Its implementation is compiled once, as C
(`src/miniaudio_impl.c`). Without it tactus reads WAV files only.
`https://raw.githubusercontent.com/mackron/miniaudio/0.11.21/miniaudio.h`,
sha256 `6b2029714f8634c4d7c70cc042f45074e0565766113fc064f20cd27c986be9c9`.
