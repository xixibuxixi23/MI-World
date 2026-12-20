Adapted from upstream [PERSIST](https://github.com/francelico/PERSIST)
(base revision `1ab2005687af7ab7ce423b5876837485dd953e5a`, MIT license included as
`PERSIST_LICENSE`).

Local imports are namespaced. MI-World adapters and training live outside this package.
The original model parameter names are retained for explicit checkpoint transfer.
Rasterization dependencies are loaded lazily; camera-space depth samples can also
be supplied explicitly for CPU contract tests and offline projection.

MI-World modifications in `dit_pixel.py`: call-local projection reuse, input-sized
camera aspect ratio, dtype-preserving projection, lazy rasterizer import, and
removal of unused cross-raster rotary embedding initialization. Parameters of
the used DiT backbone keep their original names.
`embeddings.py` skips identity NTK rescaling, which otherwise divides by zero
for dimension-two rotary embeddings in small VAE smoke configurations.
