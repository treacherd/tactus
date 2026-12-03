/* miniaudio_impl.c -- miniaudio's implementation, compiled once, as C: the
   capture device for `tactus live` and the decoders for MP3 and FLAC files.
   The header is precession's vendored copy (CMakeLists.txt,
   TACTUS_MINIAUDIO_DIR). Its own warnings are not ours. */
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
