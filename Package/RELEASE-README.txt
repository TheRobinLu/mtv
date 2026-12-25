MTV Studio - Windows x64

Extract the entire ZIP, then run MTV-Studio.exe. Keep the _internal folder
beside the executable. Python, FFmpeg and the speech model are included.

Automatic lyric alignment uses a compatible NVIDIA GPU and driver when
available. Otherwise it runs on the CPU, which can be considerably slower.
An NVIDIA CUDA toolkit is not required on the target machine.
The image motion workshop prefers CUDA for effect rendering when available;
uncheck the NVIDIA GPU option to use the CPU. The active device is shown in
the workshop. It can remain open while the main window is used; wait for its
exports to finish before closing the main window. WebP encoding still uses the CPU.
Motion MP4 export uses NVIDIA NVENC when CUDA effect rendering and the FFmpeg
NVENC encoder are available; otherwise CPU encoding is indicated. GPU runtime
or encoding errors are reported, not silently retried on the CPU. MP4 flattens
transparency onto black and pads
odd image dimensions to even dimensions. Animated WebP and MP4 sources retain their duration; MP4 source audio is ignored.
Static images normally produce a four-second clip. Main MTV video encoding
is unchanged (CPU). The application does not require an internet connection.
Export progress appears in the respective status bar. Some animated-source
encoding stages show an activity indicator instead of a percentage.
Multiple image clips are rendered concurrently when CPU resources allow.
CPU motion MP4 export also computes frames concurrently with a bounded buffer.
Animated-source MP4 export overlaps effect rendering and temporary-frame writes.

The 运镜 effect accepts a static landscape image and crops it to
9:16. Select starting frame A or ending frame B, drag inside its frame to move
it, and drag a corner to resize it while retaining the 9:16 ratio. The
percentage controls adjust horizontal position. Choose one-way A to B or
round-trip A to B and back. Set duration in frames or seconds; at 24 FPS it
ranges from 3 to 4000 frames (default 48), with seconds rounded to the nearest
frame. The duration covers the selected motion. Motion eases in and out at the
endpoints. One-way animation jumps back to A when looped. The output uses the
original image height; smaller frames are enlarged to that output size. This
crop effect runs on the CPU and supports WebP and MP4 export.
Main MTV export shows static images without automatic zoom; animated assets
retain their own animation. Motion settings in older projects are ignored.

Projects and media are not included. Choose your own music, lyrics and images.
File-open dialogs share the last selected folder, including after restart.
If that folder is unavailable, the dialog uses its usual starting location.
Tools > Asset Library shows the current project's music, lyrics, images
(including animated WebP and GIF), and MP4 videos. MP4 assets loop for their
assigned timeline interval; their audio is ignored in favor of project music.
The motion workshop also accepts MP4 video as an effect source.
Add, replace or remove references there;
save the project to keep changes. Replacing an image updates its timeline
references; removing one clears them. Music and lyric changes retain the lyric
timeline, which may need adjustment. Source files are never modified or deleted.
Missing files can be replaced. Existing import buttons still work.

Tools > Audio Editor opens an MP3, selects the start and end in seconds,
previews the selected range, and saves it as a new MP3. Trimming re-encodes
the selection at high quality for accurate cuts; the source is not overwritten.
Click the exported file link to open it with the Windows default application.

Third-party components and license notices are in THIRD-PARTY.
The bundled speech model is by Jonatas Grosman, Apache License 2.0:
https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn
The FFmpeg build and source information are in THIRD-PARTY\FFmpeg.
