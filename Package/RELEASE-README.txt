MTV Studio - Windows x64

Extract the entire ZIP, then run MTV-Studio.exe. Keep the _internal folder
beside the executable. Python, FFmpeg and the speech model are included.

Automatic lyric alignment uses a compatible NVIDIA GPU and driver when
available. Otherwise it runs on the CPU, which can be considerably slower.
An NVIDIA CUDA toolkit is not required on the target machine.
The image motion workshop prefers CUDA for effect rendering when available;
uncheck the NVIDIA GPU option to use the CPU. The active device is shown in
the workshop. WebP encoding still uses the CPU. Motion MP4 export uses NVIDIA
NVENC when CUDA and the FFmpeg NVENC encoder are available, otherwise CPU
encoding is indicated. GPU runtime or encoding errors are reported, not
silently retried on the CPU. MP4 flattens transparency onto black and pads
odd image dimensions to even dimensions. Animated sources retain their
duration; static images produce a four-second clip. Main MTV video encoding
is unchanged (CPU). The application does not require an internet connection.

Projects and media are not included. Choose your own music, lyrics and images.
Tools > Asset Library shows the current project's music, lyrics and images
(including animated WebP and GIF). Add, replace or remove references there;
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
