MTV Studio - Windows x64

Extract the entire ZIP, then run MTV-Studio.exe. Keep the _internal folder
beside the executable. Python, FFmpeg and the speech model are included.

Automatic lyric alignment uses a compatible NVIDIA GPU and driver when
available. Otherwise it runs on the CPU, which can be considerably slower.
An NVIDIA CUDA toolkit is not required on the target machine. Video encoding
uses the CPU. The application does not require an internet connection.

Projects and media are not included. Choose your own music, lyrics and images.

Third-party components and license notices are in THIRD-PARTY.
The bundled speech model is by Jonatas Grosman, Apache License 2.0:
https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn
The FFmpeg build and source information are in THIRD-PARTY\FFmpeg.
