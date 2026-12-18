import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path


def self_test():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import torch
    from PIL import Image
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from image_motion import Motion, export_mp4, export_webp, motion_device, mp4_encoder
    from mtv import align, duration, render, tool
    from studio import Studio

    app = QApplication.instance() or QApplication([])
    window = Studio()
    window.show()
    QTimer.singleShot(100, app.quit)
    app.exec()
    window.close()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        audio, text, image = folder / "audio.wav", folder / "lyrics.txt", folder / "image.png"
        subprocess.run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=2", str(audio)], check=True)
        text.write_text("啊", encoding="utf-8")
        aligned = align(audio, text)
        if not aligned:
            raise RuntimeError("自动对齐没有返回结果")
        Image.new("RGB", (64, 64), "black").save(image)
        video = folder / "video.mp4"
        render(audio, [image], [(0, 1, "歌词")], video, subtitle="副标题")
        if duration(video) <= 0:
            raise RuntimeError("生成的视频无效")
        photo = Image.open(image).convert("RGBA")
        device, _ = motion_device()
        motion = Motion(photo, Image.new("L", photo.size, 255), "星空闪烁", 70, device=device)
        export_webp(motion, folder / "motion.webp")
        encoder, _ = mp4_encoder(device)
        motion_video = folder / "motion.mp4"
        export_mp4(motion, motion_video, encoder=encoder)
        if abs(duration(motion_video) - 4) > 0.05:
            raise RuntimeError("微动 MP4 时长无效")
    return {"ok": True, "cuda_available": torch.cuda.is_available(), "alignment": aligned,
            "motion_device": device, "motion_encoder": encoder}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--release-self-test":
        report = Path(sys.argv[2])
        try:
            result = self_test()
        except Exception:
            report.write_text(json.dumps({"ok": False, "error": traceback.format_exc()},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
            raise
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        from studio import main
        sys.exit(main())
