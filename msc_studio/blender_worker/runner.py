"""Out-of-process Blender 5.x worker runner with real progress streaming and cancellation."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from msc_studio.core.config import detect_blender_executable

logger = logging.getLogger("msc_studio.blender_worker")


class BlenderWorkerRunner:
    """Runs blender_pipeline.py in an isolated background Blender process."""

    def __init__(self, blender_path: Optional[str] = None) -> None:
        self.blender_path = detect_blender_executable(blender_path)
        self.script_path = Path(__file__).resolve().parent / "blender_pipeline.py"

    def run(
        self,
        job_config: Dict[str, Any],
        work_dir: Path,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        timeout_seconds: int = 900,
    ) -> Dict[str, Any]:
        if not self.blender_path:
            raise FileNotFoundError(
                "ไม่พบโปรแกรม Blender 5.x กรุณาติดตั้ง Blender 5.x หรือกำหนดค่า MSC_BLENDER_PATH"
            )

        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        config_json = work_dir / "blender_job.json"
        result_json = work_dir / "blender_result.json"

        payload = dict(job_config)
        payload["result_json"] = str(result_json)
        config_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        cmd = [
            self.blender_path,
            "--background",
            "--factory-startup",
            "--python",
            str(self.script_path),
            "--",
            "--config",
            str(config_json),
        ]
        logger.info("Starting Blender worker: %s", " ".join(cmd))

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        output_lines = []
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line_s = line.rstrip()
                output_lines.append(line_s)

                if cancel_check and cancel_check():
                    proc.terminate()
                    proc.wait(timeout=10)
                    raise InterruptedError("ผู้ใช้ยกเลิกการทำงานของ Blender Worker")

                if line_s.startswith("MSC_PROGRESS:"):
                    parts = line_s.split(":", 2)
                    if len(parts) == 3:
                        try:
                            pct = float(parts[1]) / 100.0
                            msg = parts[2]
                            if progress_cb:
                                progress_cb(pct, msg)
                        except ValueError:
                            pass
                elif line_s.startswith("MSC_ERROR:"):
                    logger.error(line_s)

            retcode = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise TimeoutError(f"Blender Worker ทำงานเกินเวลาที่กำหนด ({timeout_seconds}s)")

        if result_json.is_file():
            result_data = json.loads(result_json.read_text(encoding="utf-8"))
        else:
            tail = "\n".join(output_lines[-20:])
            raise RuntimeError(
                f"Blender Worker จบการทำงาน (code={retcode}) โดยไม่สร้างไฟล์ผลลัพธ์:\n{tail}"
            )

        if not result_data.get("success", False):
            err = result_data.get("error", "Unknown Blender worker error")
            raise RuntimeError(f"Blender Worker ล้มเหลว: {err}")

        return result_data
