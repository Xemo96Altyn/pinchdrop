"""Run with: python -m unittest discover -s tools -p 'test_*.py'."""
import argparse
from collections import deque
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import library_server as server
import scene_progress as progress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.history = patch.dict(progress._TIMINGS, clear=True)
        self.history.start()
        self.addCleanup(self.history.stop)

    def test_estimates_follow_stages_and_learn_completed_times(self):
        output = io.StringIO()
        with patch.object(progress.time, "monotonic", return_value=100) as clock:
            reporter = progress.SceneProgress("one", "First scene")
            self.assertEqual(reporter.stages, list(progress.DEFAULT_STAGES))
            with contextlib.redirect_stdout(output):
                reporter.start()
                clock.return_value = 102
                reporter.stage("Predicting 3D scene")
                clock.return_value = 162
                reporter.stage("Converting splats")
                clock.return_value = 172
                reporter.stage("Building scene")
                clock.return_value = 177
                reporter.stage("Finalizing scene")
                clock.return_value = 179
                reporter.finish(True)
        text = output.getvalue()
        self.assertIn("ETA ~", text)
        for stage, _ in progress.DEFAULT_STAGES:
            self.assertIn(stage, text)
        self.assertIn("[####################] 100% | done", text)
        self.assertIn("elapsed 1m 19s", text)
        next_run = progress.SceneProgress("two", "Next scene")
        self.assertEqual(dict(next_run.stages)["Predicting 3D scene"], 60)
        self.assertFalse(reporter.thread.is_alive())

    def test_fill_occlusions_adds_stage_in_mode_order(self):
        inpaint = progress.SceneProgress("filled", "Filled scene", fill_occlusions=True)
        self.assertEqual(
            inpaint.stages,
            [*progress.DEFAULT_STAGES[:2], ("Filling occlusions", 60.0),
             *progress.DEFAULT_STAGES[2:]],
        )
        extend = progress.SceneProgress("filled", "Filled scene", fill_occlusions=True,
                                        fill_mode="extend")
        self.assertEqual(
            extend.stages,
            [*progress.DEFAULT_STAGES[:3], ("Filling occlusions", 10.0),
             *progress.DEFAULT_STAGES[3:]],
        )
        custom = progress.SceneProgress("custom", "Custom scene", custom=True,
                                        fill_occlusions=True)
        self.assertEqual(custom.stages, list(progress.CUSTOM_STAGES))

    def test_overrun_stays_incomplete_and_failed_timings_are_not_learned(self):
        output = io.StringIO()
        with patch.object(progress.time, "monotonic", return_value=100) as clock:
            reporter = progress.SceneProgress("slow", "Slow\nscene", custom=True)
            with contextlib.redirect_stdout(output):
                reporter.start()
                reporter.stage("Custom pipeline")
                clock.return_value = 500
                reporter._emit()
                reporter.finish(False, "trainer failed")
        text = output.getvalue()
        self.assertIn("ETA unknown (estimate exceeded)", text)
        self.assertIn("FAILED | trainer failed", text)
        self.assertNotIn("100%", text)
        self.assertNotIn("ETA ~0s", text)
        self.assertNotIn("Custom pipeline", progress._TIMINGS)
        self.assertTrue(all("[scene slow | Slow scene]" in line for line in text.splitlines()))
        self.assertFalse(reporter.thread.is_alive())


class WorkerProgressTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        (self.root / "scenes").mkdir()
        (self.root / "uploads").mkdir()
        opts = argparse.Namespace(pipeline="", sharp_dir="", sharp_pythonpath="",
                                  tools_dir=str(Path(__file__).parent), max_splats=100,
                                  reveal_scale=0.86, mirror_x=True,
                                  fill_occlusions=False, fill_mode="inpaint",
                                  fill_inpainter="auto", fill_radius=24)
        for context in (patch.object(server, "LIB", root.name, create=True),
                        patch.object(server, "OPTS", opts, create=True),
                        patch.object(server, "JOBS", {}), patch.object(server, "SCENES", {}),
                        patch.dict(progress._TIMINGS, clear=True),
                        patch.object(progress.SceneProgress, "INTERVAL_SECONDS", 0.01)):
            context.start()
            self.addCleanup(context.stop)

    def add_job(self, sid):
        photo = self.root / "uploads" / (sid + ".jpg")
        photo.write_bytes(b"placeholder photo")
        server.JOBS[sid] = dict(title=sid, photo=str(photo), state="queued", log=[])

    def test_real_custom_subprocesses_have_independent_live_progress(self):
        script = self.root / "generate.py"
        script.write_text("import pathlib, sys, time\ntime.sleep(0.12)\n"
                          "pathlib.Path(sys.argv[1]).write_bytes(b'scene')\n")
        command = [sys.executable, str(script), "{out_pds}"]
        server.OPTS.pipeline = (subprocess.list2cmdline(command) if os.name == "nt"
                                else shlex.join(command))
        server.OPTS.fill_occlusions = True
        for sid in ("first", "second"):
            self.add_job(sid)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            threads = [threading.Thread(target=server.worker, args=(sid,))
                       for sid in server.JOBS]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())
        lines = output.getvalue().splitlines()
        for sid, job in server.JOBS.items():
            self.assertEqual(job["state"], "done")
            self.assertIn(sid, server.SCENES)
            own_lines = [line for line in lines if line.startswith(f"[scene {sid} |")]
            self.assertGreaterEqual(sum("Custom pipeline | ETA" in line for line in own_lines), 2)
            self.assertIn("100% | done", own_lines[-1])
            self.assertNotIn("Filling occlusions", "\n".join(own_lines))
            meta = json.loads((self.root / "scenes" / (sid + ".json")).read_text())
            self.assertEqual(meta["title"], sid)

    def test_default_pipeline_reports_each_stage(self):
        self.add_job("default")
        server.OPTS.sharp_dir = str(self.root)

        def fake_run(cmd, log, **kwargs):
            if cmd[1] == "-c":
                target = self.root / "work/default/out/scene.ply"
            else:
                target = Path(cmd[cmd.index("-o") + 1])
            target.write_bytes(b"placeholder output")
            return 0

        output = io.StringIO()
        with patch.object(server, "run", side_effect=fake_run), contextlib.redirect_stdout(output):
            server.worker("default")
        self.assertEqual(server.JOBS["default"]["state"], "done")
        for stage, _ in progress.DEFAULT_STAGES:
            self.assertIn(stage, output.getvalue())

    def test_fill_occlusions_inpaint_mode_runs_before_convert_and_reports_progress(self):
        self.add_job("inpainted")
        server.OPTS.sharp_dir = str(self.root)
        server.OPTS.fill_occlusions = True
        server.OPTS.fill_mode = "inpaint"
        commands = []

        def fake_run(cmd, log, **kwargs):
            commands.append(cmd)
            on_line = kwargs.get("on_line")
            if cmd[1].endswith("inpaint_scene.py") and on_line is not None:
                on_line("PROGRESS_STAGE: Filling occlusions")
            target = Path(cmd[cmd.index("-o") + 1])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"placeholder output")
            return 0

        output = io.StringIO()
        with patch.object(server, "run", side_effect=fake_run), contextlib.redirect_stdout(output):
            server.worker("inpainted")

        self.assertEqual(server.JOBS["inpainted"]["state"], "done")
        expected_photo = str(self.root / "work/inpainted/in/photo.jpg")
        expected_ply = str(self.root / "work/inpainted/out/photo.ply")
        self.assertEqual(commands[0], [
            sys.executable, str(Path(__file__).parent / "inpaint_scene.py"), expected_photo,
            "-o", expected_ply, "--sharp-dir", str(self.root),
        ])
        self.assertTrue(commands[1][1].endswith("ply_to_splat.py"))
        self.assertTrue(commands[2][1].endswith("pdsbuild.py"))
        self.assertEqual(len(commands), 3)
        progress_text = output.getvalue()
        self.assertLess(progress_text.index("Predicting 3D scene"),
                        progress_text.index("Filling occlusions"))
        self.assertLess(progress_text.index("Filling occlusions"),
                        progress_text.index("Converting splats"))
        self.assertLess(progress_text.index("Converting splats"),
                        progress_text.index("Building scene"))

    def test_fill_occlusions_inpaint_failure_stops_before_convert(self):
        self.add_job("inpaint-failed")
        server.OPTS.sharp_dir = str(self.root)
        server.OPTS.fill_occlusions = True
        server.OPTS.fill_mode = "inpaint"
        commands = []

        def fake_run(cmd, log, **kwargs):
            commands.append(cmd)
            if cmd[1].endswith("inpaint_scene.py"):
                return 1
            self.fail("ply_to_splat must not run when inpainting fails")

        output = io.StringIO()
        with patch.object(server, "run", side_effect=fake_run), contextlib.redirect_stdout(output):
            server.worker("inpaint-failed")

        self.assertEqual(server.JOBS["inpaint-failed"]["state"], "error")
        self.assertEqual(len(commands), 1)
        self.assertTrue(commands[0][1].endswith("inpaint_scene.py"))

    def test_fill_occlusions_extend_mode_runs_before_build_and_reports_progress(self):
        self.add_job("filled")
        server.OPTS.sharp_dir = str(self.root)
        server.OPTS.fill_occlusions = True
        server.OPTS.fill_mode = "extend"
        server.OPTS.fill_radius = 37
        commands = []

        def fake_run(cmd, log, **kwargs):
            commands.append(cmd)
            if cmd[1] == "-c":
                target = self.root / "work/filled/out/scene.ply"
            else:
                target = Path(cmd[cmd.index("-o") + 1])
            target.write_bytes(b"placeholder output")
            return 0

        output = io.StringIO()
        with patch.object(server, "run", side_effect=fake_run), contextlib.redirect_stdout(output):
            server.worker("filled")

        self.assertEqual(server.JOBS["filled"]["state"], "done")
        expected_splat = str(self.root / "work/filled/filled.splat")
        filled_splat = str(self.root / "work/filled/filled.filled.splat")
        self.assertEqual(commands[2], [
            sys.executable, str(Path(__file__).parent / "fill_splats.py"), expected_splat,
            "-o", filled_splat, "--radius", "37",
        ])
        self.assertEqual(commands[3][1:4], [
            str(Path(__file__).parent / "pdsbuild.py"), "build", filled_splat,
        ])
        progress_text = output.getvalue()
        self.assertLess(progress_text.index("Converting splats"),
                        progress_text.index("Filling occlusions"))
        self.assertLess(progress_text.index("Filling occlusions"),
                        progress_text.index("Building scene"))

    def test_fill_occlusions_extend_failure_stops_before_build(self):
        self.add_job("fill-failed")
        server.OPTS.sharp_dir = str(self.root)
        server.OPTS.fill_occlusions = True
        server.OPTS.fill_mode = "extend"
        commands = []

        def fake_run(cmd, log, **kwargs):
            commands.append(cmd)
            if cmd[1] == "-c":
                (self.root / "work/fill-failed/out/scene.ply").write_bytes(b"ply")
                return 0
            if cmd[1].endswith("ply_to_splat.py"):
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"splat")
                return 0
            if cmd[1].endswith("fill_splats.py"):
                return 1
            self.fail("pdsbuild must not run when filling fails")

        output = io.StringIO()
        with patch.object(server, "run", side_effect=fake_run), contextlib.redirect_stdout(output):
            server.worker("fill-failed")

        self.assertEqual(server.JOBS["fill-failed"]["state"], "error")
        self.assertEqual(len(commands), 3)
        self.assertTrue(commands[-1][1].endswith("fill_splats.py"))
        self.assertIn("Filling occlusions", output.getvalue())

    def test_subprocess_failure_and_timeout_finish_with_error(self):
        for result in (subprocess.CompletedProcess(["generator"], 2, "", "bad input"),
                       subprocess.TimeoutExpired(["generator"], 1800)):
            with self.subTest(result=result):
                self.add_job("broken")
                server.OPTS.pipeline = "generator"
                partial = self.root / "scenes/broken.pds"
                partial.write_bytes(b"partial")
                output = io.StringIO()
                kwargs = ({"side_effect": result} if isinstance(result, Exception)
                          else {"return_value": result})
                with patch.object(server.subprocess, "run", **kwargs), contextlib.redirect_stdout(output):
                    server.worker("broken")
                self.assertEqual(server.JOBS["broken"]["state"], "error")
                self.assertIn("FAILED", output.getvalue())
                self.assertNotIn("100%", output.getvalue())
                self.assertFalse(partial.exists())

    def test_finalization_exception_is_not_reported_as_done(self):
        self.add_job("broken")
        output = io.StringIO()
        with patch.object(server, "pipeline", return_value=True), \
                patch.object(server, "refresh", side_effect=OSError("manifest failure")), \
                contextlib.redirect_stdout(output):
            server.worker("broken")
        self.assertEqual(server.JOBS["broken"]["state"], "error")
        self.assertIn("FAILED | exception: manifest failure", output.getvalue())
        self.assertNotIn("100%", output.getvalue())

    def test_reporter_startup_exception_finishes_job_with_error(self):
        self.add_job("broken")
        output = io.StringIO()
        with patch.object(progress.threading.Thread, "start", side_effect=RuntimeError("no thread")), \
                contextlib.redirect_stdout(output):
            server.worker("broken")
        self.assertEqual(server.JOBS["broken"]["state"], "error")
        self.assertIn("finished", server.JOBS["broken"])
        self.assertIn("FAILED | exception: no thread", output.getvalue())

    def test_run_handles_utf8_subprocess_output_with_unicode_blocks(self):
        log = []
        lines = []
        script = "import sys; sys.stdout.buffer.write('100%|██████████| done\\n'.encode('utf-8'))"
        rc = server.run([sys.executable, "-c", script], log, on_line=lines.append)
        self.assertEqual(rc, 0)
        self.assertTrue(any("100%|" in line for line in lines))

    def test_enqueue_job_runs_queued_photos_sequentially_even_after_failure(self):
        for sid in ("first", "second", "third"):
            self.add_job(sid)

        first_entered = threading.Event()
        release_first = threading.Event()
        order = []
        active = 0
        max_active = 0
        count_lock = threading.Lock()

        def fake_pipeline(photo, sid, title, log, reporter):
            nonlocal active, max_active
            with count_lock:
                active += 1
                max_active = max(max_active, active)
                order.append(sid)
            try:
                if sid == "first":
                    first_entered.set()
                    self.assertTrue(release_first.wait(timeout=5))
                return sid != "second"
            finally:
                with count_lock:
                    active -= 1

        with patch.object(server, "JOB_QUEUE", deque()), \
                patch.object(server, "_QUEUE_WORKER", None), \
                patch.object(server, "pipeline", side_effect=fake_pipeline), \
                contextlib.redirect_stdout(io.StringIO()):
            server.enqueue_job("first")
            self.assertTrue(first_entered.wait(timeout=5))
            server.enqueue_job("second")
            server.enqueue_job("third")

            with server.STATE_LOCK:
                self.assertEqual(server.JOBS["first"]["state"], "running")
                self.assertEqual(server.JOBS["second"]["state"], "queued")
                self.assertEqual(server.JOBS["third"]["state"], "queued")

            release_first.set()
            worker_thread = server._QUEUE_WORKER
            self.assertIsNotNone(worker_thread)
            worker_thread.join(timeout=5)
            self.assertFalse(worker_thread.is_alive())

        self.assertEqual(max_active, 1)
        self.assertEqual(order, ["first", "second", "third"])
        self.assertEqual(server.JOBS["first"]["state"], "done")
        self.assertEqual(server.JOBS["second"]["state"], "error")
        self.assertEqual(server.JOBS["third"]["state"], "done")


if __name__ == "__main__":
    unittest.main()
