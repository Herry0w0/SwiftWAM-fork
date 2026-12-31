"""Unit and real-GPU loopback tests for ``deploy.galbot_g1`` (SwiftWAM server + zero-torch client)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.galbot_g1.client import DEFAULT_INSTRUCTION, resolve_task_instruction, run_swiftwam_episode
from deploy.galbot_g1.protocol import (
    EXPECTED_COMMAND_FIELDS_35,
    EXPECTED_STATE_FIELDS_46,
    GalbotPolicyClient,
    decode_camera_array,
    receive_message,
    send_message,
    validate_galbot_g1_description,
)
from deploy.galbot_g1.robot import (
    DEFAULT_START_POSE_LEFT_ARM,
    DEFAULT_START_POSE_RIGHT_ARM,
    GalbotG1Config,
    GalbotG1Robot,
    SafetyController,
    SafetyLimitError,
    SensorTimeoutError,
    SensorTimestampChecker,
    URDFTorsoRosSanaFK,
    decode_galbot_rgb,
    pose_to_se3,
    raw_tf_to_torso_ros_sana_9d,
)
from deploy.galbot_g1.server import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RUN_DIR,
    crossfade_overlapping_chunk,
    sanitize_action_chunk,
)


class MockSwiftWAMServer:
    """In-process TCP mock server matching ``deploy.galbot_g1.server`` stride=2 async cadence."""

    def __init__(
        self,
        *,
        n_action_steps: int = 6,
        async_delay_steps: int = 4,
        stride: int = 2,
        fps: float = 30.0,
        next_plan_sleep_s: float = 0.0,
        push_frame_sleep_s: float = 0.0,
        command_offset_rad: float = 0.01,
        chassis_wz: float = 0.25,
        drop_on_push_count: int = 0,
    ) -> None:
        self.n_action_steps = int(n_action_steps)
        self.async_delay_steps = int(async_delay_steps)
        self.stride = int(stride)
        self.fps = float(fps)
        self.next_plan_sleep_s = float(next_plan_sleep_s)
        self.push_frame_sleep_s = float(push_frame_sleep_s)
        self.command_offset_rad = float(command_offset_rad)
        self.chassis_wz = float(chassis_wz)
        self.drop_on_push_count = int(drop_on_push_count)

        self.received_start_arrays: dict[str, np.ndarray] | None = None
        self.decoded_start_images: dict[str, np.ndarray] = {}
        self.received_push_steps: list[int] = []

        self._sock = socket.create_server(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _make_commands(self, state_46d: np.ndarray, n_rows: int) -> np.ndarray:
        cmds = np.zeros((n_rows, 35), dtype=np.float32)
        for i in range(n_rows):
            frac = float(i + 1) / float(max(n_rows, 1))
            cmds[i, 0:7] = state_46d[0:7] + self.command_offset_rad * frac
            cmds[i, 7] = state_46d[7]
            cmds[i, 8:15] = state_46d[8:15] - self.command_offset_rad * frac
            cmds[i, 15] = state_46d[15]
            cmds[i, 16:34] = state_46d[16:34]
            cmds[i, 34] = self.chassis_wz
        return cmds

    def _serve_loop(self) -> None:
        self._sock.settimeout(0.1)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._handle_client(conn)

    def _handle_client(self, conn: socket.socket) -> None:
        runner_step = 0
        generated = 0
        running = 0
        plans: dict[int, tuple[int, np.ndarray]] = {}
        last_state = np.zeros(46, dtype=np.float64)

        while not self._stop.is_set():
            try:
                req, arrays = receive_message(conn)
            except (ConnectionError, OSError):
                return
            method = req["method"]
            if method == "describe":
                desc = {
                    "fps": self.fps,
                    "video_frame_stride": self.stride,
                    "cameras": {"head_left": [384, 480], "left_arm": [192, 256], "right_arm": [192, 256]},
                    "resize": "stretch",
                    "async_delay_steps": self.async_delay_steps,
                    "n_action_steps": self.n_action_steps,
                    "image_encodings": ["raw", "jpeg", "webp"],
                    "push_no_ack": True,
                    "state_fields": EXPECTED_STATE_FIELDS_46,
                    "command_fields": EXPECTED_COMMAND_FIELDS_35,
                    "policy_name": "swiftwam",
                }
                send_message(conn, {"result": desc})
            elif method == "start":
                self.received_start_arrays = {k: v.copy() for k, v in arrays.items()}
                self.decoded_start_images = {
                    cam: decode_camera_array(arrays, cam) for cam in ("head_left", "left_arm", "right_arm")
                }
                last_state = np.asarray(arrays["state"], dtype=np.float64)
                runner_step = 0
                generated = 0
                running = 0
                n_rows = self.n_action_steps + self.async_delay_steps
                cmds = self._make_commands(last_state, n_rows)
                plans = {0: (0, cmds)}
                send_message(conn, {"result": {"chunk": 0, "generate_ms": 18.0}}, {"commands": cmds})
            elif method in ("push_frame", "push_frame_noack"):
                if self.drop_on_push_count > 0 and len(self.received_push_steps) + 1 >= self.drop_on_push_count:
                    return
                if self.push_frame_sleep_s > 0.0:
                    time.sleep(self.push_frame_sleep_s)
                for cam in ("head_left", "left_arm", "right_arm"):
                    decode_camera_array(arrays, cam)
                last_state = np.asarray(arrays["state"], dtype=np.float64)
                runner_step += self.stride
                self.received_push_steps.append(runner_step)
                if runner_step % self.n_action_steps == 0:
                    generated += 1
                    cmds = self._make_commands(last_state, self.n_action_steps)
                    plans[generated] = (generated, cmds)
                if method == "push_frame":
                    send_message(conn, {"result": {}})
            elif method == "next_plan":
                if self.next_plan_sleep_s > 0.0:
                    time.sleep(self.next_plan_sleep_s)
                running += 1
                if running not in plans:
                    send_message(conn, {"error": f"chunk {running} not ready at step {runner_step}"})
                    continue
                chunk_idx, cmds = plans[running]
                send_message(conn, {"result": {"chunk": chunk_idx, "generate_ms": 22.0}}, {"commands": cmds})
            else:
                send_message(conn, {"error": f"unknown method {method}"})


@dataclass
class _MockGripperState:
    width: float
    timestamp_ns: int


class _MockJointCommand:
    def __init__(self) -> None:
        self.position = 0.0
        self.velocity = 0.0
        self.effort = 0.0


def _make_png_bgr(r: int, g: int, b: int, h: int = 384, w: int = 480) -> bytes:
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:, :, 0] = b
    bgr[:, :, 1] = g
    bgr[:, :, 2] = r
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


class MockGalbotBackend:
    def __init__(self, wall_ns_fn=time.time_ns) -> None:
        self._wall_ns = wall_ns_fn
        self.q14 = list(DEFAULT_START_POSE_LEFT_ARM) + list(DEFAULT_START_POSE_RIGHT_ARM)
        self.left_grip_m = 0.10
        self.right_grip_m = 0.10
        self.left_ft = [12.0, -3.0, 45.0, 0.2, -0.1, 0.3]
        self.right_ft = [10.0, 2.0, 42.0, -0.2, 0.1, -0.3]
        self.cam_bytes = {
            "HEAD_LEFT_CAMERA": _make_png_bgr(200, 40, 20, 384, 480),
            "LEFT_ARM_CAMERA": _make_png_bgr(20, 210, 30, 192, 256),
            "RIGHT_ARM_CAMERA": _make_png_bgr(30, 50, 220, 192, 256),
        }
        self.cam_ts_bump = 0
        self.arm_cmds: list[list[float]] = []
        self.base_vels: list[float] = []
        self.stop_base_calls = 0
        self.controllers_started = False

    def init(self, sensor_set=None) -> bool:
        return True

    def start_controller(self, group: str) -> str:
        self.controllers_started = True
        return "ControlStatus.SUCCESS"

    def get_rgb_data(self, sensor: str) -> dict:
        self.cam_ts_bump += 1
        return {
            "header": {"frame_id": sensor, "timestamp_ns": self._wall_ns() + self.cam_ts_bump},
            "format": "rgb8",
            "data": self.cam_bytes[sensor],
        }

    def get_joint_positions(self, groups, names) -> list[float]:
        return list(self.q14)

    def get_gripper_state(self, group) -> _MockGripperState:
        w = self.left_grip_m if "left" in str(group) else self.right_grip_m
        return _MockGripperState(width=w, timestamp_ns=self._wall_ns())

    def get_transform(self, target: str, source: str):
        pose = [0.40, -0.07, 0.25, 0.0, 0.0, 0.0, 1.0] if "left" in source else [-0.30, -0.12, 0.26, 0.0, 0.0, 0.0, 1.0]
        return pose, self._wall_ns()

    def get_force_sensor_data(self, sensor: str) -> dict:
        vals = self.left_ft if "LEFT" in str(sensor) else self.right_ft
        return {
            "timestamp_ns": self._wall_ns(),
            "force": {"x": vals[0], "y": vals[1], "z": vals[2]},
            "torque": {"x": vals[3], "y": vals[4], "z": vals[5]},
        }

    def set_joint_commands(self, cmds, joint_groups=None, joint_names=None, time_from_start_s=0.0):
        if joint_names:
            pos = [c.position for c in cmds]
            self.arm_cmds.append(pos)
            self.q14 = list(pos)
        return "ControlStatus.SUCCESS"

    def set_base_velocity(self, lin, ang, duration_s=0.0):
        assert duration_s == 0.0
        self.base_vels.append(float(ang[2]))
        return "ControlStatus.SUCCESS"

    def stop_base(self):
        self.stop_base_calls += 1
        return "ControlStatus.SUCCESS"

    def stop_trajectory_execution(self):
        return "ControlStatus.SUCCESS"

    def set_gripper_command(self, *args, **kwargs):
        return "ControlStatus.SUCCESS"

    def set_joint_positions(self, *args, **kwargs):
        return "ControlStatus.SUCCESS"

    def request_shutdown(self):
        pass

    def wait_for_shutdown(self):
        pass

    def destroy(self):
        pass


def _make_mock_sdk(backend: MockGalbotBackend):
    sdk = types.SimpleNamespace()
    sdk.GalbotRobot = lambda: backend
    sdk.JointCommand = _MockJointCommand
    sdk.ControlStatus = types.SimpleNamespace(SUCCESS="ControlStatus.SUCCESS")
    sdk.SensorType = types.SimpleNamespace(
        HEAD_LEFT_CAMERA="HEAD_LEFT_CAMERA",
        LEFT_ARM_CAMERA="LEFT_ARM_CAMERA",
        RIGHT_ARM_CAMERA="RIGHT_ARM_CAMERA",
    )
    sdk.G1JointGroup = types.SimpleNamespace(left_gripper="left_gripper", right_gripper="right_gripper")
    sdk.GalbotOneFoxtrotSensor = types.SimpleNamespace(
        LEFT_WRIST_FORCE="LEFT_WRIST_FORCE",
        RIGHT_WRIST_FORCE="RIGHT_WRIST_FORCE",
    )
    return sdk


class TestSwiftWAMDeployUnit(unittest.TestCase):
    def test_default_task_and_crossfade(self):
        tag, inst = resolve_task_instruction(None, None)
        self.assertEqual(tag, "move_packages_apart")
        self.assertEqual(inst, DEFAULT_INSTRUCTION)

        prev = np.zeros((16, 35), dtype=np.float32)
        cur = np.ones((16, 35), dtype=np.float32)
        blended = crossfade_overlapping_chunk(cur, prev, n_action_steps=6, async_delay_steps=4, blend_steps=3)
        # Rows 4, 5, 6 should ramp smoothly from 0 -> 1 via raised cosine [0.1464, 0.5, 0.8536]
        self.assertAlmostEqual(float(blended[4, 0]), 0.1464466, places=4)
        self.assertAlmostEqual(float(blended[5, 0]), 0.5000000, places=4)
        self.assertAlmostEqual(float(blended[6, 0]), 0.8535534, places=4)
        self.assertAlmostEqual(float(blended[7, 0]), 1.0000000, places=4)

    def test_sanitize_action_chunk(self):
        arr = np.zeros((8, 35), dtype=np.float32)
        arr[:, 7] = -0.02
        arr[:, 15] = 0.15
        arr[:, 34] = 1.2
        out = sanitize_action_chunk(arr, max_abs_wz=0.65)
        self.assertTrue(np.all(out[:, 7] == 0.0))
        self.assertTrue(np.all(np.isclose(out[:, 15], 0.10)))
        self.assertTrue(np.all(np.isclose(out[:, 34], 0.65)))
        arr[0, 0] = np.nan
        with self.assertRaises(ValueError):
            sanitize_action_chunk(arr)

    def test_urdf_fk_matches_dataset_state46(self):
        urdf = Path("/mnt/data3/jiangxirui/datasets/views/move_the_packages_apart_sana_46s_35a/meta/robot.urdf")
        st_path = DEFAULT_DATA_ROOT / "meta/states/state46.npy"
        if not (urdf.is_file() and st_path.is_file()):
            self.skipTest("Dataset URDF or state46.npy unavailable")
        fk = URDFTorsoRosSanaFK(urdf)
        st = np.load(st_path, mmap_mode="r")
        for idx in (0, 500, 10000):
            s = np.asarray(st[idx], dtype=np.float64)
            q14 = np.concatenate([s[0:7], s[8:15]])
            eef_fk = fk.compute_dual_arm_18d(q14)
            pos_err_mm = max(
                np.linalg.norm(eef_fk[0:3] - s[16:19]) * 1000.0,
                np.linalg.norm(eef_fk[9:12] - s[25:28]) * 1000.0,
            )
            r6_err = max(np.max(np.abs(eef_fk[3:9] - s[19:25])), np.max(np.abs(eef_fk[12:18] - s[28:34])))
            self.assertLess(pos_err_mm, 1.0, f"FK pos mismatch {pos_err_mm:.3f}mm at frame {idx}")
            self.assertLess(r6_err, 1e-3, f"FK rot6d mismatch {r6_err:.5f} at frame {idx}")

    def test_stride2_async_episode_mock_and_safety(self):
        srv = MockSwiftWAMServer(n_action_steps=6, async_delay_steps=4, stride=2, chassis_wz=0.30)
        backend = MockGalbotBackend()
        sdk = _make_mock_sdk(backend)
        try:
            with GalbotPolicyClient("127.0.0.1", srv.port) as policy:
                warnings = validate_galbot_g1_description(policy.description)
                self.assertEqual(warnings, [])
                cfg = GalbotG1Config(
                    dry_run=False,
                    control_fps=30.0,
                    dispatch_hz=125.0,
                    sdk_init_wait_s=0.0,
                    reset_start_pose=False,
                    confirm_before_motion=False,
                    startup_policy="reject",
                    record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()
                try:
                    res = run_swiftwam_episode(policy, robot, DEFAULT_INSTRUCTION, control_steps=40, paced=True)
                finally:
                    robot.disconnect()
            self.assertIsNone(res["failure"])
            self.assertEqual(res["control_steps"], 40)
            self.assertEqual(srv.received_push_steps, list(range(2, 40, 2)))
            self.assertEqual(backend.base_vels[-1], 0.0)
            self.assertGreaterEqual(backend.stop_base_calls, 1)
            self.assertGreater(len(backend.arm_cmds), 80)
        finally:
            srv.close()

    def test_safety_limits_and_timeout(self):
        s16 = np.zeros(16, dtype=np.float64)
        s16[0:7] = DEFAULT_START_POSE_LEFT_ARM
        s16[7] = 0.10
        s16[8:15] = DEFAULT_START_POSE_RIGHT_ARM
        s16[15] = 0.10
        c = np.zeros(35, dtype=np.float32)
        c[0:7] = s16[0:7]
        c[7] = 0.10
        c[8:15] = s16[8:15]
        c[15] = 0.10
        ctrl = SafetyController(GalbotG1Config(startup_policy="reject", hard_raw_force_limit_n=160.0))
        ctrl.evaluate(c, s16, dry_run=False, raw_force_norm_lr=(130.0, 110.0))  # OK at 130 N
        with self.assertRaises(SafetyLimitError):
            ctrl.evaluate(c, s16, dry_run=False, raw_force_norm_lr=(165.0, 20.0))

        now_ns = [1_700_000_000_000_000_000]
        checker = SensorTimestampChecker(GalbotG1Config(max_ft_age_s=0.25), wall_ns_fn=lambda: now_ns[0])
        with self.assertRaises(SensorTimeoutError):
            checker.check_timestamp("ft:left", now_ns[0] - 300_000_000, 0.25)

    def test_wan_stride4_webp_noack_pipelining(self):
        srv = MockSwiftWAMServer(n_action_steps=8, async_delay_steps=4, stride=4, chassis_wz=0.20)
        backend = MockGalbotBackend()
        sdk = _make_mock_sdk(backend)
        try:
            with GalbotPolicyClient(
                "127.0.0.1", srv.port, image_encoding="webp", jpeg_quality=65, push_no_ack=True
            ) as policy:
                self.assertTrue(policy.push_no_ack)
                self.assertEqual(policy.image_encoding, "webp")
                cfg = GalbotG1Config(
                    dry_run=True, control_fps=30.0, dispatch_hz=30.0, sdk_init_wait_s=0.0,
                    reset_start_pose=False, confirm_before_motion=False, record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()
                try:
                    res = run_swiftwam_episode(policy, robot, DEFAULT_INSTRUCTION, control_steps=48, paced=False)
                    # Synchronize TCP stream before asserting final fire-and-forget no-ACK frame arrival.
                    policy.describe()
                finally:
                    robot.disconnect()
            self.assertIsNone(res["failure"])
            self.assertEqual(res["control_steps"], 48)
            self.assertEqual(srv.received_push_steps, list(range(4, 48, 4)))
            assert srv.received_start_arrays is not None
            self.assertIn("webp/head_left", srv.received_start_arrays)
        finally:
            srv.close()

    def test_sana_client_wire_compatibility(self):
        """Ensure Sana's existing GalbotPolicyClient talks to our SANAROBT mock/server without error."""
        sana_root = Path("/home/jiangxirui/g1/Sana")
        if not sana_root.is_dir():
            self.skipTest("Sana repo not found")
        if str(sana_root) not in sys.path:
            sys.path.insert(0, str(sana_root))
        from sana_robot.deploy.galbot_g1.protocol import GalbotPolicyClient as SanaClient
        from sana_robot.deploy.galbot_g1.protocol import validate_galbot_g1_description as sana_validate

        srv = MockSwiftWAMServer(n_action_steps=6, async_delay_steps=4, stride=2)
        try:
            with SanaClient("127.0.0.1", srv.port) as sc:
                warns = sana_validate(sc.description)
                # Sana expects stride=4 nominally and emits only a non-fatal warning for stride=2
                self.assertTrue(all("video_frame_stride=2" in w for w in warns))
                imgs = {
                    "head_left": np.zeros((384, 480, 3), dtype=np.uint8),
                    "left_arm": np.zeros((192, 256, 3), dtype=np.uint8),
                    "right_arm": np.zeros((192, 256, 3), dtype=np.uint8),
                }
                st = np.zeros(46, dtype=np.float64)
                plan0 = sc.start(DEFAULT_INSTRUCTION, imgs, st)
                self.assertEqual(plan0.commands.shape, (10, 35))
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
