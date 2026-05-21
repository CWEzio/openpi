import dataclasses
import logging
import time
from pathlib import Path

import cv2
from openpi_client import action_chunk_broker
from openpi_client import websocket_client_policy as _websocket_client_policy
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime import subscriber as _subscriber
from openpi_client.runtime.agents import policy_agent as _policy_agent
import tyro

from typing import List, Optional  # noqa: UP035

import einops
from openpi_client import image_tools
from openpi_client.runtime import environment as _environment
from typing_extensions import override

import real_env as _real_env


class AlohaRealEnvironment(_environment.Environment):
    """An environment for an Aloha robot on real hardware."""

    def __init__(
        self,
        reset_position: Optional[List[float]] = None,  # noqa: UP006,UP007
        render_height: int = 224,
        render_width: int = 224,
        prompt: Optional[str] = None,  # noqa: UP007
        single_arm: bool = False,
    ) -> None:
        self._env = _real_env.make_real_env(init_node=True, single_arm=single_arm)
        self._render_height = render_height
        self._render_width = render_width
        self._prompt = prompt

        self._ts = None

    @override
    def reset(self) -> None:
        self._ts = self._env.reset()

    @override
    def is_episode_complete(self) -> bool:
        return False

    @override
    def get_observation(self) -> dict:
        if self._ts is None:
            raise RuntimeError("Timestep is not set. Call reset() first.")

        obs = self._ts.observation
        for k in list(obs["images"].keys()):
            if "_depth" in k:
                del obs["images"][k]

        for cam_name in obs["images"]:
            img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(obs["images"][cam_name], self._render_height, self._render_width)
            )
            obs["images"][cam_name] = einops.rearrange(img, "h w c -> c h w")

        observation = {
            "state": obs["qpos"],
            "images": obs["images"],
        }
        # Add prompt if provided (required for multi-dataset trained models)
        if self._prompt is not None:
            observation["prompt"] = self._prompt
        return observation

    @override
    def apply_action(self, action: dict) -> None:
        self._ts = self._env.step(action["actions"])


class VideoRecorderSubscriber(_subscriber.Subscriber):
    """Subscriber that saves a video for each episode/inference run."""

    def __init__(
        self,
        env: AlohaRealEnvironment,
        output_dir: str,
        camera_name: str = "cam_high",
        fps: int = 30,
    ) -> None:
        self._env = env
        self._camera_name = camera_name
        self._fps = fps
        self._frames: list = []
        self._episode_idx = 0
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _grab_frame(self):
        """Fetch current frame from the underlying real environment."""
        recorder = getattr(self._env._env, "image_recorder", None)
        if recorder is None:
            return None
        frame = getattr(recorder, f"{self._camera_name}_image", None)
        if frame is None:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return frame.copy()

    def on_episode_start(self) -> None:
        self._frames = []
        self._episode_idx += 1
        first_frame = self._grab_frame()
        if first_frame is not None:
            self._frames.append(first_frame)

    def on_step(self, observation: dict, action: dict) -> None:
        frame = self._grab_frame()
        if frame is not None:
            self._frames.append(frame)

    def on_episode_end(self) -> None:
        if not self._frames:
            logging.warning("No frames recorded for episode %d; skipping video write.", self._episode_idx)
            return

        height, width, _ = self._frames[0].shape
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        save_path = self._output_dir / f"episode_{self._episode_idx:03d}_{timestamp}.avi"
        writer = cv2.VideoWriter(
            str(save_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            self._fps,
            (width, height),
        )
        for frame in self._frames:
            writer.write(frame)
        writer.release()
        logging.info("Saved episode video to %s", save_path)
        self._frames = []


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    single_arm: bool = False

    action_horizon: int = 25

    num_episodes: int = 1
    max_episode_steps: int = 2000
    video_output_dir: str = "/home/xuhang/interbotix_ws/output_videos"
    video_fps: int = 30
    video_camera_name: str = "cam_high"
    prompt: Optional[str] = None  # noqa: UP007
    """Prompt/task instruction to send to the policy server. Required for multi-dataset trained models."""


def main(args: Args) -> None:
    ws_client_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
    )
    logging.info(f"Server metadata: {ws_client_policy.get_server_metadata()}")

    metadata = ws_client_policy.get_server_metadata()
    environment = AlohaRealEnvironment(
        reset_position=metadata.get("reset_pose"),
        prompt=args.prompt,
        single_arm=args.single_arm,
    )
    subscribers: list[_subscriber.Subscriber] = [
        VideoRecorderSubscriber(
            env=environment,
            output_dir=args.video_output_dir,
            camera_name=args.video_camera_name,
            fps=args.video_fps,
        )
    ]

    runtime = _runtime.Runtime(
        environment=environment,
        agent=_policy_agent.PolicyAgent(
            policy=action_chunk_broker.ActionChunkBroker(
                policy=ws_client_policy,
                action_horizon=args.action_horizon,
            )
        ),
        subscribers=subscribers,
        max_hz=50,
        num_episodes=args.num_episodes,
        max_episode_steps=args.max_episode_steps,
    )

    runtime.run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)
