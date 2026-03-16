"""
WebRTC Client — jetson-utils / GStreamer WebSocket signaling.

Display architecture:
  - asyncio loop   : WebSocket signaling + aiortc RTP decode  (non-blocking)
  - display thread : cv2.imshow + cv2.waitKey                 (dedicated OS thread)
  - queue          : max-size 1, always shows latest frame, drops stale ones

Usage:
    python webrtc_client.py
    python webrtc_client.py --host 192.168.1.123 --port 8554 --path /my_input
    python webrtc_client.py --url ws://192.168.1.123:8554/my_input --record out.mp4
    python webrtc_client.py --url ws://192.168.1.123:8554/my_input --ipv6
"""

import argparse
import asyncio
import json
import logging
import queue
import re
import threading
import time

import cv2
from av import VideoFrame

import websockets
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("webrtc-client")


# ─────────────────────────────────────────────────────────────────────────────
# Display thread
# ─────────────────────────────────────────────────────────────────────────────

class DisplayThread(threading.Thread):
    """
    Dedicated OS thread for cv2.imshow.
    Receives BGR numpy frames via a queue; always shows the latest,
    drops any that pile up so decode latency never accumulates.
    """

    def __init__(self, record_path: str = None, window: str = "WebRTC Stream"):
        super().__init__(name="display", daemon=True)
        self._q           = queue.Queue(maxsize=1)   # drop stale frames
        self._record_path = record_path
        self._window      = window
        self._stop        = threading.Event()
        # stats (written by display thread, read only for annotation)
        self._frame_count = 0
        self._fps         = 0.0
        self._fps_frames  = 0
        self._fps_ts      = time.monotonic()

    def push(self, img):
        """Called from asyncio thread. Non-blocking: drops frame if display is behind."""
        try:
            self._q.put_nowait(img)
        except queue.Full:
            try:
                self._q.get_nowait()   # evict stale frame
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(img)
            except queue.Full:
                pass

    def request_stop(self):
        self._stop.set()

    def run(self):
        writer = None
        cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)

        while not self._stop.is_set():
            try:
                img = self._q.get(timeout=0.1)
            except queue.Empty:
                # Still call waitKey so the window stays responsive
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    self._stop.set()
                continue

            # FPS
            self._frame_count += 1
            self._fps_frames  += 1
            now = time.monotonic()
            if now - self._fps_ts >= 1.0:
                self._fps        = self._fps_frames / (now - self._fps_ts)
                self._fps_frames = 0
                self._fps_ts     = now

            # Annotate
            h, w = img.shape[:2]
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (260, 72), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
            font, scale, color, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 80), 1
            cv2.putText(img, f"FPS:    {self._fps:5.1f}",    (8, 22), font, scale, color, thick)
            cv2.putText(img, f"Res:    {w}x{h}",             (8, 44), font, scale, color, thick)
            cv2.putText(img, f"Frame:  {self._frame_count}", (8, 66), font, scale, color, thick)

            cv2.imshow(self._window, img)

            # Record
            if self._record_path:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(self._record_path, fourcc, 30.0, (w, h))
                    logger.info(f"Recording → {self._record_path}")
                writer.write(img)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                self._stop.set()

        if writer:
            writer.release()
            logger.info(f"Saved → {self._record_path}")
        cv2.destroyAllWindows()

    @property
    def stopped(self):
        return self._stop.is_set()


# ─────────────────────────────────────────────────────────────────────────────
# Async track consumer
# ─────────────────────────────────────────────────────────────────────────────

async def consume_video(track, display: DisplayThread, stop_event: asyncio.Event):
    """Decode frames in the asyncio loop and hand raw BGR arrays to the display thread."""
    try:
        while not display.stopped:
            try:
                frame: VideoFrame = await asyncio.wait_for(track.recv(), timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning("No frame for 10 s — is the stream still running?")
                continue

            # to_ndarray is CPU work but fast (~0.5 ms for 1080p); keep in asyncio thread
            img = frame.to_ndarray(format="bgr24")
            display.push(img)

    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.warning(f"Track ended: {e}")
    finally:
        stop_event.set()


# ─────────────────────────────────────────────────────────────────────────────
# SDP / ICE helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_ipv4_candidate(s: str) -> bool:
    parts = s.split()
    if len(parts) < 6:
        return False
    ip = parts[4]
    return ":" not in ip and not ip.startswith("169.254.")


def _filter_sdp(sdp: str) -> str:
    filtered = []
    for line in sdp.splitlines():
        if line.startswith("a=candidate:"):
            if not _is_ipv4_candidate(line[len("a=candidate:"):]):
                continue
        if line.startswith("a=setup:"):
            line = "a=setup:active"
        filtered.append(line)
    result = "\r\n".join(filtered)
    if "packetization-mode" not in result:
        result = re.sub(
            r"(a=fmtp:(\d+) (?!.*packetization-mode)(.*))",
            r"\1;packetization-mode=1",
            result,
        )
    return result


def _parse_ice(data: dict, ipv4_only: bool):
    s = data.get("candidate", "")
    if not s:
        return None
    if s.startswith("candidate:"):
        s = s[len("candidate:"):]
    if ipv4_only and not _is_ipv4_candidate(s):
        return None
    try:
        cand = candidate_from_sdp(s)
        cand.sdpMid        = data.get("sdpMid")
        cand.sdpMLineIndex = data.get("sdpMLineIndex")
        return cand
    except Exception as e:
        logger.warning(f"ICE parse: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main coroutine
# ─────────────────────────────────────────────────────────────────────────────

async def run(ws_url: str, record: str, timeout: float, allow_ipv6: bool):
    pc             = RTCPeerConnection()
    stop_event     = asyncio.Event()
    consume_task   = None
    display        = DisplayThread(record_path=record)
    display.start()

    @pc.on("track")
    def on_track(track):
        nonlocal consume_task
        logger.info(f"Received {track.kind} track")
        if track.kind == "video":
            consume_task = asyncio.ensure_future(
                consume_video(track, display, stop_event)
            )

    @pc.on("connectionstatechange")
    async def on_state():
        logger.info(f"PeerConnection state: {pc.connectionState}")
        if pc.connectionState in ("failed", "closed", "disconnected"):
            stop_event.set()

    # Also stop when the user presses q in the display window
    async def watch_display():
        while not display.stopped:
            await asyncio.sleep(0.1)
        stop_event.set()

    asyncio.ensure_future(watch_display())

    logger.info(f"Connecting to: {ws_url}")
    try:
        async with websockets.connect(ws_url) as ws:
            logger.info("WebSocket connected — waiting for SDP offer.")

            async def send_msg(msg: dict):
                await ws.send(json.dumps(msg))

            @pc.on("icecandidate")
            async def on_local_ice(candidate):
                if candidate is None:
                    return
                sdp_line = candidate.to_sdp()
                if not allow_ipv6 and not _is_ipv4_candidate(sdp_line):
                    return
                await send_msg({
                    "type": "ice",
                    "data": {
                        "candidate":     "candidate:" + sdp_line,
                        "sdpMid":        candidate.sdpMid,
                        "sdpMLineIndex": candidate.sdpMLineIndex,
                    }
                })

            async def message_loop():
                async for raw in ws:
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    msg_type = msg.get("type")
                    data     = msg.get("data", {})

                    if msg_type == "sdp":
                        sdp_type = data.get("type", "offer")
                        sdp_str  = data.get("sdp", "")
                        if not allow_ipv6:
                            sdp_str = _filter_sdp(sdp_str)
                        logger.info(f"Setting remote description (type={sdp_type})")
                        await pc.setRemoteDescription(
                            RTCSessionDescription(sdp=sdp_str, type=sdp_type)
                        )
                        if sdp_type == "offer":
                            answer = await pc.createAnswer()
                            await pc.setLocalDescription(answer)
                            logger.info("Sending SDP answer")
                            await send_msg({
                                "type": "sdp",
                                "data": {
                                    "type": pc.localDescription.type,
                                    "sdp":  pc.localDescription.sdp,
                                }
                            })

                    elif msg_type == "ice":
                        if data and data.get("candidate"):
                            cand = _parse_ice(data, ipv4_only=not allow_ipv6)
                            if cand:
                                try:
                                    await pc.addIceCandidate(cand)
                                except Exception as e:
                                    logger.warning(f"addIceCandidate: {e}")

            await asyncio.wait_for(
                asyncio.gather(message_loop(), stop_event.wait()),
                timeout=timeout,
            )

    except asyncio.TimeoutError:
        logger.info("Session timeout.")
    except websockets.exceptions.ConnectionClosedError as e:
        logger.warning(f"WebSocket closed: {e}")
    except OSError as e:
        logger.error(f"Connection error: {e}")
    finally:
        display.request_stop()
        if consume_task and not consume_task.done():
            consume_task.cancel()
            try:
                await consume_task
            except asyncio.CancelledError:
                pass
        await pc.close()
        logger.info("Done.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="aiortc WebRTC video client — threaded display",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python webrtc_client.py
  python webrtc_client.py --host 192.168.1.123 --port 8554 --path /my_input
  python webrtc_client.py --url ws://192.168.1.123:8554/my_input --record out.mp4
""",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--url",  default=None)
    group.add_argument("--host", default="localhost")
    parser.add_argument("--port",    type=int,   default=8554)
    parser.add_argument("--path",    default="/my_output")
    parser.add_argument("--record",  default=None, metavar="OUT.mp4")
    parser.add_argument("--timeout", type=float,   default=3600.0)
    parser.add_argument("--ipv6",    action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    ws_url = args.url if args.url else f"ws://{args.host}:{args.port}{args.path}"

    try:
        asyncio.run(run(ws_url, args.record, args.timeout, args.ipv6))
    except KeyboardInterrupt:
        logger.info("Interrupted.")


if __name__ == "__main__":
    main()
