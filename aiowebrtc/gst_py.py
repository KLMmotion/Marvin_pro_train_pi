import sys
sys.path.append("/usr/lib/python3/dist-packages")

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstWebRTC', '1.0')
gi.require_version('GstSdp', '1.0')
from gi.repository import Gst, GstWebRTC, GstSdp, GLib
import asyncio
import websockets
import json
import threading

WS_URL = "ws://192.168.10.123:8555/quad_tile"

pipeline  = None
webrtcbin = None
glib_loop = None
ws_conn   = None
ws_loop   = asyncio.new_event_loop()

# ── SDP / ICE handlers (run in GLib thread via idle_add) ──────────────────

def handle_server_offer(sdp_text):
    print(f"Setting remote offer:\n{sdp_text[:200]}")
    _, sdpmsg = GstSdp.SDPMessage.new_from_text(sdp_text)
    offer = GstWebRTC.WebRTCSessionDescription.new(
        GstWebRTC.WebRTCSDPType.OFFER, sdpmsg
    )
    promise = Gst.Promise.new_with_change_func(on_remote_desc_set, webrtcbin, None)
    webrtcbin.emit("set-remote-description", offer, promise)
    return False  # remove idle callback

def on_remote_desc_set(promise, webrtcbin, _):
    promise.wait()
    print("Remote description set, creating answer...")
    promise2 = Gst.Promise.new_with_change_func(on_answer_created, webrtcbin, None)
    webrtcbin.emit("create-answer", None, promise2)

def on_answer_created(promise, webrtcbin, _):
    promise.wait()
    reply = promise.get_reply()
    answer = reply.get_value("answer")

    promise2 = Gst.Promise.new()
    webrtcbin.emit("set-local-description", answer, promise2)
    promise2.interrupt()

    sdp = answer.sdp.as_text()
    print(f"Sending answer:\n{sdp[:200]}")
    msg = json.dumps({"type": "sdp", "data": {"type": "answer", "sdp": sdp}})
    asyncio.run_coroutine_threadsafe(ws_conn.send(msg), ws_loop)

def handle_remote_ice(candidate, mlineindex):
    print(f"Remote ICE [{mlineindex}]: {candidate[:80]}")
    webrtcbin.emit("add-ice-candidate", mlineindex, candidate)
    return False

# ── GStreamer signals ─────────────────────────────────────────────────────

def on_ice_candidate(element, mlineindex, candidate):
    """Forward our local ICE candidates to server."""
    print(f"Local ICE [{mlineindex}]: {candidate[:80]}")
    msg = json.dumps({
        "type": "ice",
        "data": {"sdpMLineIndex": mlineindex, "candidate": candidate}
    })
    asyncio.run_coroutine_threadsafe(ws_conn.send(msg), ws_loop)

def on_ice_connection_state(element, pspec):
    state = element.get_property("ice-connection-state")
    print(f"ICE state: {state}")

def on_connection_state(element, pspec):
    state = element.get_property("connection-state")
    print(f"WebRTC connection state: {state}")

def on_pad_added(element, pad):
    caps = pad.get_current_caps()
    print(f"Pad added: {pad.get_name()} caps={caps.to_string() if caps else 'None'}")
    if not caps:
        pad.connect("notify::caps", lambda p, _: link_pad(p))
        return
    link_pad(pad)

def link_pad(pad):
    caps = pad.get_current_caps()
    if not caps:
        pad.connect("notify::caps", lambda p, _: link_pad(p))
        return

    struct = caps.get_structure(0)
    name   = struct.get_name()  # "application/x-rtp"
    media  = struct.get_string("media")       # "video" or "audio"
    enc    = struct.get_string("encoding-name")  # "H264", "VP8", etc.

    print(f"Linking pad: media={media} encoding={enc} caps={name}")

    if media == "video":
        if enc == "H264":
            depay   = Gst.ElementFactory.make("rtph264depay",  None)
            parse   = Gst.ElementFactory.make("h264parse",     None)
            decode  = Gst.ElementFactory.make("avdec_h264",    None)
        elif enc == "VP8":
            depay   = Gst.ElementFactory.make("rtpvp8depay",   None)
            parse   = Gst.ElementFactory.make("identity",      None)  # no parse needed
            decode  = Gst.ElementFactory.make("vp8dec",        None)
        elif enc == "VP9":
            depay   = Gst.ElementFactory.make("rtpvp9depay",   None)
            parse   = Gst.ElementFactory.make("identity",      None)
            decode  = Gst.ElementFactory.make("vp9dec",        None)
        else:
            print(f"Unsupported video encoding: {enc}")
            return

        convert = Gst.ElementFactory.make("videoconvert",  None)
        sink    = Gst.ElementFactory.make("autovideosink", None)
        sink.set_property("sync", False)

        for el in [depay, parse, decode, convert, sink]:
            pipeline.add(el)
            el.sync_state_with_parent()

        ret = pad.link(depay.get_static_pad("sink"))
        if ret != Gst.PadLinkReturn.OK:
            print(f"ERROR: pad link failed: {ret}")
            return
        depay.link(parse)
        parse.link(decode)
        decode.link(convert)
        convert.link(sink)
        print(f"✓ {enc} video pipeline linked!")

    elif media == "audio":
        enc_map = {
            "OPUS":   ("rtpopusdepay",  "opusdec"),
            "PCMU":   ("rtppcmudepay",  "mulawdec"),
            "PCMA":   ("rtppcmadepay",  "alawdec"),
        }
        if enc in enc_map:
            depay_name, dec_name = enc_map[enc]
        else:
            print(f"Unsupported audio encoding: {enc}, trying decodebin")
            depay_name, dec_name = None, None

        convert  = Gst.ElementFactory.make("audioconvert",  None)
        resample = Gst.ElementFactory.make("audioresample",  None)
        asink    = Gst.ElementFactory.make("autoaudiosink",  None)

        if depay_name:
            depay  = Gst.ElementFactory.make(depay_name, None)
            decode = Gst.ElementFactory.make(dec_name,   None)
            for el in [depay, decode, convert, resample, asink]:
                pipeline.add(el)
                el.sync_state_with_parent()
            pad.link(depay.get_static_pad("sink"))
            depay.link(decode)
            decode.link(convert)
        else:
            dec = Gst.ElementFactory.make("decodebin", None)
            for el in [dec, convert, resample, asink]:
                pipeline.add(el)
                el.sync_state_with_parent()
            pad.link(dec.get_static_pad("sink"))
            dec.connect("pad-added", lambda e, p: p.link(convert.get_static_pad("sink")))

        convert.link(resample)
        resample.link(asink)
        print(f"✓ {enc} audio pipeline linked!")

    else:
        print(f"Unknown media type: {media}, skipping.")

# ── WebSocket ─────────────────────────────────────────────────────────────

async def ws_task():
    global ws_conn
    print(f"Connecting to {WS_URL} ...")
    async with websockets.connect(WS_URL) as ws:
        ws_conn = ws
        print("WebSocket connected, waiting for server offer...")

        async for raw in ws:
            print(f"WS ← {raw[:150]}")
            try:
                msg = json.loads(raw)
            except Exception:
                print(f"Non-JSON: {raw}")
                continue

            t    = msg.get("type", "")
            data = msg.get("data", {})

            if t == "sdp":
                sdp_type = data.get("type", "")
                sdp_text = data.get("sdp",  "")
                if sdp_type == "offer":
                    GLib.idle_add(handle_server_offer, sdp_text)
                elif sdp_type == "answer":
                    print("Unexpected answer from server (we expected offer)")

            elif t == "ice":
                candidate = data.get("candidate", "")
                mline     = data.get("sdpMLineIndex", 0)
                GLib.idle_add(handle_remote_ice, candidate, mline)

            else:
                print(f"Unknown message: {msg}")

def start_ws():
    asyncio.set_event_loop(ws_loop)
    ws_loop.run_until_complete(ws_task())

# ── GStreamer bus ─────────────────────────────────────────────────────────

def on_gst_message(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.ERROR:
        err, dbg = message.parse_error()
        print(f"GST ERROR: {err}\n{dbg}")
        loop.quit()
    elif t == Gst.MessageType.EOS:
        print("GST EOS")
        loop.quit()
    elif t == Gst.MessageType.WARNING:
        w, dbg = message.parse_warning()
        print(f"GST WARNING: {w}\n{dbg}")

# ── Main ──────────────────────────────────────────────────────────────────

def main():
    global pipeline, webrtcbin, glib_loop

    Gst.init(None)

    pipeline  = Gst.Pipeline.new("webrtc-recv")
    webrtcbin = Gst.ElementFactory.make("webrtcbin", "recv")
    if not webrtcbin:
        print("ERROR: webrtcbin missing — install gstreamer1.0-plugins-bad")
        return

    # No STUN needed on LAN, but keep it for safety
    webrtcbin.set_property("bundle-policy", GstWebRTC.WebRTCBundlePolicy.MAX_BUNDLE)
    webrtcbin.set_property("stun-server", "stun://stun.l.google.com:19302")
    pipeline.add(webrtcbin)

    webrtcbin.connect("on-ice-candidate",              on_ice_candidate)
    webrtcbin.connect("pad-added",                     on_pad_added)
    webrtcbin.connect("notify::ice-connection-state",  on_ice_connection_state)
    webrtcbin.connect("notify::connection-state",      on_connection_state)
    # NO on-negotiation-needed — server sends offer first

    glib_loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_gst_message, glib_loop)

    ws_thread = threading.Thread(target=start_ws, daemon=True)
    ws_thread.start()

    pipeline.set_state(Gst.State.PLAYING)
    print("Pipeline running, waiting for server offer...")

    try:
        glib_loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)
        print("Done.")

if __name__ == "__main__":
    main()
