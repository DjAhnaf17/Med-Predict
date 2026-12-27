"use client";
import { useState, useRef, useEffect, useCallback } from "react";
import { Mic, Video, MonitorUp, PhoneOff } from "lucide-react";
type Status = {
  iceServers: RTCIceServer[];
  expires: number;
  call: null | { id: string; sdp?: string };
};
const control =
  "inline-flex items-center justify-center gap-2 rounded-full bg-slate-700 text-white min-h-11 px-4 text-sm font-semibold focus-visible:ring-2";
async function gather(peer: RTCPeerConnection) {
  if (peer.iceGatheringState !== "complete")
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, 6000);
      peer.onicegatheringstatechange = () => {
        if (peer.iceGatheringState === "complete") {
          clearTimeout(timer);
          resolve();
        }
      };
    });
  return peer.localDescription?.sdp;
}
export default function VisitCall({
  visitId,
  doctor,
}: {
  visitId: string;
  doctor: boolean;
}) {
  const [local, setLocal] = useState<MediaStream | null>(null),
    [joined, join] = useState(false);
  const [screenError, warn] = useState("");
  const [label, status] = useState("Camera and microphone off");
  const [muted, mute] = useState(false),
    [hidden, hide] = useState(false),
    [sharing, share] = useState(false);
  const preview = useRef<HTMLVideoElement>(null),
    remote = useRef<HTMLVideoElement>(null);
  const pc = useRef<RTCPeerConnection | null>(null),
    screen = useRef<MediaStream | null>(null);
  const media = useRef<MediaStream | null>(null),
    alive = useRef(false);
  const url = "/api/video?visit=" + encodeURIComponent(visitId);
  const stopTracks = useCallback(() => {
    for (const s of [media.current, screen.current])
      s?.getTracks().forEach((track) => track.stop());
    media.current = null;
    screen.current = null;
  }, []);
  const leave = useCallback(
    (reason: string) => {
      stopTracks();
      setLocal(null);
      join(false);
      share(false);
      status(reason);
    },
    [stopTracks],
  );
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      stopTracks();
    };
  }, [stopTracks]);
  async function prepare() {
    try {
      status("Requesting camera access…");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: true,
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
      });
      if (!alive.current || media.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      media.current = stream;
      setLocal(stream);
      mute(false);
      hide(false);
      if (preview.current) preview.current.srcObject = stream;
      status("Private preview");
    } catch {
      status(
        "Camera or microphone unavailable. Check browser permissions and retry.",
      );
    }
  }
  useEffect(() => {
    if (!joined || !local) return;
    let active = true,
      room = "",
      peer: RTCPeerConnection | undefined,
      timer: number,
      deadline: number;
    const abort = new AbortController();
    async function signal(path: string, body?: object) {
      const res = await fetch(path, {
        cache: "no-store",
        signal: AbortSignal.any([abort.signal, AbortSignal.timeout(10000)]),
        ...(body
          ? {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body),
            }
          : {}),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.error || "Call unavailable.");
      return json;
    }
    async function sync() {
      try {
        const connected = peer?.connectionState === "connected";
        const info: Status = await signal(
          url + (connected ? "&connected=1" : !peer ? "&join=1" : ""),
        );
        if (!active) return;
        if (!peer) {
          if (!doctor && !info.call?.sdp) {
            status("Waiting for the doctor to start…");
            timer = window.setTimeout(sync, 3000);
            return;
          }
          deadline = window.setTimeout(
            () => leave("Visit window ended."),
            Math.max(0, info.expires - Date.now()),
          );
          const connection = new RTCPeerConnection({
            iceServers: info.iceServers,
          });
          pc.current = peer = connection;
          local!.getTracks().forEach((t) => connection.addTrack(t, local!));
          connection.ontrack = (e) => {
            if (active && remote.current)
              remote.current.srcObject = e.streams[0];
          };
          connection.onconnectionstatechange = () => {
            if (!active) return;
            const state = connection.connectionState;
            if (state === "failed")
              leave("Connection failed. Check network access and rejoin.");
            else
              status(
                state === "connected"
                  ? "Connected"
                  : state === "disconnected"
                    ? "Connection interrupted"
                    : "Connecting…",
              );
          };
          status("Connecting…");
          if (doctor) {
            await connection.setLocalDescription(
              await connection.createOffer(),
            );
            const sdp = await gather(connection);
            room = (await signal(url, { action: "start", sdp })).id;
            if (active) status("Waiting for patient…");
          } else {
            const id = info.call!.id;
            await connection.setRemoteDescription({
              type: "offer",
              sdp: info.call!.sdp,
            });
            await connection.setLocalDescription(
              await connection.createAnswer(),
            );
            const sdp = await gather(connection);
            await signal(url, { action: "answer", id, sdp });
            room = id;
          }
        } else if (!info.call || info.call.id !== room) {
          leave("Call ended.");
          return;
        } else if (doctor && !peer.remoteDescription && info.call.sdp)
          await peer.setRemoteDescription({
            type: "answer",
            sdp: info.call.sdp,
          });
        if (active) timer = window.setTimeout(sync, connected ? 8000 : 2000);
      } catch (e) {
        if (active) leave((e as Error).message);
      }
    }
    void sync();
    return () => {
      active = false;
      abort.abort();
      clearTimeout(timer);
      clearTimeout(deadline);
      peer?.close();
      pc.current = null;
      if (room)
        void fetch(url, {
          method: "POST",
          keepalive: true,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "end", id: room }),
        }).catch(() => {});
    };
  }, [local, joined, doctor, url, leave]);
  async function toggleScreen() {
    warn("");
    const sender = pc.current
      ?.getSenders()
      .find((s) => s.track?.kind === "video");
    if (!sender || !local) return;
    const restore = async () => {
      screen.current?.getTracks().forEach((t) => t.stop());
      screen.current = null;
      share(false);
      if (pc.current) await sender.replaceTrack(local.getVideoTracks()[0]);
    };
    try {
      if (screen.current) {
        await restore();
        return;
      }
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: false,
      });
      if (!pc.current || !alive.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      screen.current = stream;
      const track = stream.getVideoTracks()[0];
      track.onended = () => void restore();
      await sender.replaceTrack(track);
      share(true);
    } catch {
      screen.current?.getTracks().forEach((t) => t.stop());
      screen.current = null;
      share(false);
      warn("Screen sharing unavailable.");
    }
  }
  return (
    <section className="min-w-0">
      <div className="relative aspect-video bg-slate-950 rounded-xl overflow-hidden text-white">
        <video
          ref={remote}
          autoPlay
          playsInline
          className="w-full h-full object-contain"
        />
        <video
          ref={preview}
          autoPlay
          playsInline
          muted
          className={
            local && !hidden
              ? joined
                ? "absolute right-3 bottom-3 w-1/4 rounded-lg"
                : "absolute inset-0 w-full h-full object-contain"
              : "hidden"
          }
        />
        {!local && (
          <div className="absolute inset-0 grid place-content-center text-center gap-4">
            <Video size={40} className="mx-auto" />
            <button className={control} onClick={prepare}>
              Preview camera
            </button>
          </div>
        )}
      </div>
      {screenError && <p role="alert">{screenError}</p>}
      <p role="status" className="py-3 font-semibold">
        {label}
      </p>
      {local && (
        <div className="flex flex-wrap gap-2">
          <button
            className={control}
            onClick={() => {
              local.getAudioTracks()[0].enabled = muted;
              mute(!muted);
            }}
          >
            <Mic size={16} />
            {muted ? "Unmute" : "Mute"}
          </button>
          <button
            className={control}
            onClick={() => {
              local.getVideoTracks()[0].enabled = hidden;
              hide(!hidden);
            }}
          >
            <Video size={16} />
            {hidden ? "Camera on" : "Camera off"}
          </button>
          {!joined ? (
            <button
              className={control + " bg-blue-700"}
              onClick={() => join(true)}
            >
              {doctor ? "Start call" : "Join call"}
            </button>
          ) : (
            <button
              className={control}
              onClick={toggleScreen}
              disabled={label !== "Connected" && !sharing}
            >
              <MonitorUp size={16} />
              {sharing ? "Stop sharing" : "Share screen"}
            </button>
          )}
          <button
            className={control + " bg-red-800"}
            onClick={() => {
              if (!joined || confirm("End this call for both participants?"))
                leave("Camera and microphone off");
            }}
          >
            <PhoneOff size={16} />
            {joined ? "End call" : "Stop preview"}
          </button>
        </div>
      )}
      <p className="mt-3 text-xs text-slate-600">
        No recording. Joining connects your browser to the other participant and
        may reveal your network address. Closing this workspace ends the call.
      </p>
    </section>
  );
}
