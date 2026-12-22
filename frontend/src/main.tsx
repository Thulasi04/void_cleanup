import { useState, useEffect, useRef, type PointerEvent } from "react";
import { createRoot } from "react-dom/client";
import { create } from "zustand";
import {
  CirclePlus,
  CircleMinus,
  Brush,
  Eraser,
  Hand,
  Trash2,
  Eye,
  EyeOff,
  Upload,
  Download,
  Layers,
  Play,
  Pause,
  StepBack,
  StepForward,
  ScanLine,
  Plus,
  Minus,
  RotateCcw,
  Film,
  Aperture,
} from "lucide-react";
import { request, job } from "./api";
import "./style.css";

type Point = [number, number];
type Clip = {
  video_id: string;
  width: number;
  height: number;
  frames: number;
  fps: number;
  duration: number;
  name: string;
};
type Track = {
  id: number;
  color: string;
  visible: boolean;
  effect: boolean;
  confirmed: boolean;
  edited: boolean;
  masks: Record<number, string>;
  points: Record<number, { positive: Point[]; negative: Point[] }>;
  thumb?: string;
};
const colors = [
  "#58d4ff",
  "#ff9c63",
  "#b995ff",
  "#8cecb3",
  "#ff7196",
  "#f8df74",
];
const make = (id: number): Track => ({
  id,
  color: colors[(id - 1) % colors.length],
  visible: true,
  effect: false,
  confirmed: false,
  edited: false,
  masks: {},
  points: {},
});
const useStudio = create<{
  tracks: Track[];
  id: number;
  set: (tracks: Track[], id: number) => void;
}>((set) => ({
  tracks: [make(1)],
  id: 1,
  set: (tracks, id) => set({ tracks, id }),
}));
const tools = [CirclePlus, CircleMinus, Brush, Eraser, Hand];
const labels = ["Include", "Exclude", "Brush", "Erase", "Pan"];
function surface(w: number, h: number) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return canvas.getContext("2d")!;
}
function App() {
  const { tracks, id, set } = useStudio(),
    active = tracks.find((t) => t.id === id)!;
  const [clip, C] = useState<Clip>(),
    [sys, S] = useState<any>({}),
    [frame, F] = useState(0),
    [playing, P] = useState(false);
  const [tool, T] = useState(0),
    [opacity, O] = useState(0.48),
    [radius, R] = useState(18),
    [zoom, Z] = useState(1),
    [pan, A] = useState([0, 0]),
    [scale, L] = useState(1);
  const [busy, B] = useState(false),
    [message, M] = useState("Ready"),
    [result, U] = useState(""),
    [mode, V] = useState(0);
  const [bg, G] = useState(""),
    [matte, showMatte] = useState(false);
  const video = useRef<HTMLVideoElement>(null),
    clean = useRef<HTMLVideoElement>(null),
    overlay = useRef<HTMLCanvasElement>(null),
    file = useRef<HTMLInputElement>(null);
  const counter = useRef(1),
    layers = useRef(new Map<number, CanvasRenderingContext2D>()),
    drag = useRef<number[]>([]);
  const n = clip?.frames || 1,
    w = clip?.width || 1,
    h = clip?.height || 1,
    fps = clip?.fps || 24,
    s = clip?.video_id;
  const data = { video_id: s, frame, object_id: id };

  const gpu = sys.cuda && sys.total >= 39 && sys.weights;
  useEffect(() => {
    request("system")
      .then(S)
      .catch(() => M("Backend unavailable"));
  }, []);
  function invalidate() {
    showMatte(false);
    U("");
    V(0);
  }
  function patch(values: Partial<Track>, dirty = true) {
    if (dirty) invalidate();
    set(
      tracks.map((t) => (t.id === id ? { ...t, ...values } : t)),
      id,
    );
  }
  function remove(target?: number) {
    invalidate();
    const rest = tracks.filter((t) => target && t.id !== target);
    if (!rest.length) rest.push(make(++counter.current));
    set(rest, rest[0].id);
  }
  async function run(task: () => Promise<void>, label: string) {
    video.current?.pause();
    B(true);
    M(label);
    try {
      await task();
      M("Complete");
    } catch (e) {
      M(String(e));
    } finally {
      B(false);
    }
  }
  function upload(f?: File) {
    if (!f) return;
    run(async () => {
      const body = new FormData();
      body.append("file", f);
      const info = await request("video/upload", body);
      C({ ...info, name: f.name });
      counter.current = 1;
      set([make(1)], 1);
      F(0);
      G("");
      invalidate();
      Z(1);
      A([0, 0]);
      L(1);
    }, "Importing and extracting frames…");
  }
  function seek(i: number) {
    if (!video.current) return;
    i = Math.max(0, Math.min(n - 1, i));
    video.current.pause();
    F(i);
    video.current.currentTime = (i + 0.05) / fps;
    if (clean.current) clean.current.currentTime = (i + 0.05) / fps;
  }
  useEffect(() => {
    let token = 0;
    function tick() {
      const v = video.current,
        c = clean.current;
      if (!v) return;
      F(Math.min(n - 1, Math.floor(v.currentTime * fps)));
      if (c && Math.abs(c.currentTime - v.currentTime) > 0.5 / fps)
        c.currentTime = v.currentTime;
      token = requestAnimationFrame(tick);
    }
    if (playing) tick();
    return () => cancelAnimationFrame(token);
  }, [playing, n, fps]);
  function draw() {
    const ctx = overlay.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    if (matte) {
      const mask = layers.current.get(id);
      if (mask) ctx.drawImage(mask.canvas, 0, 0);
      return;
    }
    for (const t of tracks) {
      const layer = layers.current.get(t.id);
      if (!layer || !t.visible) continue;
      const color = surface(w, h);
      color.fillStyle = t.color;
      color.fillRect(0, 0, w, h);
      color.globalCompositeOperation = "multiply";
      color.drawImage(layer.canvas, 0, 0);
      const pix = color.getImageData(0, 0, w, h);
      for (let i = 0; i < pix.data.length; i += 4)
        if (!pix.data[i]) pix.data[i + 3] = 0;
      color.putImageData(pix, 0, 0);
      ctx.drawImage(color.canvas, 0, 0);
    }
  }
  useEffect(() => {
    const map = new Map<number, CanvasRenderingContext2D>();
    layers.current = map;
    draw();
    for (const t of tracks) {
      const ctx = surface(w, h);
      ctx.fillRect(0, 0, w, h);
      if (!t.masks[frame]) {
        map.set(t.id, ctx);
        continue;
      }
      const img = new Image();
      img.onload = () => {
        if (layers.current === map) {
          ctx.drawImage(img, 0, 0);
          map.set(t.id, ctx);
          draw();
        }
      };
      img.onerror = () => M("Mask unavailable");
      img.src = t.masks[frame];
    }
  }, [tracks, frame, clip, matte, id]);
  function point(e: PointerEvent): Point {
    const b = e.currentTarget.getBoundingClientRect();
    return [
      Math.max(
        0,
        Math.min(w - 1, Math.floor(((e.clientX - b.left) * w) / b.width)),
      ),
      Math.max(
        0,
        Math.min(h - 1, Math.floor(((e.clientY - b.top) * h) / b.height)),
      ),
    ];
  }
  function edit(body: object, changes: Partial<Track>) {
    run(async () => {
      const response = await request(
        "segmentation/" + ("mask" in body ? "update-mask" : "select"),
        { ...data, ...body },
      );
      const [x, y, bw, bh] = response.bbox;
      const thumb = surface(64, 48);
      thumb.drawImage(video.current!, x, y, bw || w, bh || h, 0, 0, 64, 48);
      patch({
        ...changes,
        masks: response.masks,
        thumb: thumb.canvas.toDataURL(),
        confirmed: false,
        edited: !!active.masks[frame] || active.edited,
      });
    }, "Updating mask…");
  }
  function down(e: PointerEvent) {
    if (busy || playing || !clip || (!active.visible && tool !== 4)) return;
    const p = point(e);
    if (tool < 2) {
      const points = {
        ...(active.points[frame] || { positive: [], negative: [] }),
      };
      const key = tool ? "negative" : "positive";
      points[key] = [...points[key], p];
      edit(points, { points: { ...active.points, [frame]: points } });
    } else {
      if (!layers.current.has(id)) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = tool === 4 ? [e.clientX - pan[0], e.clientY - pan[1]] : p;
      move(e);
    }
  }
  function move(e: PointerEvent) {
    const [a, b] = drag.current;
    if (a === undefined) return;
    if (tool === 4) {
      A([e.clientX - a, e.clientY - b]);
      return;
    }
    const ctx = layers.current.get(id)!;
    const [x, y] = point(e);
    ctx.strokeStyle = tool === 2 ? "white" : "black";
    ctx.lineCap = "round";
    ctx.lineWidth = 2 * radius;
    ctx.beginPath();
    ctx.moveTo(a, b);
    ctx.lineTo(x + 0.01, y);
    ctx.stroke();
    drag.current = [x, y];
    draw();
  }
  function up() {
    if (drag.current.length && tool !== 4) {
      const points = { ...active.points };
      delete points[frame];
      edit(
        { mask: layers.current.get(id)!.canvas.toDataURL() },
        { points, edited: true },
      );
    }
    drag.current = [];
  }
  async function propagate() {
    const res = await job("segmentation/propagate", data, M);
    if (Object.keys(res.masks).length !== n)
      throw Error("Tracking returned an incomplete mask sequence");
    patch({ masks: res.masks, confirmed: true, visible: true });
    O(opacity || 0.48);
    const included = tracks.filter((t) => t.id === id || t.confirmed);
    const objects = included.filter((t) => !t.effect).map((t) => t.id);
    if (gpu && bg.trim() && objects.length) {
      const info = await job(
        "cleanup/prepare",
        {
          ...data,
          objects,
          effects: included.filter((t) => t.effect).map((t) => t.id),
          background: bg,
          auto: false,
        },
        M,
      );
      const output = await job(
        "cleanup/process",
        { ...data, prepared: info.prepared },
        M,
      );
      U(output.url);
      V(2);
    }
    seek(0);
    if (video.current) {
      try {
        await video.current.play();
      } catch {
        /* Browser requires a manual play gesture. */
      }
    }
  }
  const play = () => (playing ? video.current?.pause() : video.current?.play());
  const range = (
    v: number,
    min: number,
    max: number,
    change: (i: number) => void,
    step = 1,
  ) => (
    <input
      type="range"
      {...{ min, max, step }}
      value={v}
      onChange={(e) => change(+e.target.value)}
    />
  );
  const transform =
    "translate(" + pan[0] + "px," + pan[1] + "px) scale(" + zoom + ")";
  const style = {
    width: "min(100cqw, " + (100 * w) / h + "cqh)",
    aspectRatio: w + "/" + h,
    transform,
  };
  const pick = (
    <button
      className="primary"
      disabled={busy}
      onClick={() => file.current?.click()}
    >
      <Upload /> Import footage
    </button>
  );
  return (
    <>
      <header>
        <Aperture className="brand" />
        <strong>VOID</strong>
        <span className="muted">/</span> Cleanup Studio <i />
        {clip?.name}
        <i />
        {clip && pick}
        <a
          className={
            !tracks.some((t) => Object.keys(t.masks).length) ? "disabled" : ""
          }
          href={
            "/api/video/export/" +
            s +
            "?tracks=" +
            tracks.map((t) => t.id).join(",")
          }
        >
          <Layers />
          Masks
        </a>
        <a
          className={result ? "primary" : "disabled"}
          download="clean.mp4"
          href={result}
        >
          <Download />
          Export MP4
        </a>
      </header>
      <input
        ref={file}
        hidden
        type="file"
        accept=".mp4,.mov,.avi,.mkv"
        onChange={(e) => {
          upload(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      <fieldset disabled={busy}>
        <main>
          <nav>
            {tools.map((Icon, i) => (
              <button
                key={i}
                className={i === tool ? "on" : ""}
                onClick={() => T(i)}
              >
                <Icon />
                {labels[i]}
              </button>
            ))}
            <button onClick={() => remove()}>
              <RotateCcw />
              Reset all
            </button>
          </nav>
          <section>
            <div className="bar">
              {["Original", "Cleaned", "Compare"].map((name, i) => (
                <button
                  key={name}
                  disabled={i > 0 && !result}
                  className={mode === i ? "on" : ""}
                  onClick={() => V(i)}
                >
                  {name}
                </button>
              ))}
              <i />
              <button onClick={() => Z(Math.max(0.25, zoom - 0.25))}>
                <Minus />
              </button>
              <button
                onClick={() => {
                  Z(1);
                  A([0, 0]);
                }}
              >
                {zoom === 1 ? "Fit" : zoom + "×"}
              </button>
              <button onClick={() => Z(zoom + 0.25)}>
                <Plus />
              </button>
            </div>
            <div
              className="viewer"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                if (!busy) upload(e.dataTransfer.files[0]);
              }}
            >
              {!clip ? (
                <div className="empty">
                  <Film />
                  <h2>Import footage to begin</h2>
                  <p>Drop MP4, MOV, AVI or MKV here</p>
                  {pick}
                </div>
              ) : (
                <>
                  <div
                    className="pane"
                    style={{ display: mode === 1 ? "none" : "" }}
                  >
                    <div style={style}>
                      <video
                        ref={video}
                        src={"/api/video/preview/" + s}
                        onPlay={() => {
                          P(true);
                          clean.current?.play();
                        }}
                        onPause={() => {
                          P(false);
                          clean.current?.pause();
                        }}
                      />
                      <canvas
                        ref={overlay}
                        width={w}
                        height={h}
                        style={{
                          opacity: mode === 0 ? (matte ? 1 : opacity) : 0,
                          cursor: tool === 4 ? "grab" : "crosshair",
                        }}
                        onPointerDown={down}
                        onPointerMove={move}
                        onPointerUp={up}
                        onPointerCancel={up}
                      />
                    </div>
                  </div>
                  {result && (
                    <div
                      className="pane"
                      style={{ display: mode === 0 ? "none" : "" }}
                    >
                      <div style={style}>
                        <video
                          muted
                          ref={clean}
                          src={result}
                          onLoadedMetadata={() => {
                            clean.current!.currentTime =
                              video.current!.currentTime;
                          }}
                        />
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
            <div className="bar muted">
              {clip
                ? w +
                  " × " +
                  h +
                  "   ·   " +
                  fps.toFixed(3) +
                  " fps   ·   " +
                  clip.duration.toFixed(2) +
                  " s"
                : "No clip"}
              <i />
              {busy ? "Working…" : labels[tool]} · {frame + 1} / {n}
            </div>
          </section>
          <aside>
            <div className="bar">
              <b>OBJECTS</b>
              <i />
              <button
                onClick={() => {
                  const t = make(++counter.current);
                  set([...tracks, t], t.id);
                }}
              >
                <Plus /> Add
              </button>
            </div>
            {tracks.map((t) => (
              <div
                key={t.id}
                className={"track " + (id === t.id ? "chosen" : "")}
                onClick={() => set(tracks, t.id)}
              >
                <div
                  className="thumb"
                  style={{
                    borderColor: t.color,
                    backgroundImage: t.thumb ? "url(" + t.thumb + ")" : "",
                  }}
                />
                <div>
                  Object {t.id} {t.effect ? "· FX" : ""}
                  <small>
                    {t.confirmed
                      ? "Confirmed"
                      : Object.keys(t.masks).length + " frames"}
                    {t.edited ? " · corrected" : ""}
                  </small>
                </div>
                <i />
                <button
                  title="Visibility"
                  onClick={(e) => {
                    e.stopPropagation();
                    set(
                      tracks.map((q) =>
                        q === t ? { ...t, visible: !t.visible } : q,
                      ),
                      id,
                    );
                  }}
                >
                  {t.visible ? <Eye /> : <EyeOff />}
                </button>
                <button
                  title="Delete"
                  onClick={(e) => {
                    e.stopPropagation();
                    remove(t.id);
                  }}
                >
                  <Trash2 />
                </button>
              </div>
            ))}
            <article>
              <b>MASK PROPERTIES</b>
              <label>
                Opacity {range(opacity, 0, 1, O, 0.01)}
                {Math.round(opacity * 100)}%
              </label>
              <label>
                Brush {range(radius, 1, 150, R)}
                {radius}px
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={active.effect}
                  onChange={() => patch({ effect: !active.effect })}
                />
                Affected region · shadow / reflection
              </label>
              {gpu && (
                <textarea
                  value={bg}
                  onChange={(e) => {
                    G(e.target.value);
                    invalidate();
                  }}
                  placeholder="Optional clean scene description for VOID removal"
                />
              )}
              <button
                className="primary wide"
                disabled={!Object.keys(active.masks).length}
                onClick={() => run(propagate, "Tracking…")}
              >
                <ScanLine /> Confirm & propagate
              </button>
              {gpu && (
                <label>
                  <input
                    type="checkbox"
                    disabled={!Object.keys(active.masks).length}
                    checked={active.confirmed}
                    onChange={() => patch({ confirmed: !active.confirmed })}
                  />
                  Include in cleanup
                </label>
              )}
            </article>
            {active.confirmed && Object.keys(active.masks).length === n && (
              <article>
                <b>{result ? "CLEANUP RESULT" : "MASK RESULT"}</b>
                <p>
                  Object {id} · {n} frames tracked
                </p>
                <button
                  className="wide"
                  onClick={() => {
                    V(0);
                    showMatte(!matte);
                  }}
                >
                  {matte ? "Show color overlay" : "View black and white mask"}
                </button>
                <a
                  className="wide"
                  href={"/api/video/export/" + s + "?tracks=" + id}
                >
                  <Download />
                  Download mask sequence
                </a>
                {!gpu && (
                  <p>
                    Object removal requires{" "}
                    {sys.cuda && sys.total >= 39
                      ? "VOID and CogVideoX weights"
                      : "a CUDA GPU with 40 GB VRAM"}
                    .
                  </p>
                )}
              </article>
            )}
          </aside>
        </main>
        <footer>
          <div className="bar">
            <b>TIMELINE</b>
            <i />
            <button onClick={() => seek(frame - 1)}>
              <StepBack />
            </button>
            <button onClick={play}>{playing ? <Pause /> : <Play />}</button>
            <button onClick={() => seek(frame + 1)}>
              <StepForward />
            </button>
            <code>
              {String(frame + 1).padStart(5, "0")} / {n}
            </code>
            <i />
            Zoom {range(scale, 1, 12, L)}
          </div>
          <div className="scroll">
            <div style={{ width: scale * 100 + "%" }}>
              <div className="lane">
                <span>Frames</span>
                {range(frame, 0, n - 1, seek)}
              </div>
              {tracks.map((t) => (
                <div className="lane" key={t.id}>
                  <span style={{ color: t.color }}>Object {t.id}</span>
                  <div
                    className="rail"
                    onClick={(e) => {
                      set(tracks, t.id);
                      seek(
                        Math.floor(
                          (e.nativeEvent.offsetX /
                            e.currentTarget.clientWidth) *
                            n,
                        ),
                      );
                    }}
                  >
                    {Object.keys(t.masks).map((k) => (
                      <div
                        key={k}
                        style={{
                          background: t.color,
                          left: (+k / n) * 100 + "%",
                          width: 100 / n + "%",
                        }}
                      />
                    ))}
                    <div
                      className="head"
                      style={{ left: (frame / n) * 100 + "%" }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </footer>
      </fieldset>
      <div role="status" className="status">
        {busy ? "● " : ""}
        {message}
        <i />
        SAM 2.1 · {sys.sam ? "Checkpoint installed" : "Check setup"}　 /　 VOID
        Pass 1
      </div>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
