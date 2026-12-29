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
    [size, setSize] = useState(36),
    [split, setSplit] = useState(50),
    [zoom, Z] = useState(1),
    [pan, A] = useState([0, 0]),
    [scale, L] = useState(1);
  const [busy, B] = useState(false),
    [message, M] = useState("Ready"),
    [result, U] = useState(""),
    [mode, V] = useState(0);
  const [quadUrl, setQuadUrl] = useState("");
  const [autoEffects, setAutoEffects] = useState(false);
  const selected = tracks.filter(
    (t) => t.visible && Object.keys(t.masks).length,
  );
  const primary = selected.filter((t) => !t.effect);
  const effects = selected.filter((t) => t.effect);
  const [pipeline, setPipeline] = useState("auto");
  const nativeWan = pipeline === "vace_local";
  const isVoid = pipeline === "void";
  const requiresConfirmation =
    nativeWan ||
    isVoid ||
    pipeline === "propainter" ||
    pipeline === "diffueraser";
  const engine = nativeWan
    ? "VACE"
    : isVoid
      ? "Netflix VOID"
      : pipeline === "propainter"
        ? "ProPainter"
        : "DiffuEraser";
  const [prompt, setPrompt] = useState<string>();
  const [background, setBackground] = useState("");
  const [cancelId, setCancelId] = useState("");
  const [preset, setPreset] = useState("640x360");
  const [custom, setCustom] = useState([640, 360]);
  const [width, height] =
    preset === "aspect"
      ? clip && clip.height > clip.width
        ? [480, 832]
        : [832, 480]
      : preset === "custom"
        ? custom
        : preset.split("x").map(Number);
  const [confirmation, setConfirmation] = useState("");
  const [baseline, setBaseline] = useState(false);
  const [testState, setTestState] = useState("Not tested");
  const [sample, setSample] = useState("");
  const [metrics, setMetrics] = useState<any>();
  const [diffError, setDiffError] = useState("");
  const includedIds = tracks.filter((t) => t.confirmed).map((t) => t.id);
  function clearTest() {
    setTestState("Not tested");
    setMetrics(undefined);
    setSample("");
    setDiffError("");
  }
  function resetConfirmation() {
    setConfirmation("");
    setBaseline(false);
    clearTest();
  }
  const [temporal, setTemporal] = useState(true);
  const [method, setMethod] = useState("");
  const [local, setLocal] = useState(true);
  const [matte, showMatte] = useState(false);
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

  const warning = nativeWan
    ? sys.vace_local_warning
    : isVoid
      ? sys.total >= 39
        ? ""
        : "Netflix VOID requires at least 40 GB CUDA VRAM."
      : sys.diffueraser_warning;
  const diffBlocked = requiresConfirmation && !!warning;
  const candidate = requiresConfirmation
    ? engine +
      (diffBlocked
        ? " unavailable"
        : !nativeWan && !isVoid && sys.diffueraser_remote
          ? " · SSH GPU"
          : " · Local CUDA")
    : pipeline === "vace" && !sys.vace_warning
      ? "VACE 14B · Cloud"
      : "SAM 2.1 + LaMa";
  const gib = (x: number | null | undefined) =>
    x == null ? "N/A" : x.toFixed(1) + " GiB";
  useEffect(() => {
    let alive = true;
    async function refresh() {
      try {
        const info = await request("system");
        if (alive) S(info);
      } catch {
        if (alive) S({ warning: "Hardware check unavailable" });
      }
    }
    refresh();
    const timer = setInterval(refresh, busy ? 1500 : 10000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [busy]);
  function invalidate() {
    resetConfirmation();
    setQuadUrl("");
    setMethod("");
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
      setCancelId("");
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
      setLocal(true);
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
    run(
      async () => {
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
      },
      "mask" in body ? "Mask correction…" : "Segmentation · SAM 2.1…",
    );
  }
  const painting = mode === 0 && (tool === 2 || tool === 3);
  const ring = useRef<HTMLDivElement>(null);
  function wipe(e: PointerEvent) {
    const rect = e.currentTarget.getBoundingClientRect();
    setSplit(
      Math.max(0, Math.min(100, (100 * (e.clientX - rect.left)) / rect.width)),
    );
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
    if (ring.current) {
      const rect = e.currentTarget.getBoundingClientRect();
      ring.current.style.left =
        (100 * (e.clientX - rect.left)) / rect.width + "%";
      ring.current.style.top =
        (100 * (e.clientY - rect.top)) / rect.height + "%";
    }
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
    ctx.lineWidth = size;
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
  async function composite(ids: number[], choice = pipeline) {
    const output = await job(
      "cleanup/process",
      { ...data, objects: ids, pipeline: choice, temporal },
      M,
    );
    setMethod(
      output.method +
        (output.fallback ? " · Fallback · " + output.fallback : ""),
    );
    U(output.url);
    V(1);
  }
  async function confirmSelection() {
    setDiffError("");
    const response = await request("mask/confirm", {
      ...data,
      objects: includedIds,
    });
    resetConfirmation();
    setConfirmation(response.confirmation);
  }
  async function renderConfirmed(test: boolean) {
    setDiffError("");
    setMetrics(undefined);
    if (test) {
      setTestState("Checking…");
      setSample("");
    } else {
      U("");
      V(0);
      setMethod("");
    }
    try {
      if (!clip) throw Error("Upload a video first.");
      if (!confirmation)
        throw Error("Track the object and click Confirm Mask first.");
      if (
        ![width, height].every(
          (x) => Number.isInteger(x) && x >= 64 && x <= 1920,
        ) ||
        Math.max(width, height) < 256
      )
        throw Error(
          "Enter whole pixels from 64 to 1920, with one side at least 256.",
        );
      if (
        nativeWan &&
        !(
          (width === 832 && height === 480) ||
          (width === 480 && height === 832)
        )
      )
        throw Error("VACE supports 832 × 480 or 480 × 832.");
      if (nativeWan && !(prompt ?? sys.wan?.prompt ?? "").trim())
        throw Error("Enter an object removal prompt.");
      if (
        pipeline === "diffueraser" &&
        width === 960 &&
        height === 540 &&
        !baseline
      )
        throw Error("Pass Test Resolution at 640 × 360 first.");
      const out = await job(
        test
          ? nativeWan
            ? "vace/test"
            : "diffueraser/test"
          : "cleanup/process",
        {
          ...data,
          objects: includedIds,
          width,
          height,
          confirmation,
          pipeline,
          prompt: nativeWan
            ? (prompt ?? sys.wan?.prompt)
            : isVoid
              ? background
              : undefined,
          effects: tracks
            .filter((t) => t.confirmed && t.effect)
            .map((t) => t.id),
        },
        M,
        nativeWan ? setCancelId : undefined,
      );
      setMetrics(out.metrics);
      if (test) {
        setTestState("Passed");
        setSample(out.url);
        if (width === 640 && height === 360) setBaseline(true);
      } else {
        setMethod(
          isVoid ? out.method : out.method + " · " + width + " × " + height,
        );
        U(out.url);
        V(1);
        seek(0);
      }
    } catch (err) {
      if (test) setTestState("Failed");
      setDiffError(err instanceof Error ? err.message : String(err));
      throw err;
    }
  }
  async function generateQuadmask() {
    resetConfirmation();
    setQuadUrl("");
    const output = await job(
      "quadmask/generate",
      {
        ...data,
        objects: primary.map((t) => t.id),
        effects: effects.map((t) => t.id),
        auto: autoEffects,
      },
      M,
    );
    set(
      tracks.map((t) => {
        const updated = output.tracks.find(
          (item: { object_id: number }) => item.object_id === t.id,
        );
        return updated ? { ...t, masks: updated.masks } : t;
      }),
      id,
    );
    setQuadUrl(output.url);
  }
  async function propagate() {
    const res = await job("segmentation/propagate", data, M);
    if (Object.keys(res.masks).length !== n)
      throw Error("Tracking returned an incomplete mask sequence");
    patch({ masks: res.masks, confirmed: true, visible: true });
    O(opacity || 0.48);
    const included = tracks.filter((t) => t.id === id || t.confirmed);
    if (local && !requiresConfirmation)
      await composite(included.map((t) => t.id));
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
        <strong>VFX</strong>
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
        {busy && cancelId && (
          <button
            onClick={async () => {
              try {
                await request("jobs/" + cancelId + "/cancel", {});
                M("Cancelling…");
              } catch (e) {
                M(String(e));
              }
            }}
          >
            Cancel VACE
          </button>
        )}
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
                onClick={() => {
                  T(i);
                  V(0);
                }}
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
                  onClick={() => {
                    if (i === 2) setSplit(50);
                    V(i);
                  }}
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
                  <div className="pane">
                    <div style={{ ...style, overflow: "hidden" }}>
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
                      {painting && !playing && !busy && (
                        <div
                          ref={ring}
                          className="brush-ring"
                          style={{ width: (100 * size) / w + "%" }}
                        />
                      )}
                      {result && (
                        <video
                          muted
                          ref={clean}
                          src={result}
                          style={{
                            display: mode === 0 ? "none" : "block",
                            clipPath:
                              mode === 2 ? `inset(0 0 0 ${split}%)` : "none",
                          }}
                          onLoadedMetadata={() => {
                            clean.current!.currentTime =
                              video.current!.currentTime;
                          }}
                        />
                      )}
                      {mode === 2 && result && (
                        <div
                          className="wipe"
                          role="slider"
                          tabIndex={0}
                          aria-label="Original visible"
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={Math.round(split)}
                          aria-valuetext={Math.round(split) + "% original"}
                          onPointerDown={(e) => {
                            e.currentTarget.setPointerCapture(e.pointerId);
                            wipe(e);
                          }}
                          onPointerMove={(e) => {
                            if (e.currentTarget.hasPointerCapture(e.pointerId))
                              wipe(e);
                          }}
                          onKeyDown={(e) => {
                            const next: Record<string, number> = {
                              Home: 0,
                              End: 100,
                              ArrowLeft: split - 1,
                              ArrowRight: split + 1,
                            };
                            if (Object.hasOwn(next, e.key)) {
                              e.preventDefault();
                              setSplit(Math.max(0, Math.min(100, next[e.key])));
                            }
                          }}
                        >
                          <div
                            className="divider"
                            style={{ left: split + "%" }}
                          >
                            <span>‹ ›</span>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>
            <div className="bar muted">
              {painting ? (
                <label className="size-control">
                  {labels[tool]} size {range(size, 1, 300, setSize)}{" "}
                  <output>{size} px</output>
                </label>
              ) : mode === 2 ? (
                "← Drag left for cleaned · Drag right for original →"
              ) : clip ? (
                w +
                " × " +
                h +
                "   ·   " +
                fps.toFixed(3) +
                " fps   ·   " +
                clip.duration.toFixed(2) +
                " s"
              ) : (
                "No clip"
              )}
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
                      ? requiresConfirmation && !confirmation
                        ? "Tracked"
                        : "Confirmed"
                      : Object.keys(t.masks).length + " frames"}
                    {t.edited ? " · corrected" : ""}
                  </small>
                </div>
                <i />
                <button
                  title="Visibility"
                  onClick={(e) => {
                    e.stopPropagation();
                    setQuadUrl("");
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
                Diameter {range(size, 1, 300, setSize)}
                {size}px
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={active.effect}
                  onChange={() => patch({ effect: !active.effect })}
                />
                Affected region · shadow / reflection
              </label>
              {!requiresConfirmation && (
                <label>
                  <input
                    type="checkbox"
                    checked={local}
                    onChange={(e) => setLocal(e.target.checked)}
                  />
                  Remove selection after tracking
                </label>
              )}
              <button
                className="primary wide"
                disabled={!Object.keys(active.masks).length}
                onClick={() => run(propagate, "Segmentation · tracking…")}
              >
                <ScanLine />{" "}
                {requiresConfirmation
                  ? "Track Mask"
                  : local
                    ? "Confirm & remove"
                    : "Confirm & propagate"}
              </button>
              <label>
                <input
                  type="checkbox"
                  disabled={Object.keys(active.masks).length !== n}
                  checked={active.confirmed}
                  onChange={() => patch({ confirmed: !active.confirmed })}
                />
                Include in cleanup
              </label>
            </article>
            {clip && (
              <article>
                <b>QUADMASK VIDEO</b>
                <p>
                  {primary.length
                    ? `${primary.length} primary · ${effects.length} affected · ${n} frames`
                    : "Pause on any frame and click or paint the object to remove."}
                </p>
                <small>
                  Uses all visible selections. For shadows or reflections, add
                  another object and mark it as an affected region.
                </small>
                <label>
                  <input
                    type="checkbox"
                    checked={autoEffects}
                    onChange={(e) => {
                      setAutoEffects(e.target.checked);
                      setQuadUrl("");
                    }}
                  />
                  Detect effects with Gemini + SAM3
                </label>
                {autoEffects && (
                  <p>
                    Scene images and mask information will be sent to Gemini.
                    Requires a configured VLM environment.
                  </p>
                )}
                <button
                  className="primary wide"
                  disabled={!primary.length}
                  onClick={() =>
                    run(generateQuadmask, "Tracking quadmask selections…")
                  }
                >
                  <ScanLine /> Generate Quadmask
                </button>
                {quadUrl && (
                  <a className="wide" download="quadmask_0.mp4" href={quadUrl}>
                    <Download /> Download Quadmask MP4
                  </a>
                )}
              </article>
            )}
            <article className="hardware">
              <b>GPU & PIPELINE</b>
              <div className="gpu-name">{sys.name || "Checking hardware…"}</div>
              <small>
                {sys.manufacturer} · CUDA{" "}
                {sys.compatible ? sys.cuda_build : "unavailable"}
              </small>
              <div className="memory">
                {["total", "free", "used"].map((k) => (
                  <span key={k}>
                    {k}
                    <strong>{gib(sys[k])}</strong>
                  </span>
                ))}
              </div>
              {sys.total != null && (
                <>
                  <meter min={0} max={sys.total} value={sys.used} />
                  <small>
                    Allocated {gib(sys.allocated)} · Reserved{" "}
                    {gib(sys.reserved)}
                  </small>
                </>
              )}
              <label>
                Pipeline
                <select
                  value={pipeline}
                  onChange={(e) => {
                    resetConfirmation();
                    setPreset(
                      e.target.value === "vace_local" ? "832x480" : "640x360",
                    );
                    setCustom(
                      e.target.value === "vace_local" ? [832, 480] : [640, 360],
                    );
                    setPipeline(e.target.value);
                  }}
                >
                  <option value="auto">Automatic</option>
                  <option value="diffueraser">DiffuEraser · GPU</option>
                  <option value="vace_local">VACE 1.3B · Local CUDA</option>
                  <option value="void">Netflix VOID</option>
                  <option value="propainter">ProPainter</option>
                  <option value="vace">VACE 14B · Paid endpoint</option>
                  <option value="lama">SAM 2.1 + LaMa</option>
                </select>
              </label>
              <p className="route">
                {sys.candidate ? candidate : "Checking compatibility…"}
              </p>
              {requiresConfirmation && (
                <div className="diff-controls">
                  {pipeline === "diffueraser" && (
                    <div className="repair-steps">
                      <b>SAM 2.1 → ProPainter → DiffuEraser</b>
                      <small>
                        Confirm the mask, then run DiffuEraser. ProPainter
                        automatically fills the masked area. DiffuEraser refines
                        that fill using the original video and mask.
                      </small>
                    </div>
                  )}
                  <small>
                    {clip
                      ? `Input ${w} × ${h} · ${clip.duration.toFixed(2)} s · ${n} frames`
                      : "Upload a video first."}
                  </small>
                  <p className={diffBlocked ? "warn" : ""}>
                    {warning ||
                      (!nativeWan && !isVoid && sys.diffueraser_remote
                        ? "Sends video and masks to your SSH GPU server."
                        : "Local CUDA · real inference only.")}
                  </p>
                  {nativeWan && (
                    <>
                      <label className="wan-prompt">
                        Object removal prompt
                        <textarea
                          rows={6}
                          value={prompt ?? sys.wan?.prompt ?? ""}
                          maxLength={3000}
                          onChange={(e) => {
                            clearTest();
                            setPrompt(e.target.value);
                          }}
                        />
                      </label>
                      <small>
                        {sys.wan?.missing?.length
                          ? sys.wan.missing.length + " model files missing"
                          : "Model files checked before loading"}
                      </small>
                      {sys.wan?.installed && (
                        <button
                          className="wide"
                          onClick={() =>
                            run(async () => {
                              setDiffError("");
                              try {
                                await job("vace/download", {}, M, setCancelId);
                                S(await request("system"));
                              } catch (e) {
                                setDiffError(String(e));
                                throw e;
                              }
                            }, "Checking model files…")
                          }
                        >
                          {sys.wan.missing.length
                            ? "Download VACE weights"
                            : "Verify VACE weights"}
                        </button>
                      )}
                    </>
                  )}
                  {isVoid && (
                    <label className="wan-prompt">
                      Remaining background
                      <textarea
                        value={background}
                        onChange={(e) => setBackground(e.target.value)}
                      />
                    </label>
                  )}
                  {!isVoid && (
                    <>
                      <label>
                        Resolution
                        <select
                          aria-label="Resolution"
                          value={preset}
                          onChange={(e) => {
                            clearTest();
                            setPreset(e.target.value);
                          }}
                        >
                          {nativeWan ? (
                            <>
                              <option value="832x480">
                                832 × 480 · Recommended
                              </option>
                              <option value="aspect">
                                Original aspect ratio
                              </option>
                            </>
                          ) : (
                            <>
                              <option value="640x360">
                                640 × 360 · Recommended
                              </option>
                              <option value="960x540">
                                960 × 540 · Medium
                              </option>
                              <option value="1280x720">
                                1280 × 720 · High
                              </option>
                            </>
                          )}
                          <option value="custom">Custom Resolution</option>
                        </select>
                      </label>
                      {preset === "custom" && nativeWan && (
                        <label>
                          Custom resolution
                          <select
                            aria-label="Custom resolution"
                            value={custom.join("x")}
                            onChange={(e) => {
                              clearTest();
                              setCustom(e.target.value.split("x").map(Number));
                            }}
                          >
                            <option value="832x480">832 × 480</option>
                            <option value="480x832">480 × 832</option>
                          </select>
                        </label>
                      )}
                      {preset === "custom" && !nativeWan && (
                        <div className="dimensions">
                          {["Width", "Height"].map((name, i) => (
                            <label key={name}>
                              {name}
                              <input
                                aria-label={name}
                                type="number"
                                min="64"
                                max="1920"
                                value={custom[i] || ""}
                                onChange={(e) => {
                                  clearTest();
                                  setCustom(
                                    custom.map((v, j) =>
                                      i === j ? Number(e.target.value) : v,
                                    ),
                                  );
                                }}
                              />
                            </label>
                          ))}
                        </div>
                      )}
                      <small>
                        {nativeWan ? (
                          `Canvas ${width} × ${height} · fit with padding`
                        ) : (
                          <>
                            Target {width} × {height} · padded to{" "}
                            {Math.ceil(width / 8) * 8} ×{" "}
                            {Math.ceil(height / 8) * 8}. Minimum 22 frames.
                          </>
                        )}
                      </small>
                      {width * height >= 1280 * 720 && (
                        <p className="warn">
                          May exceed 32 GB VRAM. No automatic downgrade.
                        </p>
                      )}
                      {pipeline === "diffueraser" &&
                        width === 960 &&
                        height === 540 &&
                        !baseline && (
                          <p className="warn">Pass the 640 × 360 test first.</p>
                        )}
                    </>
                  )}
                  <p>
                    SAM 2.1 ·{" "}
                    {confirmation
                      ? "Mask confirmed"
                      : includedIds.length
                        ? "Review tracks " + includedIds.join(", ")
                        : "Select an object and track it below"}
                  </p>
                  <button
                    className="wide"
                    disabled={!includedIds.length || !!confirmation}
                    onClick={() => run(confirmSelection, "Confirming mask…")}
                  >
                    Confirm Mask
                  </button>
                  {(nativeWan || pipeline === "diffueraser") && (
                    <>
                      <button
                        className="wide"
                        onClick={() =>
                          run(
                            () => renderConfirmed(true),
                            "Checking resolution…",
                          )
                        }
                      >
                        {nativeWan ? "Test VACE" : "Test Resolution"}
                      </button>
                      <small>
                        Test · {testState}{" "}
                        {sample && (
                          <a href={sample} target="_blank" rel="noreferrer">
                            Open test clip
                          </a>
                        )}
                      </small>
                      {sample && nativeWan && (
                        <video
                          aria-label="VACE test preview"
                          className="wan-preview"
                          controls
                          src={sample}
                        />
                      )}
                    </>
                  )}
                  <button
                    className="primary wide"
                    disabled={!confirmation || diffBlocked}
                    onClick={() =>
                      run(() => renderConfirmed(false), "Preparing frames…")
                    }
                  >
                    Run {engine}
                  </button>
                  {busy && <p>{message}</p>}
                  {diffError && (
                    <p role="alert" className="warn">
                      {diffError}
                    </p>
                  )}
                  {metrics && (
                    <p>
                      {metrics.gpu} · {gib(metrics.free)} free /{" "}
                      {gib(metrics.total)} total
                      <br />
                      {nativeWan && (
                        <>
                          Load {metrics.load.toFixed(1)} s · Inference{" "}
                          {metrics.inference.toFixed(1)} s<br />
                          Output {metrics.output_width} ×{" "}
                          {metrics.output_height}
                          <br />
                        </>
                      )}
                      Peak allocated {gib(metrics.peak)} ·{" "}
                      {metrics.processing.toFixed(1)} s · {metrics.frames}{" "}
                      frames
                    </p>
                  )}
                  {result && method.includes(engine) && (
                    <small>
                      {method} ·{" "}
                      <a href={result} download="clean.mp4">
                        {result}
                      </a>
                    </small>
                  )}
                </div>
              )}
              {pipeline === "vace" && (
                <p className="warn">
                  {sys.vace_warning
                    ? sys.vace_warning + " Will use LaMa."
                    : "Sends video frames and masks to your Hugging Face endpoint. GPU charges may apply. Failures switch to LaMa."}
                </p>
              )}
              {sys.lama === false && (
                <p className="warn">
                  LaMa missing. Run setup.sh to enable fallback.
                </p>
              )}
              <label>
                <input
                  type="checkbox"
                  checked={temporal}
                  onChange={(e) => setTemporal(e.target.checked)}
                />
                Stabilize LaMa frames
              </label>
              <small>
                LaMa fills each frame independently. Stabilization can reduce
                flicker, but motion artifacts may remain.
              </small>
              {busy && <p role="log">{message}</p>}
            </article>
            {active.confirmed && Object.keys(active.masks).length === n && (
              <article>
                <b>{result ? "CLEANUP RESULT" : "MASK RESULT"}</b>
                {result && method && <p>{method}</p>}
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
                <button
                  className="wide"
                  onClick={() =>
                    run(async () => {
                      await composite(
                        tracks.filter((t) => t.confirmed).map((t) => t.id),
                        "lama",
                      );
                      seek(0);
                    }, "Retrying with LaMa…")
                  }
                >
                  Retry with LaMa
                </button>
                {local && !requiresConfirmation && (
                  <button
                    disabled={diffBlocked}
                    className="wide"
                    onClick={() =>
                      run(async () => {
                        await composite(
                          tracks.filter((t) => t.confirmed).map((t) => t.id),
                        );
                        seek(0);
                      }, "Rendering…")
                    }
                  >
                    Render from tracked masks
                  </button>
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
        SAM 2.1 · {sys.sam ? "Checkpoint installed" : "Check setup"}　 /　{" "}
        {sys.candidate ? candidate : "Checking GPU…"}
      </div>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
