import QtQuick
import Quickshell
import qs.Commons as Commons

// Freefall's status file in one place, shared by the two things that read
// it: the bar widget (BarWidget.qml) and the window highlight service
// (Service.qml). The file Freefall writes at
// $XDG_RUNTIME_DIR/freefall/status.json (atomic write, at most 2 KB, every
// string truncated to 200 chars, refreshed at least every 10 s while it
// runs) is re-read on every change through Commons.WatchedFile — create,
// delete, or the writer's tmp+rename — and one cheap 2 s timer only
// re-evaluates staleness, so no external process polls. When the file is
// missing, unparseable, or its ts has gone stale (older than 30 s outside
// idle/listening, 120 s inside), stale is true and the consumers hide.
//
// Every string in the file comes from speech and the model, so all of it is
// untrusted: types are validated, strings are bounded, and consumers render
// them with Text.PlainText or pass them through neutralize() before handing
// them to a sink whose text format the plugin cannot set.
QtObject {
  id: root

  // A plain property, not derived, so `omarchy agent look plugin --set
  // statusPath=...` can point a consumer at a sample file to look at each
  // phase. Defaults to the contract path.
  property string statusPath: (Quickshell.env("XDG_RUNTIME_DIR") || "") + "/freefall/status.json"

  // The phases of the shared contract; anything else in the file is ignored.
  readonly property var phases: ["idle", "listening", "hearing", "thinking",
    "acting", "speaking", "confirming", "stopped"]

  // A QtObject has no default property for children, so the watcher and the
  // timer hang off properties — the pattern Commons.WatchedFile itself uses
  // for its FileViews.
  readonly property Commons.WatchedFile statusFile: Commons.WatchedFile {
    path: root.statusPath
  }

  // The only timer: it re-evaluates staleness as time passes. Everything else
  // is driven by the file watcher, and this keeps running while a consumer is
  // hidden so a restarted Freefall reappears on its own.
  property real now: Date.now() / 1000

  readonly property Timer stalenessTick: Timer {
    interval: 2000
    repeat: true
    running: true
    onTriggered: root.now = Date.now() / 1000
  }

  // The boot shell runs quickshell with QS_DISABLE_FILE_WATCHER=1
  // (omarchy-launch-shell), which silences FileView's change notifications:
  // Commons.WatchedFile then never re-reads, and a status file CREATED AFTER
  // STARTUP (every boot: XDG_RUNTIME_DIR is wiped) would leave the widget
  // hidden forever — the 2026-12-18 session and the post-reboot bar both
  // showed nothing while Freefall wrote every second. A cheap timer re-reads
  // on its own: the file is under 2 KB and WatchedFile's read is synchronous,
  // so the bar works with or without the watcher. pollRev exists so the
  // status binding below re-evaluates (a bare method call never does).
  property int pollRev: 0

  readonly property Timer pollTick: Timer {
    interval: 500
    repeat: true
    running: true
    onTriggered: {
      root.statusFile.reread()
      root.pollRev += 1
    }
  }

  function currentText() {
    root.pollRev  // the timer bumps it: the binding re-evaluates
    return root.statusFile.text
  }

  readonly property var status: root.parseStatus(root.currentText())
  readonly property string phase: root.status.ok ? root.status.phase : ""

  // Stale when the writer stopped refreshing (a crash without a clean exit),
  // or the file is missing, unreadable, or not the shape of the contract.
  readonly property bool stale: root.isStale()

  function isStale() {
    if (root.statusPath === "") return true
    var s = root.status
    if (!s.ok) return true
    var age = root.now - s.ts
    // A running Freefall heartbeats at least every 10 s; idle and listening
    // get the longer leash the contract gives them.
    var limit = (s.phase === "idle" || s.phase === "listening") ? 120 : 30
    return age > limit
  }

  // Validate and bound everything the file carries. The writer truncates
  // strings to 200 chars and the file to 2 KB, but the reader does not trust
  // the writer: wrong types become empty strings, an over-long file or an
  // unknown phase, version, or timestamp hides the consumers instead of
  // drawing garbage.
  function parseStatus(raw) {
    var bad = { ok: false, phase: "", ts: 0, partial: "", task: "", action: "",
      say: "", result: "", lang: "", target: null, prompt: "", hint: "" }
    if (typeof raw !== "string" || raw === "" || raw.length > 4096) return bad
    var parsed
    try {
      parsed = JSON.parse(raw)
    } catch (e) {
      return bad
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return bad
    if (parsed.v !== 1) return bad
    var phase = typeof parsed.phase === "string" ? parsed.phase : ""
    if (root.phases.indexOf(phase) < 0) return bad
    var ts = Number(parsed.ts)
    if (!isFinite(ts) || ts <= 0) return bad
    return {
      ok: true,
      phase: phase,
      ts: ts,
      partial: boundedText(parsed.partial),
      task: boundedText(parsed.task),
      action: boundedText(parsed.action),
      say: boundedText(parsed.say),
      result: boundedText(parsed.result),
      lang: boundedText(parsed.lang),
      target: parseTarget(parsed.target),
      prompt: parsePrompt(parsed.prompt),
      hint: parseHint(parsed.hint)
    }
  }

  // The optional `target` field: the rectangle of the window a confirming
  // question is about, in Hyprland global layout coordinates (exactly the
  // `at`/`size` of `hyprctl clients -j`), plus a short window name. The
  // writer removes it as soon as the question is answered or the action ends;
  // an absent, null, or unusable value reads as null, meaning "nothing to
  // highlight", so a malformed rect is ignored rather than drawn.
  function parseTarget(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null
    var x = Number(value.x)
    var y = Number(value.y)
    var w = Number(value.w)
    var h = Number(value.h)
    if (!isFinite(x) || !isFinite(y) || !isFinite(w) || !isFinite(h)) return null
    if (w <= 0 || h <= 0) return null
    return { x: x, y: y, w: w, h: h, label: boundedLabel(value.label) }
  }

  // The optional `prompt` field: what the bar asks the user to say while a
  // confirmation question is open ("sí / no"). The contract keeps it to 40
  // chars; the reader bounds it anyway and reads an absent, null, or
  // non-string value as "" (no prompt), so the bar falls back to the phase
  // name instead of drawing garbage.
  function parsePrompt(value) {
    if (typeof value !== "string") return ""
    return value.length > 40 ? value.slice(0, 40) : value
  }

  // The optional `hint` field: what the bar shows AFTER words that missed
  // the wake word ("empieza con «Freefall»"), already in the session's
  // language. Same contract as `prompt` — 40 chars, absent/null/non-string
  // reads as "" — and the writer removes it ~4 s after the miss.
  function parseHint(value) {
    if (typeof value !== "string") return ""
    return value.length > 40 ? value.slice(0, 40) : value
  }

  function boundedText(value) {
    if (typeof value !== "string") return ""
    return value.length > 200 ? value.slice(0, 200) : value
  }

  // The contract keeps the target's label at 60 chars; the reader bounds it
  // anyway, because the pill that shows it is sized for a short name.
  function boundedLabel(value) {
    if (typeof value !== "string") return ""
    return value.length > 60 ? value.slice(0, 60) : value
  }

  // For sinks whose text format the plugin cannot set: markup-shaped text
  // from speech is neutralized before it gets there. '<' and '>' become the
  // angle-quote glyphs, which can never open a tag under any text format,
  // while everything else (including '&') reads exactly as written.
  function neutralize(value) {
    var text = boundedText(value)
    return text.replace(/</g, "‹").replace(/>/g, "›")
  }

  function elide(value, limit) {
    var text = String(value || "")
    if (text.length <= limit) return text
    return text.slice(0, limit - 1) + "…"
  }
}
