import QtQuick
import Quickshell
import qs.Commons
import qs.Ui
import qs.Commons as Commons

// Freefall's live status in the bar, the way Skydive shows its transcript
// bubbles: an icon per phase plus the text Freefall is working with right
// now — the partial transcript while hearing, the task while thinking or
// acting, the spoken line while speaking. A left click opens a card with the
// full task, last action, last say, result and language.
//
// The status comes from the file Freefall writes at
// $XDG_RUNTIME_DIR/freefall/status.json (atomic write, at most 2 KB, every
// string truncated to 200 chars, refreshed at least every 10 s while it runs).
// A WatchedFile re-reads it on every change — create, delete, or the writer's
// tmp+rename — and one cheap 2 s timer only re-evaluates staleness, so no
// external process polls. When the file is missing, unparseable, or its ts has
// gone stale (older than 30 s outside idle/listening, 120 s inside), the
// widget hides entirely.
//
// Every string in the file comes from speech and the model, so all of it is
// untrusted: types are validated, strings are bounded to 200 chars, the
// plugin's own Text items render Text.PlainText, and the two sinks whose text
// format the plugin cannot set (WidgetButton's label, the bar tooltip) get
// markup-neutralized text first.
BarWidget {
  id: root
  moduleName: "javipas.freefall"

  // The phases of the shared contract; anything else in the file is ignored.
  readonly property var phases: ["idle", "listening", "hearing", "thinking",
    "acting", "speaking", "confirming", "stopped"]

  // A plain property, not derived, so `omarchy agent look plugin --set
  // statusPath=...` can point the widget at a sample file to look at each
  // phase. Defaults to the contract path.
  property string statusPath: (Quickshell.env("XDG_RUNTIME_DIR") || "") + "/freefall/status.json"

  Commons.WatchedFile {
    id: statusFile
    path: root.statusPath
  }

  // The only timer: it re-evaluates staleness as time passes. Everything else
  // is driven by the file watcher, and this keeps running while the widget is
  // hidden so a restarted Freefall reappears on its own.
  property real now: Date.now() / 1000

  Timer {
    interval: 2000
    repeat: true
    running: true
    onTriggered: root.now = Date.now() / 1000
  }

  readonly property var status: parseStatus(statusFile.text)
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

  onStaleChanged: if (root.stale) root.popupOpen = false

  visible: !root.stale
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  Commons.Translations {
    id: strings
    directory: Qt.resolvedUrl("i18n")
  }

  // Nerd Font md- glyphs (Material Design), past U+FFFF, so written as
  // \u{} escapes. The md- set has no single "microphone with sound waves",
  // so hearing pairs the microphone with md-waves; WidgetButton draws the
  // pair as part of its label.
  readonly property var glyphs: ({
    idle: "\u{F036C}",              // md-microphone
    listening: "\u{F036C}",         // md-microphone
    hearing: "\u{F036C}\u{F078D}",  // md-microphone + md-waves
    thinking: "\u{F09D1}",          // md-brain
    acting: "\u{F0CFD}",            // md-cursor_default_click
    speaking: "\u{F057E}",          // md-volume_high
    confirming: "\u{F02D7}",        // md-help_circle
    stopped: "\u{F036D}"            // md-microphone_off
  })
  readonly property string glyph: root.glyphs[root.phase] || ""

  // What the bar shows: the phase's live text (partial while hearing, task
  // while thinking or acting, say while speaking), falling back to the phase
  // name, so the bar never goes blank mid-session.
  function phaseName() {
    switch (root.phase) {
      case "listening": return strings.t("phase.listening")
      case "hearing": return strings.t("phase.hearing")
      case "thinking": return strings.t("phase.thinking")
      case "acting": return strings.t("phase.acting")
      case "speaking": return strings.t("phase.speaking")
      case "confirming": return strings.t("phase.confirming")
      case "idle": return strings.t("phase.idle")
      case "stopped": return strings.t("phase.stopped")
      default: return ""
    }
  }

  function barText() {
    var s = root.status
    var text = ""
    if (root.phase === "hearing") text = s.partial
    else if (root.phase === "thinking" || root.phase === "acting") text = s.task
    else if (root.phase === "speaking") text = s.say
    if (text === "") text = root.phaseName()
    return text
  }

  function elide(value, limit) {
    var text = String(value || "")
    if (text.length <= limit) return text
    return text.slice(0, limit - 1) + "…"
  }

  // Validate and bound everything the file carries. The writer truncates
  // strings to 200 chars and the file to 2 KB, but the reader does not trust
  // the writer: wrong types become empty strings, an over-long file or an
  // unknown phase, version, or timestamp hides the widget instead of drawing
  // garbage.
  function parseStatus(raw) {
    var bad = { ok: false, phase: "", ts: 0, partial: "", task: "", action: "",
      say: "", result: "", lang: "" }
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
      lang: boundedText(parsed.lang)
    }
  }

  function boundedText(value) {
    if (typeof value !== "string") return ""
    return value.length > 200 ? value.slice(0, 200) : value
  }

  // For the two sinks whose text format the plugin cannot set: WidgetButton's
  // label and the bar tooltip. Both render PlainText in this shell, but the
  // shell owns them and may not stay that way, so markup-shaped text from
  // speech is neutralized before it gets there: '<' and '>' become the
  // angle-quote glyphs, which can never open a tag under any text format,
  // while everything else (including '&') reads exactly as written.
  function neutralize(value) {
    var text = boundedText(value)
    return text.replace(/</g, "‹").replace(/>/g, "›")
  }

  property bool popupOpen: false
  function close() { popupOpen = false }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    // Glyph plus label, elided to ~60 chars so the bar stays a bar; the pair
    // is markup-neutralized because the button owns the label's format.
    text: root.neutralize(root.glyph + " " + root.elide(root.barText(), 60))
    active: root.phase === "confirming"
    dimmed: root.phase === "stopped"
    tooltipText: root.tooltipText()
    onPressed: function(mouseButton) {
      if (mouseButton === Qt.LeftButton) root.popupOpen = !root.popupOpen
    }
  }

  // The action line is the one piece of status that does not fit beside the
  // task in the bar, so thinking and acting carry it in the tooltip; with no
  // action yet, the full task stands in for the elided one.
  function tooltipText() {
    if (root.phase !== "thinking" && root.phase !== "acting") return ""
    var s = root.status
    if (s.action !== "") return strings.t("tooltip.action").arg(root.neutralize(s.action))
    if (s.task !== "") return root.neutralize(s.task)
    return ""
  }

  function resultText() {
    switch (root.status.result) {
      case "done": return strings.t("result.done")
      case "failed": return strings.t("result.failed")
      case "stopped": return strings.t("result.stopped")
      case "unverified": return strings.t("result.unverified")
      default: return root.status.result
    }
  }

  function popupRows() {
    var s = root.status
    return [
      { label: strings.t("popup.task"), value: s.task },
      { label: strings.t("popup.action"), value: s.action },
      { label: strings.t("popup.say"), value: s.say },
      { label: strings.t("popup.result"), value: root.resultText() },
      { label: strings.t("popup.lang"), value: s.lang }
    ]
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(340))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      anchors.fill: parent
      spacing: Style.space(6)

      Row {
        spacing: Style.space(8)

        Text {
          textFormat: Text.PlainText
          text: root.glyph
          color: Commons.Color.popups.text
          font.family: Style.font.family
          font.pixelSize: Style.font.iconLarge
          anchors.verticalCenter: parent.verticalCenter
        }

        Text {
          textFormat: Text.PlainText
          text: root.phaseName()
          color: Commons.Color.popups.text
          font.family: Style.font.family
          font.pixelSize: Style.font.subtitle
          font.bold: true
          anchors.verticalCenter: parent.verticalCenter
        }
      }

      PanelSeparator {
        foreground: Commons.Color.popups.text
      }

      Repeater {
        model: root.popupRows()

        Column {
          required property var modelData
          width: column.width
          spacing: Style.space(1)
          visible: modelData.value !== ""

          Text {
            textFormat: Text.PlainText
            text: modelData.label
            color: Qt.darker(Commons.Color.popups.text, 1.4)
            font.family: Style.font.family
            font.pixelSize: Style.font.caption
          }

          Text {
            textFormat: Text.PlainText
            text: modelData.value
            color: Commons.Color.popups.text
            font.family: Style.font.family
            font.pixelSize: Style.font.body
            wrapMode: Text.Wrap
            width: parent.width
          }
        }
      }
    }
  }
}
